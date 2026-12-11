"""
Customer-support ticket agent built with LangGraph.

Flow:
  classify -> (billing | technical | general) handler -> reviewer
      reviewer fails and attempts < 3  -> back to the same handler (with feedback)
      reviewer passes, billing ticket  -> human_approval (interrupt) -> send_reply
      reviewer passes, other ticket    -> send_reply
      attempts exhausted               -> human_approval (a human must look at it) -> send_reply

State is checkpointed per thread_id, so the same customer can come back later
on the same thread. Choose the checkpointer with --checkpointer memory|sqlite.

Run:  python support_agent.py --demo
      python support_agent.py --thread priya-001
      python support_agent.py --draw
"""
from __future__ import annotations

import argparse
import json
import os
import sqlite3
from functools import lru_cache
from typing import Annotated, Literal, TypedDict

from langchain_core.messages import (
    AIMessage,
    AnyMessage,
    HumanMessage,
    SystemMessage,
    ToolMessage,
)
from langchain_core.tools import tool
from langchain_google_genai import ChatGoogleGenerativeAI
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages
from langgraph.types import Command, interrupt
from pydantic import BaseModel, Field

MODEL_NAME = os.getenv("SUPPORT_LLM_MODEL", "gemini-3.5-flash-lite")
# Optional: use a stronger model just for the reviewer (defaults to MODEL_NAME).
REVIEWER_MODEL = os.getenv("SUPPORT_REVIEWER_MODEL", MODEL_NAME)
MAX_ATTEMPTS = 3  # max drafts per ticket (first draft + 2 revisions)
PASS_SCORE = 7  # reviewer score (1-10) needed to pass
MAX_TOOL_ROUNDS = 3


# --------------------------------------------------------------------------- #
# State
# --------------------------------------------------------------------------- #
class TicketState(TypedDict, total=False):
    # Conversation: persists and grows across tickets on the same thread.
    messages: Annotated[list[AnyMessage], add_messages]
    # Per-ticket fields: reset by `classify` at the start of every new message.
    category: Literal["billing", "technical", "general"]
    urgency: Literal["low", "medium", "high"]
    order_context: str
    draft: str
    attempts: int
    review_score: int
    review_feedback: str
    review_passed: bool
    final_reply: str
    status: str


# --------------------------------------------------------------------------- #
# Structured outputs
# --------------------------------------------------------------------------- #
class Classification(BaseModel):
    category: Literal["billing", "technical", "general"] = Field(
        description="billing = charges, refunds, invoices or payments on the customer's own order/account; "
        "technical = bugs, crashes, errors, how-to-fix; "
        "general = everything else, including pricing, plans, discounts, promotions and policy questions."
    )
    urgency: Literal["low", "medium", "high"] = Field(
        description="high = money lost, data loss, service fully unusable, angry/escalating; "
        "medium = something broken but a workaround exists; low = questions, feedback."
    )
    reasoning: str = Field(description="One short sentence.")


class ReviewResult(BaseModel):
    score: int = Field(description="Overall quality of the draft as an integer from 1 to 10.")
    feedback: str = Field(description="Concrete, actionable fixes. Empty-ish if the draft is great.")


# --------------------------------------------------------------------------- #
# Mock order data + tool
# --------------------------------------------------------------------------- #
ORDERS = {
    "1042": {
        "customer": "Priya Sharma",
        "items": ["Annual Pro plan"],
        "order_total": 49.99,
        "currency": "USD",
        "status": "paid",
        "charges": [
            {"id": "ch_1042_a", "amount": 49.99, "date": "2026-11-28", "state": "captured"},
            {"id": "ch_1042_b", "amount": 49.99, "date": "2026-11-28", "state": "captured"},
        ],
        "refund_policy": "Duplicate charges are refunded in 5-7 business days once confirmed.",
    },
    "1043": {
        "customer": "Marcus Lee",
        "items": ["Wireless keyboard", "USB-C cable"],
        "order_total": 82.50,
        "currency": "USD",
        "status": "shipped",
        "charges": [
            {"id": "ch_1043_a", "amount": 82.50, "date": "2026-12-01", "state": "captured"},
        ],
        "refund_policy": "Returns accepted within 30 days of delivery.",
    },
    "1044": {
        "customer": "Aisha Khan",
        "items": ["Team plan (5 seats)"],
        "order_total": 120.00,
        "currency": "USD",
        "status": "refund_pending",
        "charges": [
            {"id": "ch_1044_a", "amount": 120.00, "date": "2026-11-15", "state": "refund_pending"},
        ],
        "refund_policy": "Refunds take 5-7 business days to reach the original payment method.",
    },
}


@tool
def lookup_order(order_id: str) -> str:
    """Look up an order by its number (e.g. '1042' or '#1042'). Returns charges, status and policy as JSON."""
    key = order_id.strip().lstrip("#")
    order = ORDERS.get(key)
    if not order:
        return json.dumps({"error": f"No order found with id {key}"})
    captured = [c for c in order["charges"] if c["state"] == "captured"]
    result = {"order_id": key, **order, "duplicate_charge_suspected": len(captured) > 1}
    return json.dumps(result)


# --------------------------------------------------------------------------- #
# LLMs (lazy, so --draw works without an API key)
# --------------------------------------------------------------------------- #
@lru_cache(maxsize=4)
def get_llm(model: str | None = None) -> ChatGoogleGenerativeAI:
    # Reads the key from the GOOGLE_API_KEY environment variable.
    # max_retries: the free tier has low rate limits, so retry with backoff on 429/503.
    return ChatGoogleGenerativeAI(model=model or MODEL_NAME, max_retries=6)


@lru_cache(maxsize=1)
def get_classifier():
    return get_llm().with_structured_output(Classification)


@lru_cache(maxsize=1)
def get_reviewer():
    return get_llm(REVIEWER_MODEL).with_structured_output(ReviewResult)


def text_of(msg: AnyMessage) -> str:
    c = msg.content
    if isinstance(c, str):
        return c
    return "".join(
        b.get("text", "") if isinstance(b, dict) else str(b)
        for b in c
        if not isinstance(b, dict) or b.get("type") == "text"
    )


def latest_customer_message(state: TicketState) -> str:
    for m in reversed(state["messages"]):
        if isinstance(m, HumanMessage):
            return text_of(m)
    return ""


# --------------------------------------------------------------------------- #
# Prompts
# --------------------------------------------------------------------------- #
CLASSIFY_PROMPT = (
    "You triage customer-support tickets. Read the conversation (the LAST customer message "
    "is the ticket to classify; earlier turns are context) and return the category and urgency."
)

COMMON_STYLE = (
    "You are a support agent for a software company. Write a reply to the customer: "
    "warm, concise (under 150 words), plain text, no placeholders like [Name], sign off as 'Support Team'. "
    "Use the conversation history for context and answer the LAST customer message."
)

HANDLER_PROMPTS = {
    "billing": COMMON_STYLE
    + " This is a BILLING ticket. Use the lookup_order tool to get the facts before answering. "
    "Only state facts the tool returned. You cannot issue refunds yourself: say the case is being "
    "reviewed/escalated and quote the refund timeline from the order's policy. "
    "If no order number is known, ask for it. Never state company policy, prices or discounts as fact "
    "unless the tool returned them; otherwise say you will check and follow up.",
    "technical": COMMON_STYLE
    + " This is a TECHNICAL ticket. Give 2-4 concrete troubleshooting steps, ask for app version / "
    "device / OS if unknown, and say how to escalate if the steps fail. Don't invent features or version numbers.",
    "general": COMMON_STYLE
    + " This is a GENERAL ticket. You have NO information about this company's products, plans, prices, "
    "discounts, promotions or policies. NEVER say that the company does or does not offer, allow or "
    "support something, and never imply it ('we do offer...', 'unfortunately we don't...'). "
    "Thank the customer, say you are checking with the team, and promise only a follow-up. "
    "Do not say 'still' or 'following up' unless the customer already wrote earlier in this conversation.",
}

REVIEW_PROMPT = (
    "You are a strict QA reviewer for customer-support replies. Score the DRAFT from 1-10 on: "
    "(1) answers the customer's actual question, (2) factual accuracy - nothing that contradicts or "
    "goes beyond the ORDER DATA (if provided), no invented policies or promises, (3) tone - empathetic, "
    "professional, (4) clarity and concision, (5) clear next step. "
    "Any company policy, price, discount, availability or promise stated as fact that is NOT supported by "
    "the ORDER DATA is a serious error: score it 4 or lower and say exactly which claim is unsupported "
    "(e.g. 'we do offer student pricing' or 'we don't offer discounts' with no data behind it) "
    "(the reply should say the team will check instead). "
    f"Scores of {PASS_SCORE}+ mean it can be sent. Give concrete, actionable feedback for what to fix."
)


# --------------------------------------------------------------------------- #
# Nodes
# --------------------------------------------------------------------------- #
def classify(state: TicketState) -> dict:
    result = get_classifier().invoke([SystemMessage(CLASSIFY_PROMPT)] + state["messages"])
    # The thread persists across tickets, so reset every per-ticket field here.
    return {
        "category": result.category,
        "urgency": result.urgency,
        "attempts": 0,
        "draft": "",
        "order_context": "",
        "review_score": 0,
        "review_feedback": "",
        "review_passed": False,
        "final_reply": "",
        "status": "classified",
    }


def _system_prompt(state: TicketState) -> str:
    prompt = HANDLER_PROMPTS[state["category"]] + f"\nTicket urgency: {state['urgency']}."
    if state.get("attempts", 0) > 0 and state.get("review_feedback"):
        prompt += (
            "\n\nYour previous draft was rejected by QA. Fix these issues in the new draft:\n"
            f"{state['review_feedback']}\n\nPrevious draft:\n{state['draft']}"
        )
    return prompt


def billing_handler(state: TicketState) -> dict:
    msgs: list[AnyMessage] = [SystemMessage(_system_prompt(state))] + state["messages"]
    llm_tools = get_llm().bind_tools([lookup_order])
    order_context: list[str] = []

    for _ in range(MAX_TOOL_ROUNDS):
        ai = llm_tools.invoke(msgs)
        msgs.append(ai)
        if not ai.tool_calls:
            break
        for call in ai.tool_calls:
            out = lookup_order.invoke(call["args"])
            order_context.append(out)
            msgs.append(ToolMessage(content=out, tool_call_id=call["id"]))
    else:
        # Tool budget used up; force a final answer without tools.
        ai = get_llm().invoke(msgs)

    return {
        "draft": text_of(ai).strip(),
        "order_context": "\n".join(order_context),
        "attempts": state.get("attempts", 0) + 1,
        "status": "drafted",
    }


def _simple_handler(state: TicketState) -> dict:
    ai = get_llm().invoke([SystemMessage(_system_prompt(state))] + state["messages"])
    return {
        "draft": text_of(ai).strip(),
        "attempts": state.get("attempts", 0) + 1,
        "status": "drafted",
    }


def technical_handler(state: TicketState) -> dict:
    return _simple_handler(state)


def general_handler(state: TicketState) -> dict:
    return _simple_handler(state)


def reviewer(state: TicketState) -> dict:
    content = (
        f"CATEGORY: {state['category']}\n"
        f"CUSTOMER MESSAGE: {latest_customer_message(state)}\n"
        f"ORDER DATA: {state.get('order_context') or 'n/a'}\n\n"
        f"DRAFT:\n{state['draft']}"
    )
    verdict = get_reviewer().invoke([SystemMessage(REVIEW_PROMPT), HumanMessage(content)])
    score = max(1, min(10, int(verdict.score)))
    return {
        "review_score": score,
        "review_feedback": verdict.feedback,
        "review_passed": score >= PASS_SCORE,
        "status": "reviewed",
    }


def human_approval(state: TicketState) -> dict:
    # NOTE: on resume LangGraph re-runs this node from the top, so nothing
    # with side effects may happen before interrupt().
    decision = interrupt(
        {
            "category": state["category"],
            "urgency": state["urgency"],
            "customer_message": latest_customer_message(state),
            "draft": state["draft"],
            "review_score": state["review_score"],
            "review_passed": state["review_passed"],
            "review_feedback": state["review_feedback"],
            "attempts": state["attempts"],
        }
    )
    if isinstance(decision, dict) and decision.get("action") == "edit" and decision.get("reply"):
        return {"final_reply": decision["reply"].strip(), "status": "edited_by_human"}
    return {"final_reply": state["draft"], "status": "approved_by_human"}


def send_reply(state: TicketState) -> dict:
    reply = state.get("final_reply") or state["draft"]
    # Mock send - replace with an email / helpdesk API call.
    print(f"\n[SEND] ({state['category']}/{state['urgency']}) -> customer:\n{reply}\n")
    return {
        "messages": [AIMessage(content=reply)],
        "final_reply": reply,
        "status": state["status"] if state.get("status", "").endswith("_by_human") else "sent",
    }


# --------------------------------------------------------------------------- #
# Routing
# --------------------------------------------------------------------------- #
def route_by_category(state: TicketState) -> str:
    return f"{state['category']}_handler"


def route_after_review(state: TicketState) -> str:
    if state["review_passed"]:
        return "human_approval" if state["category"] == "billing" else "send_reply"
    if state["attempts"] < MAX_ATTEMPTS:
        return f"{state['category']}_handler"  # retry with reviewer feedback
    # Out of attempts: don't auto-send a draft that failed QA - a human decides.
    return "human_approval"


# --------------------------------------------------------------------------- #
# Graph
# --------------------------------------------------------------------------- #
HANDLERS = ["billing_handler", "technical_handler", "general_handler"]


def build_graph(checkpointer):
    g = StateGraph(TicketState)
    g.add_node("classify", classify)
    g.add_node("billing_handler", billing_handler)
    g.add_node("technical_handler", technical_handler)
    g.add_node("general_handler", general_handler)
    g.add_node("reviewer", reviewer)
    g.add_node("human_approval", human_approval)
    g.add_node("send_reply", send_reply)

    g.add_edge(START, "classify")
    g.add_conditional_edges("classify", route_by_category, HANDLERS)
    for h in HANDLERS:
        g.add_edge(h, "reviewer")
    g.add_conditional_edges("reviewer", route_after_review, HANDLERS + ["human_approval", "send_reply"])
    g.add_edge("human_approval", "send_reply")
    g.add_edge("send_reply", END)
    return g.compile(checkpointer=checkpointer)


def make_checkpointer(kind: str, db_path: str = "support.db"):
    if kind == "memory":
        return InMemorySaver()
    conn = sqlite3.connect(db_path, check_same_thread=False)
    return SqliteSaver(conn)


# Module-level compiled graph (in-memory checkpointer) for imports / `langgraph dev`.
graph = build_graph(InMemorySaver())


# --------------------------------------------------------------------------- #
# Running tickets
# --------------------------------------------------------------------------- #
def pending_interrupt(app, config):
    snap = app.get_state(config)
    if snap.next:
        for task in snap.tasks:
            if task.interrupts:
                return task.interrupts[0].value
    return None


def cli_approver(info: dict) -> dict:
    print("\n=== HUMAN APPROVAL NEEDED ===")
    print(f"{info['category']} / {info['urgency']}  |  review score {info['review_score']} "
          f"(passed={info['review_passed']}, attempts={info['attempts']})")
    print(f"Customer: {info['customer_message']}\n\nDraft:\n{info['draft']}\n")
    if not info["review_passed"]:
        print(f"Reviewer feedback: {info['review_feedback']}\n")
    choice = input("[a]pprove / [e]dit > ").strip().lower()
    if choice.startswith("e"):
        print("Type the replacement reply, finish with an empty line:")
        lines = []
        while (line := input()) != "":
            lines.append(line)
        return {"action": "edit", "reply": "\n".join(lines)}
    return {"action": "approve"}


def auto_approver(info: dict) -> dict:
    print(f"\n[auto-approve] billing draft (score {info['review_score']}) approved by 'human'.")
    return {"action": "approve"}


def run_ticket(app, thread_id: str, text: str, approver=cli_approver) -> dict:
    config = {"configurable": {"thread_id": thread_id}}
    result = app.invoke({"messages": [HumanMessage(content=text)]}, config)
    while "__interrupt__" in result:
        info = result["__interrupt__"][0].value
        result = app.invoke(Command(resume=approver(info)), config)
    return result


def resume_if_pending(app, thread_id: str, approver=cli_approver):
    config = {"configurable": {"thread_id": thread_id}}
    info = pending_interrupt(app, config)
    if info is None:
        return
    print("Found a ticket waiting for approval on this thread - resuming it.")
    result = app.invoke(Command(resume=approver(info)), config)
    while "__interrupt__" in result:
        result = app.invoke(Command(resume=approver(result["__interrupt__"][0].value)), config)


def run_demo(app):
    scenario = [
        ("demo-priya", "I was charged twice for order #1042"),
        ("demo-priya", "Thanks - roughly when will the extra charge be back on my card?"),  # same thread
        ("demo-marcus", "The app crashes on settings."),
        ("demo-sam", "Do you offer student discounts?"),
    ]
    for thread_id, text in scenario:
        print(f"\n{'=' * 70}\n[{thread_id}] customer: {text}")
        res = run_ticket(app, thread_id, text, approver=auto_approver)
        print(f"-> category={res['category']} urgency={res['urgency']} "
              f"review={res['review_score']} attempts={res['attempts']} status={res['status']}")


def draw_graph(app, png_path="graph.png", mmd_path="graph.mmd"):
    g = app.get_graph()
    with open(mmd_path, "w") as f:
        f.write(g.draw_mermaid())
    print(f"Wrote {mmd_path}")
    try:
        with open(png_path, "wb") as f:
            f.write(g.draw_mermaid_png())  # uses mermaid.ink (needs internet)
        print(f"Wrote {png_path}")
    except Exception as e:  # noqa: BLE001
        print(f"PNG render failed ({e}). Paste {mmd_path} into https://mermaid.live instead.")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--checkpointer", choices=["memory", "sqlite"], default="sqlite")
    p.add_argument("--db", default="support.db", help="SQLite file (sqlite mode)")
    p.add_argument("--thread", default="customer-1", help="thread_id = one customer conversation")
    p.add_argument("--demo", action="store_true", help="run a scripted scenario")
    p.add_argument("--draw", action="store_true", help="write graph.mmd / graph.png and exit")
    args = p.parse_args()

    app = build_graph(make_checkpointer(args.checkpointer, args.db))

    if args.draw:
        draw_graph(app)
        return
    if args.demo:
        run_demo(app)
        return

    print(f"Thread '{args.thread}' using {args.checkpointer} checkpointer. Empty line to quit.")
    resume_if_pending(app, args.thread)
    while True:
        text = input("\ncustomer> ").strip()
        if not text:
            break
        res = run_ticket(app, args.thread, text)
        print(f"(category={res['category']}, urgency={res['urgency']}, "
              f"review={res['review_score']}, attempts={res['attempts']}, status={res['status']})")


if __name__ == "__main__":
    main()
