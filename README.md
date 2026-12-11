# Support Ticket Agent (LangGraph)

Classify -> route -> draft -> LLM review loop (max 3 attempts) -> human approval -> send.
Conversation state persists per `thread_id`, so a customer can come back later on the same thread.

![graph](graph.png)

## Files
- `support_agent.py` - the whole agent; the compiled graph comes from `build_graph(checkpointer)`
- `graph.png` / `graph.dot` - rendered graph. `python support_agent.py --draw` also writes `graph.mmd` / `graph.png` straight from LangGraph
- `requirements.txt`

## How it works
1. **classify** - LLM returns category (billing / technical / general) and urgency (low / medium / high). It also resets all per-ticket state.
2. **route** - conditional edge to `billing_handler`, `technical_handler` or `general_handler`.
3. **handler** - drafts a reply. The billing handler calls a `lookup_order` tool (mock order data: 1042, 1043, 1044) in a small tool loop.
4. **reviewer** - LLM returns `score` (1-10) and `feedback`. Pass = score >= 7. On fail, loops back to the same handler with the feedback; max 3 attempts.
5. **human_approval** - `interrupt()` for billing tickets (and for any ticket still failing review after 3 attempts). The human approves or edits the draft.
6. **send_reply** - mock send (prints), appends the reply to the conversation, ends.

## Run
```bash
pip install -r requirements.txt
export GOOGLE_API_KEY=your-gemini-key        # free key from https://aistudio.google.com
python support_agent.py --demo --db demo.db  # scripted scenario, auto-approves billing drafts
python support_agent.py --thread priya-001   # interactive, SQLite (default) -> support.db
python support_agent.py --thread priya-001 --checkpointer memory   # in-memory, lost on exit
python support_agent.py --draw               # write graph.mmd / graph.png
```
Windows PowerShell: `$env:GOOGLE_API_KEY="your-key"`. In Google Colab, prefix shell commands with `!`
and set the key with `os.environ["GOOGLE_API_KEY"] = "..."`.

Try: `I was charged twice for order #1042` (billing), `The app crashes on settings` (technical),
`Do you offer student discounts?` (general), then a follow-up on the same thread.

## LLM
Google Gemini via `langchain-google-genai`, default model `gemini-3.5-flash-lite` (free-tier key).
Override with `SUPPORT_LLM_MODEL=<model>`; use a stronger model only for the reviewer with
`SUPPORT_REVIEWER_MODEL=<model>`. Model names change often - if you get a 404 NOT_FOUND, the error message
usually names the current replacement. The free tier can return 503/429 under load; the client retries
with backoff, and re-running after a minute normally works.

## What was tested (run in Google Colab with a real Gemini key)
- Classification and routing for billing / technical / general tickets.
- Billing order lookup: replies used the mock order data (duplicate charge, 5-7 day refund policy).
- Review retry loop: saw `attempts=2` with default pass score 7.
- Max-attempts path: with the pass score temporarily raised to 11, every ticket reached `attempts=3` and went to human approval, including technical and general ones.
- Human approval interrupt for billing tickets, resumed with `Command(resume=...)`.
- SQLite persistence: in a fresh Python process, `support.db` returned the earlier messages of the same `thread_id`, and a new message continued the conversation in context.
- Not run: the interactive CLI with a real person typing approve/edit, and `InMemorySaver` was only exercised indirectly (SQLite is the default).

## Known limitation
The reviewer is the same kind of LLM as the drafter and has no source of truth for company policy, so it can
pass a draft that states an unsupported fact. This happened during testing: the general handler once invented
"we do not offer student discounts" and later "we do offer special pricing", and the reviewer scored both 10.
Tightening the general-handler and reviewer prompts (the general handler is now told it knows nothing about
company offerings) fixed it in later runs, but prompts are not a guarantee. A real deployment would give the
general handler a FAQ / knowledge-base tool and check claims against it. Models also sometimes add small
unsupported phrases like "still" or "following up".

## Something tricky
Persistent threads vs. per-ticket state. `messages` must accumulate across tickets, but fields like
`attempts`, `draft` and `review_feedback` must not - otherwise a returning customer's second ticket
starts with `attempts=3` and skips straight to approval. The `classify` node therefore resets all
per-ticket fields on every new message. Related gotchas: on resume, `interrupt()` re-runs its node
from the top, so `human_approval` has no side effects before the interrupt call; and a request that fails
mid-run (e.g. a 503) leaves the customer's message saved in the thread without a reply.
