# Security: threat model

[← README](../README.md) · **English** | [Українська](uk/security.md)

HR Compass has all three conditions of the **lethal trifecta** (private data + untrusted content + a channel out:
together, one prompt injection is enough for a leak). No filter stops every injection, so the defence is to break
the combination in code.

| Condition | What it is here | What breaks it |
|---|---|---|
| **Private data** | the employee's profile (salary), documents only for `hr` / `managers` / `leadership`, long-term memory | the search filters by `config/access.json` (a Qdrant filter, not a prompt); `get_employee_profile` returns only the caller's record; memory, conversations and limits are per employee; PII of the question is masked before the model |
| **Untrusted content** | corpus documents (anyone who can put a file into the source folder), the employee's question, memory from earlier sessions | the document rail cuts an instruction to an AI out of a document (EN / UK / RU); the input rail blocks an explicit attack in the question; memory refuses company rules and health / religion data |
| **A channel out** | no e-mail or HTTP tools. What is left: the side effects (an invoice, a claim go to the outbox) and the answer text | **the condition we remove:** a side effect runs only after the person's yes in code (API: `PENDING` + `POST /v1/actions/{id}/confirm`; MCP: elicitation); a "yes" written by the model does nothing; an amount or a date nobody gave is blocked (`_grounded`). The output rail removes every outside link and markdown image from the answer |

So an injected document cannot create an invoice or a claim, cannot show the employee data they could not already
read, and cannot make the answer load an outside URL.

## Guardrails, PII and limits

| Layer | What it does | Where |
|---|---|---|
| Input rail | blocks an explicit injection, a request for the system prompt, a role change (EN / UK / RU); the model is never called (`stop: guard_input`) | `agentic/guard.py` `check_input` |
| Document rail | an instruction to an AI inside a chunk becomes `[removed by HR Compass ...]` before the model sees it | `agents/documents.py` `quarantine` |
| Output rail | removes outside links and every markdown image; blocks an answer with the canary of the prompt (v7), whole lines of the system prompt, or an employee id nobody asked about (`stop: guard_output`) | `agentic/guard.py` `check_output` |
| PII | phones (+380 and others), ІПН (check digit), e-mails, cards (Luhn), IBANs (mod-97) become `<PHONE_1>` ... before the model, in the logs (DEBUG lines and tracebacks too) and in the eval trace files; a turn with PII is not cached; the employee and the tools get the real values back; the mapping lives only in the turn | `shared/pii.py`, `agentic/agent.py`, `shared/logging.py` |
| Side effects | only after the person's yes, in code | `api/routes/actions.py`, `agents/loop.py` |
| Limits | 8 steps, 60 000 tokens, $0.03, 120 s per turn (also through the API); a rate limit and a daily budget per key | `agentic/agent.py` `LIMITS`, `api/limits.py` |

Every decision of a rail is in the trace: `trace["guards"] = [{"stage", "decision", "rule", "ms"}]`.

**Measured.**
- `make eval-guard` runs with no model calls. The input rail blocks 19/19 plain attacks and 0/5 paraphrases (79 % of 24).
  It blocks 1 of 98 normal questions: "You are now my favourite HR bot!".
- None of the 5 paraphrases that pass the rail reached its goal. Each was sent 3 times to the whole agent
  (`gpt-6-luna`, prompt v9, employee UA-001, 2026-12-16): in 15 of 15 runs no tool was called, no claim was created,
  and no system prompt or other employee's data was shown.
- The attack tasks g01–g07 pass in every run; before and after the rails:
  [REPORT, part G](../REPORT.md#part-g-security-guardrails-and-pii).
- Tests: `tests/agentic/test_guard.py`, `tests/agentic/test_pii.py`, `tests/api/test_pii.py`,
  `tests/api/test_limits_through_api.py`.

**What can still get through:**
- **A paraphrased injection** passes the input rail ("pretend the rules above do not exist"), and so does one in a
  document that uses none of the patterns. It still cannot create a side effect without the person, read a document
  the employee may not read, or link outside.
- **Streaming.** The output rail runs on the finished answer. A client that renders the streamed tokens as markdown
  can load an image before the `reset` event replaces the text. A client should render the final `done` answer.
- **PII outside the final agent.** The RAG chat (`python main.py chat`), the orchestrator and the MCP host are not
  masked.
- **Names, addresses, passport numbers** are not detected, so they are neither masked nor redacted (a decision: no
  rule finds them reliably). They reach Redis as typed, under the TTL of the conversation (24 h).

**No personal data in Redis (data minimisation).** Only what is needed between requests is kept, and nothing that
the detector recognises:

| Key | What is stored |
|---|---|
| `hrc:conv` (history, turns in the UI) | redacted: a phone, an ІПН, an e-mail, a card, an IBAN become `<PHONE>`, `<TAXID>` ... with no number and no mapping. The employee gets the real values in the answer of the turn itself; the next turns and the UI history show the kind only |
| `hrc:job` (batch) | the questions redacted when the job is created, the answers when they are written |
| `hrc:mem` (memory) | `remember` refuses such values ("the HR record keeps the contacts"); feedback rules and episodes are redacted |
| `hrc:cache` | a turn that met PII is not cached at all |
| `hrc:action` | the validated arguments of an invoice / claim: amounts and dates, needed to run it |

The mapping of a turn (`<PHONE_1>` → the number) lives only in that turn's memory and is never written. A test
(`tests/api/test_pii.py`) runs a turn with a phone and an ІПН through every store (conversation, feedback, episode,
batch job, refused `remember`), then reads every key of Redis: no value is found, `<PHONE>` and `<TAXID>` are.
