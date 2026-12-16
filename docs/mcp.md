# MCP server

[← README](../README.md) · **English** | [Українська](uk/mcp.md)

`hr_compass/mcp_server/` puts the HR tools and documents behind the Model Context Protocol, so any MCP host can use
them: our own host (the HR agents' loop), Claude Desktop, Claude Code, MCP Inspector. The server works for
**one employee, fixed when it starts**: no tool takes an employee id.

```
 our host (mcp ask / mcp eval) ─┐                                  hr-compass server (--employee CR-001)
 Claude Desktop / Claude Code ──┼── MCP over stdio ──►  tools      search_docs, get_employee_profile, calculate,
 MCP Inspector ─────────────────┘                                  days_between, business_days, convert_currency,
                                                                   draft_hr_letter, create_contractor_invoice*,
                                                                   submit_claim*
                                                       resources  hr://me, hr://documents, hr://documents/{doc_id}
                                                       prompt     hr_question(question)
 * the SERVER asks the person before it runs (MCP elicitation); --read-only does not list these tools at all
```

```bash
python main.py mcp tools --employee CR-001     # start the server, list tools / resources / prompts (no model, free)
python main.py mcp ask "Яку максимальну екстрену допомогу можна отримати і скільки це в гривнях?" --employee UA-001
python main.py mcp ask "Створи мій інвойс за листопад 2026" --employee CR-001    # the server asks: Allow? [y/N]
python main.py mcp eval                        # the 26 agent tasks with the tools over MCP, ~$0.02
python main.py mcp serve --employee US-001     # the bare server on stdio, for another host
make mcp-tools | make mcp EMPLOYEE=CR-001 | make mcp-eval
```

Connect it to Claude Desktop (`claude_desktop_config.json`) or Claude Code (`.mcp.json`):

```json
{"mcpServers": {"hr-compass": {
  "command": "C:/path/to/HR_Compass/.venv/Scripts/python.exe",
  "args": ["-m", "hr_compass.mcp_server.server", "--employee", "UA-001"],
  "cwd": "C:/path/to/HR_Compass"}}}
```

| What | How |
|---|---|
| one source for both paths | the tool schemas come from the agents' argument models (`agents/tools.py`), the descriptions from `prompts/agents/tools-v2.json`: the direct agents and the MCP server cannot drift apart |
| whose data | `--employee` at start-up (in a product: the user's token). A document of another country or a restricted group answers `ACCESS DENIED (403)` with the reason, a replaced version answers "outdated", never with their text |
| side effects | the server asks the person (elicitation) before an invoice or a claim; a "yes" written by the model does nothing. A host that cannot ask gets `NOT DONE`. `--read-only` removes the tools |
| errors (server) | invalid arguments → the schema rejects them before any code runs; a refusal of the domain ("only contractors invoice the company") → a tool error with that text; a tool body over 20 s → "did not finish"; an unexpected exception → logged with its traceback, the model gets only `internal error (ref …)` |
| errors (host) | broken JSON from the model, an `isError` result, a timeout, a dead or never-started server: a text for the model (`ERROR: …`, `NOT DONE: …`) or a clear message for the person, never a crash mid-conversation |
| logging | stdout carries the protocol, so the server never prints. `logs/mcp-server.log`: one JSON line per call (tool, status, ms, ref, MCP request id, employee id), confirmations, start-up; `logs/mcp-host.log`: connection, calls, confirmations. Arguments and results only with `-v` (personal data). MCP's own logging capability is deprecated since protocol 2026-07-28, so the server does not send log messages to the client |

| Piece | Where |
|---|---|
| the server: tools from the argument models, confirmation, errors, resources, prompt, start-up | `hr_compass/mcp_server/server.py` |
| the host: `mcp_spec`, `call_mcp`, the connection on its own event loop, the eval | `hr_compass/mcp_server/host.py` |
| the CLI | `hr_compass/cli/mcp_command.py` |
| tests without a model: schemas, errors, confirmation, access, the real stdio transport | `tests/mcp_server/` |
| results (`eval-mcp-*.json`; the traces of the cited runs in `traces/<tag>/`) | `evals/mcp/results/` |

Through MCP the agent scores like the direct single agent (pass 0.92 vs 0.91, the same two failed tasks, +1 %
tokens): the transport loses nothing. [REPORT.md, part D](../REPORT.md#part-d-mcp-server).

## Why these tools are an MCP server and not plain function calling

The HR tools and documents are not the chat's private helpers. They are the company's HR data, and the people and
programs that need them are not only this bot:

| Who else uses it | What it needs |
|---|---|
| employees in **Claude Desktop / Claude Code / any MCP client** | ask HR questions where they already work; nobody writes a new integration per client |
| **other agents of the company** (an onboarding agent, a payroll assistant) | the same search with the same access rules and the same confirmed invoices and claims, without copying our code |
| **HR and support** with MCP Inspector | read what a given employee can and cannot see, and test a tool without a model |

What it gives us:
- **The guarantees live where the data lives.** Whose data (fixed when the server starts), which documents (the
  access filter, a 403 with the reason), whether a side effect may happen (the server asks the person by MCP
  elicitation, a model's "yes" does nothing), and the idempotency key of every invoice and claim are server code. A
  host we did not write gets them too; with plain function calling every host would have to repeat them, and one that
  forgot would leak or double-bill.
- **One contract, versioned once.** The schemas come from the Pydantic models, the descriptions from
  `prompts/agents/tools-v2.json`; the direct agents and every MCP host see the same tools.
- **Least privilege by construction.** The server can only do what its tools do: no SQL, no shell, no file paths
  (a `doc_id` is 12 hex characters), `--read-only` drops the side effects, and the model never passes an employee id.
- **It is replaceable and measurable.** The transport costs nothing in quality (part D), and the server can move to
  Streamable HTTP with the user's token without touching the agent.

A refusal is explicit: `read_document` (and the `hr://documents/{doc_id}` resource) answers **`ACCESS DENIED (403)`**
for a document of another country or access group and **outdated** for a replaced version, never its title or text.
The agent is expected to tell the employee why and not to look for a way around it; task f16 checks exactly that, on
the direct agent and over MCP.
