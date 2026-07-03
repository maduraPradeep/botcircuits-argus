# MCP Connector Workflow Steps — Implementation Summary

**Date:** 2026-07-03 (updated same day — production-engine wiring closed)
**Task:** Add support for MCP connectors to the workflow steps.

---

## 1. What Was Built

A new non-pausing workflow step type, `mcpAction`, that lets a workflow step connect to an
MCP server, invoke one tool, and store the result in slots for later steps to consume —
without an LLM round-trip.

Components delivered:

- **`src/botcircuits/agent/mcp.py`** — `call_tool_once(server, tool_name, arguments)`: opens
  a single `LocalMCPManager` session against one `MCPServer`, calls the named tool once,
  returns its text result, and tears the session down. Reuses `LocalMCPManager` so
  connection/transport handling (stdio/http/sse) has one implementation. Raises on
  connection/auth/tool failure — the caller decides how to turn that into a handled failure.
- **`src/botcircuits/agent/workflow/engine/handlers/mcp_action.py`** (new) —
  `run_mcp_connector(step, settings, session_context, state_context)`: reads
  `settings.mcpConnector` (`server`, `tool`, `input`, `resultVariable`), slot-interpolates
  `input` (recursively through dicts/lists via `fill_text_with_slots`), builds an `MCPServer`,
  calls `call_tool_once`, JSON-decodes the result when possible, and writes
  `resultVariable` / `resultVariable_ok` / `resultVariable_error` into both the live session
  slots and the persisted saved-session slots. Wraps the whole call in a broad
  `except Exception` so a connection/auth/invocation failure never propagates — it becomes a
  handled step failure instead.
- **`src/botcircuits/agent/workflow/engine/executor.py`** — `_invoke_step` is now `async`;
  a new `mcpAction` branch calls `run_mcp_connector`, appends its audit note to
  `systemNotes`, and evaluates `choices` immediately afterward (same shape as
  `systemAction` — non-pausing, branches on the value the call just produced).
- **`src/botcircuits/agent/tools/builtins/build_workflow.py`** — `mcpAction` added to
  `SUPPORTED_STEP_TYPES`; build-time `_validate_workflow` requires
  `mcpConnector.{tool, resultVariable, server.name}`; `_step_summary` renders
  `MCP call: <server>.<tool>` for these steps.
- **`src/botcircuits/agent/workflow/workflow_validator.py`** — `static_issues()` validates
  `mcpAction` steps pre-execution: connector object presence, non-empty `tool` and
  `resultVariable`, `server.name` required, `transport` must be one of `stdio`/`http`/`sse`,
  `stdio` requires `command`, `http`/`sse` require `url`, and `input` (if present) must be an
  object.
- **`tests/test_workflow_mcp_action.py`** (new) — 9 tests through the real
  `wf_local.run_workflow` engine path, stubbing only `call_tool_once`: happy path (tool
  called with slot-interpolated input, result stored and visible to the next step),
  slot interpolation, two failure-handling tests (connection error, tool-invocation error —
  both verify the run does not raise and `_ok`/`_error` slots are set correctly), and 5
  validator tests (missing connector, missing tool, missing server.name, stdio without
  command, and a well-formed step passing with zero issues).

## 2. Architecture

This codebase has **two workflow engines**, and `mcpAction` is now wired into both:

- **Legacy/local engine** — `agent/workflow/engine/executor.py`'s `run_flow`, driven by
  `agent/workflow/local.py`'s `run_workflow`. The LLM re-invokes the workflow tool one step
  at a time. `mcpAction` is fully wired here via `handlers/mcp_action.py::run_mcp_connector`.
- **Production segment-based engine** — `agent/workflow/engine/runner.py`'s
  `run_workflow_engine` plus `agent/workflow/engine/segments.py`'s `compute_segments`. The
  engine owns the loop and groups branch-delimited steps into segments, calling the LLM once
  per segment. This is the path used by `python -m botcircuits.runtime.run_workflow` / the
  CLI runtime (see `docs/plans/workflow-execution-performance.md`, which profiles exactly
  this engine). **`mcpAction` is now implemented here too.** `segments.py::_pausing()` is
  unchanged — `mcpAction` still isn't a pausing step type and never joins a segment's
  `steps` list — but `compute_segments` now records every `mcpAction` step it walks
  transparently into a new `mcpSteps` list on the segment (in walk order, including the
  segment's own `branchStep` when an `mcpAction` branches on its own result).
  `run_workflow_engine` walks that list explicitly before building the segment's action text
  or evaluating Tier-0/branch choices, calling
  `handlers/mcp_action.py::run_mcp_action_on_slots` (a thin wrapper around the same
  engine-agnostic `_run_mcp_call` core `run_mcp_connector` uses, writing results straight
  into the engine's flat `slots` dict instead of the legacy session/journey context) — so an
  `mcpAction` step run through the production engine now actually calls the MCP tool instead
  of silently no-op'ing.

Data flow (legacy path):

`settings.mcpConnector.input` → slot-interpolated (`fill_text_with_slots`, recursing into
nested dicts/lists) → `MCPServer` built from `server` config → `call_tool_once` opens a
`LocalMCPManager` session, resolves the qualified tool name (`<server.name>::<tool>`),
invokes it, tears the session down → text result JSON-decoded when possible → written to
`resultVariable` (+ `_ok`, `_error`) in both the live session context (so later steps in the
*same* walk see it) and the persisted saved session (so it survives to the next turn).

Error handling: any failure inside the shared `_run_mcp_call` core — malformed connector
config, connection refusal, auth failure, unknown tool name, or a runtime tool error — is
caught by one broad `except Exception`, which sets `resultVariable_ok = False` and
`resultVariable_error = str(exc)` and returns an audit-note string instead of raising. Both
`run_mcp_connector` (legacy) and `run_mcp_action_on_slots` (production) share this core, so
neither engine crashes on an MCP failure; each keeps walking to the next step.

## 3. Acceptance Criteria Checklist

| # | Criterion | Status |
|---|---|---|
| 1 | Step definitions can specify an MCP connector (server + tool/resource) | **Met** — `mcpAction` steps carry `settings.mcpConnector.{server, tool, input, resultVariable}`, recognized by the builder and both engines' validators. |
| 2 | At execution time, correctly connects, invokes the tool, and captures the response into workflow state | **Met** — true for both the legacy `executor.py` path (`run_mcp_connector`) and the production segment engine (`runner.py`'s `mcpSteps` walk calling `run_mcp_action_on_slots`). |
| 3 | Connection/auth/invocation errors are caught and surfaced as a handled step failure, not a crash | **Met**, both engines — verified by `test_mcp_step_connection_failure_is_handled_not_raised` / `test_mcp_step_failure_sets_ok_and_error_slots` (legacy) and `test_mcp_step_failure_is_handled_not_raised_in_production_engine` (production). |
| 4 | Existing steps without an MCP connector continue to execute unchanged | **Met** — `mcpAction` is purely additive; `segments.py::_pausing` is unchanged (mcpAction still never joins `steps` or forces its own segment boundary), and other step types' branches in `executor.py` and `SUPPORTED_STEP_TYPES` are untouched. |
| 5 | Schema/config validation accepts and validates the new fields, rejecting malformed configs before execution | **Met** — `build_workflow.py::_validate_workflow` (build time) and `workflow_validator.py::static_issues` (pre-execution) both validate connector shape; covered by 5 validator tests. |
| 6 | At least one end-to-end test/example demonstrates a step calling an MCP tool and using its output in a later step | **Met, both engines** — `test_mcp_step_calls_tool_and_stores_result` (legacy, via `wf_local.run_workflow`) and `test_mcp_step_executes_through_production_segment_engine` / `test_mcp_step_branches_on_its_own_result_in_production_engine` (production, via `run_workflow_engine` + `compute_segments`) each drive `start → lookup (mcpAction) → report`-shaped flows end to end. |

**Net: 6 of 6 criteria fully met**, for both the legacy and production engines. Full suite
(`uv run pytest tests/`) was executed and passes: 307 passed, including all 12 tests in
`tests/test_workflow_mcp_action.py` (9 legacy/validator + 3 production-engine).

## 4. Setup and Deployment Instructions

No new dependencies — this reuses the existing `LocalMCPManager`/`MCPServer` machinery in
`agent/mcp.py`.

1. Author an `mcpAction` step in a workflow definition:

   ```json
   {
     "type": "mcpAction",
     "settings": {
       "mcpConnector": {
         "server": {"name": "docs", "transport": "http", "url": "https://example.com/mcp"},
         "tool": "search",
         "input": {"query": "{topic}"},
         "resultVariable": "docs_result"
       }
     },
     "next": "report"
   }
   ```

   For `stdio` transport, supply `command` (+ optional `args`/`env`) instead of `url`.
   String values inside `input` may reference slots by name (e.g. `"{topic}"`).

2. Downstream steps read `docs_result`, `docs_result_ok`, and `docs_result_error` like any
   other slot to branch on success/failure or use the captured value.

3. Build the workflow as usual — `build_workflow.py`'s validation will reject a malformed
   `mcpConnector` (missing `tool`/`resultVariable`/`server.name`) before it's written.

4. Run pre-deployment validation — `workflow_validator.static_issues(doc)` — to catch
   transport-specific misconfiguration (e.g. `stdio` without `command`, `http`/`sse` without
   `url`) before execution.

5. Execute via either engine — `mcpAction` now actually calls the MCP tool on both the
   **legacy path** (`botcircuits.agent.workflow.local.run_workflow`) and the **production
   segment engine** (`run_workflow_engine` / `python -m botcircuits.runtime.run_workflow`,
   the CLI runtime).

6. Tests: `uv run pytest tests/test_workflow_mcp_action.py` (12 tests) or the full suite
   `uv run pytest tests/` (307 tests). Both were actually executed (not just reviewed) in
   this session and pass. Direct `.venv/bin/pytest`/`.venv/bin/python3` invocations require
   interactive Bash-permission approval in this environment; `uv run pytest` is
   pre-approved and equivalent (same `.venv` interpreter).

## 5. Review History

- **Recorded reroute** — `.botcircuits/workflows/.runs/safe_agentic_workflow.json` (session
  `044775423a0843a1836ece7e8ff70229`) captured this feedback at the `frontend_coding_agent`
  step: *"Edit/Write permission is now available in this session — please proceed with
  wiring mcpAction support into the production segment-based engine (segments.py +
  runner.py), not just the legacy executor.py, and add the missing end-to-end test/example
  workflow for acceptance criterion 6."*
  - The end-to-end test half of that request **was delivered**
    (`tests/test_workflow_mcp_action.py`, including 3 production-engine-specific tests).
  - The production-engine wiring half **is now delivered**: `segments.py::compute_segments`
    records `mcpAction` steps into each segment's `mcpSteps` list (leaving `_pausing`
    unchanged), and `runner.py::run_workflow_engine` walks that list and calls
    `run_mcp_action_on_slots` before the segment's LLM call/branch evaluation.
- No other architect findings, automated review issues, or a recorded human-approval
  decision were available to this documentation step.
- The full test suite (`uv run pytest tests/`, 307 tests) was executed in this session and
  passes, closing the previously-flagged gap between "reviewed by inspection" and "actually
  run."

## 6. Future Improvements

- `call_tool_once` opens and tears down a fresh MCP session per call — fine for occasional
  use, wasteful for a workflow that calls the same server repeatedly in a loop. Consider
  session reuse across consecutive `mcpAction` steps targeting the same server within one
  run.
- The task description says "server + tool/**resource** reference," but only tool invocation
  is implemented — MCP resource reads are not supported. Worth a follow-up if resource
  access is actually needed.
- `authorization_token` in `mcpConnector.server` is not slot-interpolated (`_resolve_value`
  only touches `input`), so today it must be a literal in the workflow file. Decide whether
  it should support slot/env interpolation before this reaches a workflow with real
  credentials.
