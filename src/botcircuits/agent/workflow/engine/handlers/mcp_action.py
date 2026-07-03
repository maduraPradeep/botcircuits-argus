"""mcpAction step handler -- non-pausing, connects to an MCP server and
invokes one tool synchronously, engine-side.

Mirrors systemAction's shape (no LLM round-trip, branches immediately
against already-known values) but instead of just recording an audit
note, it actually calls out to an MCP server and stores the tool's
response in slots so a later step (agentAction prompt, systemAction
note, or another mcpAction's input) can use it.

settings.mcpConnector shape (JSON):

    server:
      name: docs                 (required; namespaces the tool)
      transport: stdio|http|sse  (required)
      command / args / env       (stdio transport)
      url / authorization_token  (http/sse transport)
    tool: search                 (required; MCP tool name)
    input: mapping of tool arguments; string values may contain
      SLOTNAME placeholders that get interpolated from workflow slots
    resultVariable: docs_result  (required; slot to store the result in)

On success resultVariable holds the tool's response (JSON-decoded when
possible, else the raw text), resultVariable_ok is True, and
resultVariable_error is None.

On a connection, auth, or invocation failure, nothing is raised --
resultVariable is set to None, resultVariable_ok to False, and
resultVariable_error to the failure message, so the workflow can
branch on resultVariable_ok instead of crashing the engine.
"""

from __future__ import annotations

import json
from typing import Any

from botcircuits.agent.mcp import MCPServer, call_tool_once
from botcircuits.agent.workflow.engine.state import WorkflowStateContext
from botcircuits.agent.workflow.engine.utils import fill_text_with_slots

_SERVER_FIELDS = {
    "name", "mode", "url", "authorization_token", "transport",
    "command", "args", "env", "require_approval", "allowed_tools",
}


def _resolve_value(value: Any, session_context: dict) -> Any:
    """Interpolate slot placeholders inside strings; recurse into
    dicts/lists so a step's input can reference slots at any depth."""
    if isinstance(value, str):
        return fill_text_with_slots(value, session_context)
    if isinstance(value, dict):
        return {k: _resolve_value(v, session_context) for k, v in value.items()}
    if isinstance(value, list):
        return [_resolve_value(v, session_context) for v in value]
    return value


def _build_server(cfg: dict) -> MCPServer:
    unknown = set(cfg) - _SERVER_FIELDS
    if unknown:
        raise ValueError(
            "mcpConnector.server has unknown field(s): " + str(sorted(unknown))
        )
    return MCPServer(**cfg)


def _set_slot(
    session_context: dict,
    state_context: WorkflowStateContext,
    name: str,
    value: Any,
) -> None:
    """Write a slot both into the live session context (so later steps in
    THIS walk see it immediately, same as systemAction bookkeeping) and
    into the persisted saved session (so it survives to the next turn)."""
    session_context.setdefault("slots", {})[name] = value
    journey_slots = (
        state_context.saved_session.setdefault("slots", {})
        .setdefault(state_context.current_journey, {})
    )
    journey_slots[name] = value


async def _run_mcp_call(
    step: dict,
    settings: dict,
    resolve_ctx: dict,
) -> tuple[str, str, dict[str, Any]]:
    """Engine-agnostic core: resolves `settings.mcpConnector`, invokes the
    tool, and returns `(note, result_variable, slot_updates)` -- never
    raises. `resolve_ctx` is the slot-interpolation context in the shape
    `fill_text_with_slots` expects (`{"slots": {...}}`).

    Both engines wrap this: the legacy engine writes `slot_updates` into
    its session/journey-persisted context via `_set_slot`; the production
    segment engine writes them straight into its flat `slots` dict.
    """
    connector = settings.get("mcpConnector")
    if not isinstance(connector, dict):
        return "mcpAction step has no mcpConnector configured -- skipped.", "", {}

    tool_name = connector.get("tool")
    result_variable = connector.get("resultVariable") or "sys_mcp_result"
    server_cfg = connector.get("server") or {}
    raw_input = connector.get("input") or {}

    try:
        if not isinstance(tool_name, str) or not tool_name.strip():
            raise ValueError("mcpConnector.tool is required")
        if not isinstance(server_cfg, dict) or not server_cfg.get("name"):
            raise ValueError("mcpConnector.server.name is required")

        resolved_input = _resolve_value(raw_input, resolve_ctx)
        server = _build_server(server_cfg)
        text = await call_tool_once(server, tool_name, resolved_input)

        value: Any = text
        try:
            value = json.loads(text)
        except (json.JSONDecodeError, TypeError):
            pass

        note = (
            "Called MCP tool " + repr(tool_name) + " on server "
            + repr(server_cfg.get("name")) + " -- result stored in "
            + result_variable + "."
        )
        return note, result_variable, {
            result_variable: value,
            result_variable + "_ok": True,
            result_variable + "_error": None,
        }
    except Exception as exc:  # noqa: BLE001 -- deliberately broad: any
        # connection/auth/invocation failure becomes a handled step
        # failure, not a crashed workflow engine.
        note = "MCP tool " + repr(tool_name) + " call failed: " + str(exc)
        return note, result_variable, {
            result_variable: None,
            result_variable + "_ok": False,
            result_variable + "_error": str(exc),
        }


async def run_mcp_connector(
    step: dict,
    settings: dict,
    session_context: dict,
    state_context: WorkflowStateContext,
) -> str:
    """Legacy engine entry point. Execute settings.mcpConnector and return
    an audit-note string (same convention as systemAction's note)
    describing what happened.

    Never raises -- connection/auth/invocation errors are caught and
    surfaced as a handled step failure via resultVariable_ok /
    resultVariable_error slots instead of propagating.
    """
    note, _result_variable, updates = await _run_mcp_call(step, settings, session_context)
    for name, value in updates.items():
        _set_slot(session_context, state_context, name, value)
    return note


async def run_mcp_action_on_slots(
    step: dict,
    settings: dict,
    slots: dict[str, Any],
) -> str:
    """Production segment-engine entry point (`engine/runner.py`). Same
    MCP call as `run_mcp_connector`, but `slots` is the engine's own flat
    slot dict -- there's no separate session/journey to persist into, so
    the result is written straight into it.

    Never raises, same error-handling contract as `run_mcp_connector`.
    """
    note, _result_variable, updates = await _run_mcp_call(step, settings, {"slots": slots})
    slots.update(updates)
    return note
