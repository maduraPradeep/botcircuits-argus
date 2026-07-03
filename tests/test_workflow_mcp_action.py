"""End-to-end tests for the non-pausing `mcpAction` step type.

An `mcpAction` step connects to a configured MCP server, invokes one
tool with the step's (slot-interpolated) input, and stores the result
in slots -- no LLM round-trip, same shape as `systemAction`. These
tests exercise the whole path through `wf_local.run_workflow`
(engine + slot persistence) rather than unit-testing the handler in
isolation, so `call_tool_once` is the only thing stubbed out: it's the
one call that would otherwise need a live MCP server.
"""

from __future__ import annotations

import asyncio
import json

import botcircuits.agent.workflow.local as wf_local
import botcircuits.agent.workflow.engine.handlers.mcp_action as mcp_action
from botcircuits.agent.workflow.engine.runner import SegmentResult, run_workflow_engine
from botcircuits.agent.workflow.engine.segments import compute_segments
from botcircuits.agent.workflow.workflow_validator import static_issues


def _var(name: str, dtype: str = "string", description: str = "") -> dict:
    return {"variableName": name, "dataType": dtype, "description": description}


def _record_with_mcp_step() -> dict:
    """start -> lookup (mcpAction, calls docs.search with a slot-filled
    query) -> report (agentAction that references the stored result) so
    a later step can be shown actually consuming the MCP output."""
    return {
        "name": "wf_mcp",
        "description": "test workflow",
        "flow": {
            "start": "start",
            "variables": [_var("topic", "string", "what to search for")],
            "steps": {
                "start": {"type": "start", "next": "lookup"},
                "lookup": {
                    "type": "mcpAction",
                    "settings": {
                        "mcpConnector": {
                            "server": {"name": "docs", "transport": "http",
                                       "url": "https://example.com/mcp"},
                            "tool": "search",
                            "input": {"query": "{topic}"},
                            "resultVariable": "docs_result",
                        }
                    },
                    "next": "report",
                },
                "report": {
                    "type": "agentAction",
                    "settings": {"action": "Summarize docs_result={docs_result}"},
                },
            },
        },
    }


def _write_build(tmp_path, record: dict) -> None:
    build = tmp_path / ".build"
    build.mkdir(parents=True, exist_ok=True)
    (build / f"{record['name']}.json").write_text(
        json.dumps(record), encoding="utf-8"
    )


def _start(tmp_path, monkeypatch, record: dict) -> None:
    monkeypatch.setenv(wf_local.WORKFLOWS_DIR_ENV, str(tmp_path))
    _write_build(tmp_path, record)
    wf_local._SESSIONS.clear()


def _slots_of(result: dict) -> dict:
    """The slots visible to the step the engine just paused/ended on --
    i.e. the workflow state/context a subsequent step (or, here, the
    test) can read the MCP tool's captured result from."""
    return result["messages"][0]["content"]["slots"]


# --- happy path: connects, calls the tool, stores + forwards the result -----

def test_mcp_step_calls_tool_and_stores_result(tmp_path, monkeypatch):
    _start(tmp_path, monkeypatch, _record_with_mcp_step())

    calls: list[tuple[str, str, dict]] = []

    async def fake_call_tool_once(server, tool_name, arguments=None):
        calls.append((server.name, tool_name, arguments))
        return json.dumps({"hits": 3})

    monkeypatch.setattr(mcp_action, "call_tool_once", fake_call_tool_once)

    first = asyncio.run(wf_local.run_workflow("wf_mcp", {}))
    # start falls straight through to the (non-pausing) mcpAction, which
    # runs engine-side and lands on the next pausing step in one call.
    assert first["running_step"] == "report"

    # The tool was actually invoked, with the slot-interpolated input.
    assert calls == [("docs", "search", {"query": "{topic}"})]

    # The (JSON-decoded) result was captured into the workflow's slots --
    # visible to the next step (here, the "report" agentAction) exactly
    # like any other slot.
    slots = _slots_of(first)
    assert slots["docs_result"] == {"hits": 3}
    assert slots["docs_result_ok"] is True
    assert slots["docs_result_error"] is None


def test_mcp_step_input_is_slot_interpolated(tmp_path, monkeypatch):
    record = _record_with_mcp_step()
    _start(tmp_path, monkeypatch, record)

    seen_input: dict = {}

    async def fake_call_tool_once(server, tool_name, arguments=None):
        seen_input.update(arguments or {})
        return "ok"

    monkeypatch.setattr(mcp_action, "call_tool_once", fake_call_tool_once)

    # `topic` is supplied on the very first call (before anything has
    # paused), so it lands in slots ahead of the (non-pausing) mcpAction
    # step and gets substituted into the tool's input.
    asyncio.run(wf_local.run_workflow("wf_mcp", {"topic": "refunds"}))
    assert seen_input == {"query": "refunds"}


# --- failure path: MCP errors are caught, not raised -------------------------

def test_mcp_step_connection_failure_is_handled_not_raised(tmp_path, monkeypatch):
    _start(tmp_path, monkeypatch, _record_with_mcp_step())

    async def failing_call_tool_once(server, tool_name, arguments=None):
        raise ConnectionError("could not reach MCP server")

    monkeypatch.setattr(mcp_action, "call_tool_once", failing_call_tool_once)

    # Must not raise -- the engine keeps walking to the next step with the
    # failure surfaced as slots instead of a crashed workflow.
    result = asyncio.run(wf_local.run_workflow("wf_mcp", {}))
    assert result["running_step"] == "report"
    assert "could not reach MCP server" in "\n".join(result["system_notes"])


def test_mcp_step_failure_sets_ok_and_error_slots(tmp_path, monkeypatch):
    _start(tmp_path, monkeypatch, _record_with_mcp_step())

    async def failing_call_tool_once(server, tool_name, arguments=None):
        raise RuntimeError("tool 'search' returned an error")

    monkeypatch.setattr(mcp_action, "call_tool_once", failing_call_tool_once)

    first = asyncio.run(wf_local.run_workflow("wf_mcp", {"topic": "refunds"}))
    assert first["running_step"] == "report"

    slots = _slots_of(first)
    assert slots.get("docs_result_ok") is False
    assert "returned an error" in (slots.get("docs_result_error") or "")
    assert slots.get("docs_result") is None


# --- validator: malformed connector configs are rejected pre-execution ------

def test_validator_rejects_missing_mcp_connector(tmp_path):
    doc = _record_with_mcp_step()
    del doc["flow"]["steps"]["lookup"]["settings"]["mcpConnector"]
    issues = static_issues(doc, base_dir=tmp_path)
    assert any("mcpConnector" in i for i in issues)


def test_validator_rejects_missing_tool_name(tmp_path):
    doc = _record_with_mcp_step()
    del doc["flow"]["steps"]["lookup"]["settings"]["mcpConnector"]["tool"]
    issues = static_issues(doc, base_dir=tmp_path)
    assert any("tool" in i for i in issues)


def test_validator_rejects_missing_server_name(tmp_path):
    doc = _record_with_mcp_step()
    del doc["flow"]["steps"]["lookup"]["settings"]["mcpConnector"]["server"]["name"]
    issues = static_issues(doc, base_dir=tmp_path)
    assert any("server.name" in i for i in issues)


def test_validator_rejects_stdio_without_command(tmp_path):
    doc = _record_with_mcp_step()
    doc["flow"]["steps"]["lookup"]["settings"]["mcpConnector"]["server"] = {
        "name": "docs", "transport": "stdio",
    }
    issues = static_issues(doc, base_dir=tmp_path)
    assert any("command" in i for i in issues)


def test_validator_accepts_well_formed_mcp_step(tmp_path):
    doc = _record_with_mcp_step()
    assert static_issues(doc, base_dir=tmp_path) == []


# --- production segment-based engine (runner.py + segments.py) --------------
#
# The tests above exercise the LEGACY engine (wf_local.run_workflow ->
# executor.run_flow). These exercise the PRODUCTION engine
# (runner.run_workflow_engine + segments.compute_segments), the path used by
# run_workflow_engine / the real CLI runtime. mcpAction is non-pausing and
# never appears in a segment's `steps` list (segments.py::_pausing is
# unchanged), so `compute_segments` records it into the segment's `mcpSteps`
# list instead, and `run_workflow_engine` invokes it explicitly from there.

def _mcp_flow() -> dict:
    """start -> lookup (mcpAction) -> report (agentAction referencing
    docs_result): one segment, since mcpAction is transparent for batching."""
    return {
        "start": "start",
        "variables": [_var("topic", "string", "what to search for")],
        "steps": {
            "start": {"type": "start", "next": "lookup"},
            "lookup": {
                "type": "mcpAction",
                "settings": {
                    "mcpConnector": {
                        "server": {"name": "docs", "transport": "http",
                                   "url": "https://example.com/mcp"},
                        "tool": "search",
                        "input": {"query": "{topic}"},
                        "resultVariable": "docs_result",
                    }
                },
                "next": "report",
            },
            "report": {
                "type": "agentAction",
                "settings": {"action": "Summarize docs_result={docs_result}"},
            },
        },
    }


def _built(flow: dict) -> dict:
    flow["segments"] = compute_segments(flow)
    return flow


def test_mcp_step_executes_through_production_segment_engine(monkeypatch):
    """mcpAction must run engine-side through run_workflow_engine, not
    silently no-op -- the gap this task closes."""
    calls: list[tuple[str, str, dict]] = []

    async def fake_call_tool_once(server, tool_name, arguments=None):
        calls.append((server.name, tool_name, arguments))
        return json.dumps({"hits": 3})

    monkeypatch.setattr(mcp_action, "call_tool_once", fake_call_tool_once)

    seen_actions: list[list[str]] = []

    async def run_segment(*, actions, branch_variables, system_notes, slots, **_kw):
        seen_actions.append(list(actions))
        return SegmentResult(text="ok", captured_slots={})

    flow = _built(_mcp_flow())
    # A single segment batches "lookup" (transparent, mcpSteps) + "report"
    # (the only pausing step) into one LLM call.
    assert compute_segments(flow)[0]["mcpSteps"] == ["lookup"]

    res = asyncio.run(run_workflow_engine(
        flow, workflow_name="wf_mcp", run_segment=run_segment,
        slots={"topic": "refunds"},
    ))

    assert res.done and not res.paused
    # The tool was actually invoked, with slot-interpolated input -- proof
    # the production engine calls run_mcp_connector instead of no-op'ing.
    assert calls == [("docs", "search", {"query": "refunds"})]

    # The JSON-decoded result is captured into the engine's slots.
    assert res.slots["docs_result"] == {"hits": 3}
    assert res.slots["docs_result_ok"] is True
    assert res.slots["docs_result_error"] is None

    # It ran BEFORE the segment's LLM call, so the later "report" step's
    # action text (already resolved by the time run_segment saw it) reflects
    # the MCP result.
    assert '"hits": 3' in seen_actions[0][0]


def test_mcp_step_failure_is_handled_not_raised_in_production_engine(monkeypatch):
    async def failing_call_tool_once(server, tool_name, arguments=None):
        raise ConnectionError("could not reach MCP server")

    monkeypatch.setattr(mcp_action, "call_tool_once", failing_call_tool_once)

    async def run_segment(*, actions, branch_variables, system_notes, slots, **_kw):
        return SegmentResult(text="ok", captured_slots={})

    res = asyncio.run(run_workflow_engine(
        _built(_mcp_flow()), workflow_name="wf_mcp", run_segment=run_segment,
    ))

    # Must not raise -- the engine keeps walking with the failure surfaced
    # as slots instead of a crashed run.
    assert res.done and not res.paused
    assert res.slots.get("docs_result_ok") is False
    assert "could not reach MCP server" in (res.slots.get("docs_result_error") or "")
    assert res.slots.get("docs_result") is None


def test_mcp_step_branches_on_its_own_result_in_production_engine(monkeypatch):
    """An mcpAction can carry `choices` and branch on the result it just
    produced (mirrors legacy executor.py's immediate-branch behavior) --
    exercised here as the segment's own `branchStep`."""
    flow = {
        "start": "start",
        "variables": [],
        "steps": {
            "start": {"type": "start", "next": "call"},
            "call": {
                "type": "mcpAction",
                "settings": {
                    "mcpConnector": {
                        "server": {"name": "docs", "transport": "http",
                                   "url": "https://example.com/mcp"},
                        "tool": "search",
                        "resultVariable": "docs_result",
                    }
                },
                "next": "fail_path",
                "choices": [{
                    "operator": "OR",
                    "expressionList": [
                        {"variable": "docs_result_ok", "operator": "is", "value": True}
                    ],
                    "next": "ok_path",
                }],
            },
            "ok_path": {"type": "agentAction", "settings": {"action": "found it"}},
            "fail_path": {"type": "agentAction", "settings": {"action": "not found"}},
        },
    }

    async def fake_call_tool_once(server, tool_name, arguments=None):
        return json.dumps({"hits": 1})

    monkeypatch.setattr(mcp_action, "call_tool_once", fake_call_tool_once)

    seen_actions: list[list[str]] = []

    async def run_segment(*, actions, branch_variables, system_notes, slots):
        seen_actions.append(list(actions))
        return SegmentResult(text="ok", captured_slots={})

    flow = _built(flow)
    assert flow["segments"][0]["branchStep"] == "call"
    assert flow["segments"][0]["mcpSteps"] == ["call"]

    res = asyncio.run(run_workflow_engine(
        flow, workflow_name="wf_mcp_branch", run_segment=run_segment))

    assert res.done and not res.paused
    assert res.slots["docs_result_ok"] is True
    # The engine followed the "ok_path" branch, chosen deterministically
    # from the MCP result the engine itself just wrote into slots.
    assert seen_actions and seen_actions[-1] == ["found it"]
