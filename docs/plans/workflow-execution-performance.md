# Workflow Execution Performance Analysis

**Date:** 2026-07-03
**Scope:** The deterministic workflow engine (`run_workflow_engine`) driven through the
`claude-code` CLI runtime — the path used by `python -m botcircuits.runtime.run_workflow`
and the workflow-running skill.
**Evidence:** Session traces in `.botcircuits/sessions/` (5 runs, Jul 2–3), plus source
review of `agent/workflow/engine/runner.py`, `runtime/providers/claude_code.py`,
`runtime/cli_exec.py`, `runtime/detect.py`, and `runtime/result.py`.

---

## 1. Summary

The engine loop itself is deterministic and effectively free. All of the observed
slowness lives in **how each segment reaches the LLM**:

1. **Every segment spawns a fresh headless `claude -p` process.** Each spawn boots all
   globally-configured MCP servers and re-pays a ~40K-token prompt. Measured floor:
   **10–16 s per step, even for trivial steps** (asking a question, formalizing
   requirements).
2. **Tier-2 slot backfill spawns a *second* full CLI process at branch points.** In the
   worst measured run, 49 such calls consumed **192 s — 50 % of total wall time — and
   resolved zero slots**.
3. **CLI failures are silent and degrade into loops.** A run whose every CLI call
   returned unparseable output was treated as a sequence of valid empty results; the
   branch fell to its default every time and the engine re-ran the same segment
   **50 times** (386 s of wall time producing nothing).
4. **Segment bundling can create opaque mega-calls.** The `safe_agentic_workflow`
   compiles `init_pipeline_state → frontend → backend → database → qas_validation` into
   ONE segment: a single headless process implementing an entire feature, with no
   incremental feedback and a hard 600 s timeout that discards all work on expiry.

---

## 2. Measured evidence

### 2.1 Run-level profile

| Session | Workflow | Wall time | LLM calls | Segment-call time | Slot-resolve time |
|---|---|---:|---:|---:|---:|
| `00429a12…` | agentic-loop | 386.5 s | 50 | 193.7 s | **192.2 s** |
| `044775…` | safe_agentic_workflow | 84 s+ (unfinished) | 3+ | 41.8 s+ | — |
| `537c98…` | agentic-loop | 89.1 s | 13 | 46.0 s | ~43 s |
| `ac0a73…` | agentic-loop | 77.5 s | 9 | 42.8 s | ~34 s |

Time by trace transition for the 386 s run:

```
193.7 s  action_before -> action_after   (segment CLI calls)
192.2 s  action_after  -> slot_resolve   (Tier-2 backfill CLI calls)
  0.4 s  everything else (engine navigation, branch eval, persistence)
```

### 2.2 Per-call profile (healthy run, `safe_agentic_workflow`)

| Step | Wall time | input_tokens (uncached) | cache_read | cache_write | output |
|---|---:|---:|---:|---:|---:|
| `collect_task` (question) | 15.0 s | 19,326 | 41,400 | 29,863 | 666 |
| `collect_task` (resume) | 15.9 s | 19,357 | 21,336 | 4,512 | 874 |
| `requirements_gate` | 11.0 s | 19,357 | 21,336 | 4,937 | 621 |

Observations:

- **~40K prompt tokens and 11–16 s to execute steps whose real payload is under 1K
  tokens.** The overhead is the spawned CLI's own system prompt, project context, and
  MCP tool schemas — not the segment.
- The `collect_task` call is a **`question` step whose text is statically stored in the
  workflow JSON**. 15 s and ~20K tokens were spent asking the model to print back a
  question the engine already had.
- ~19K tokens re-billed uncached on *every* call: each `claude -p` invocation is a new
  session, so cache reuse is partial at best.

### 2.3 The pathological run (`agentic-loop`, 386 s)

- `step_enter` counts: `collect_task ×1`, **`plan_reviewer ×50`**.
- All 50 segment calls returned `captured_slots: {}` — the CLI output never matched the
  JSON contract (empty/unparseable stdout).
- All 49 Tier-2 `slot_resolve` calls requested `has_feedback` / `review_iteration` and
  resolved `{}` — there was no user message or new context to extract from, so each
  ~4–8 s CLI spawn was a guaranteed no-op.
- With no slots ever filled, `evaluate_choices` fell to the default branch every
  iteration → the same cycle re-ran until the run was killed. The only guard is the
  global `_MAX_SEGMENTS = 500`, which would have allowed this to spin for roughly an
  hour.

---

## 3. Root causes

### RC-1: Process-per-segment architecture pays fixed overhead N times

`ClaudeCodeRuntime.run_segment` → `run_cli` spawns `claude -p <prompt>
--output-format json` per segment (`detect.py` registry, `cli_exec.py`). With
`cwd` = the project directory, every spawn:

- boots the CLI and **all globally-configured MCP servers** (currently: `MCP_DOCKER`,
  `notebooklm-mcp`, `stitch`, `gitnexus`) and loads their tool schemas into context;
- assembles a fresh session (system prompt + project `CLAUDE.md` + tools) — the
  ~19K uncached input tokens seen on every call;
- pays cache writes for a session that is thrown away one segment later.

### RC-2: LLM calls made for work the engine can do itself

- **`question` steps**: the engine hands the static question text to the CLI just to
  have it echo `{"paused": true, "question": …}` back.
- **`systemAction` steps** (e.g. `init_pipeline_state`: "Set qas_iteration=0, …"): the
  prose is bundled into the segment prompt for the *model* to perform. Slot arithmetic
  becomes a model obligation — wasteful, and unreliable: the iteration caps
  (`qas_iteration equals 3`) only work if the model remembers to increment a counter.

### RC-3: Tier-2 backfill is expensive, unconditional, and un-memoized

`ClaudeCodeRuntime.resolve_slots` spawns a **full** `claude` (with the same MCP/context
boot as RC-1) to perform a strict-JSON extraction task. It runs whenever a branch
variable is unfilled after Tier-1, even when:

- `__last_user_message__` is empty and no new context exists (nothing to extract from —
  the 49 wasted calls in §2.3), and
- the identical (step, context) extraction already ran and failed on a previous loop
  iteration.

### RC-4: No failure signal from the CLI boundary

`segment_result_from_stdout` converts unparseable/empty stdout into an
empty-but-valid `SegmentResult`; `run_cli` reports non-zero exits only via a stderr
print. The engine cannot distinguish "the model genuinely observed nothing" from "the
CLI crashed", so a broken runtime silently drives default-branch navigation (and, in
cyclic graphs, loops).

### RC-5: Branch-delimited bundling has no weight limit

Segment compilation bundles every non-branching step run into one call. For the SAFe
workflow that makes one process responsible for four heavyweight coding/validation
actions serially, under a single 600 s timeout (`RuntimeConfig.timeout`), with all
work discarded as an empty capture on expiry. It also serializes the three coding
agents, which are independent by design.

### RC-6 (minor)

- Data variables (`AVAILABLE DATA` block) are re-serialized into **every** later
  segment prompt — large values (scraped lists, task data) are re-billed as input on
  each call.
- `resolve_item_facts` runs per-item subprocesses sequentially.
- `_data_variables` / `_branch_variable_names` are recomputed per loop iteration
  (negligible CPU; not worth acting on).

---

## 4. Recommendations (ranked by impact ÷ effort)

### P0 — Quick wins (small, contained; ~half of typical run wall-time)

| # | Change | Where | Expected effect |
|---|---|---|---|
| 1 | **Engine-native `question` steps**: when a segment is a single `question` step with static (slot-interpolated) text, pause directly with that text — no CLI call. | `runner.py` | −1 full spawn (~15 s, ~40K tokens) per question step |
| 2 | **Engine-native `systemAction` slot ops**: support a declarative `set`/`increment` spec on `systemAction` steps executed by the engine; keep prompt-prose fallback for un-migrated flows. | `runner.py` + build | Deterministic counters (fixes loop caps), −LLM work per reset/init step |
| 3 | **Guard Tier-2**: skip `resolve_slots`' CLI leg when there is no extraction source (empty `__last_user_message__`, no new slot context since last attempt). | `claude_code.py` | Eliminates the 100 %-waste calls (§2.3: 192 s of 386 s) |
| 4 | **Memoize Tier-2** per (step, context-hash) within a run so reroute loops don't re-run identical failed extractions. | `claude_code.py` or runner | Removes repeat cost in cyclic flows |
| 5 | **Fail loudly**: when `res.ok` is false or stdout yields no contract object, return a paused/error `SegmentResult` instead of an empty capture; add a no-progress guard (same segment entered with identical slots N times → abort with diagnostic). | `claude_code.py`, `result.py`, `runner.py` | Converts silent 386 s spins into an immediate, actionable error |

### P1 — Per-spawn overhead reduction

| # | Change | Where | Expected effect |
|---|---|---|---|
| 6 | Add `--strict-mcp-config --mcp-config '{}'` to the default `claude-code` argv (opt back in per workflow when a flow actually needs an MCP server). | `detect.py` registry / settings | Removes MCP boot + tool-schema tokens from every spawn |
| 7 | **Model tiering**: pin cheap models per role — `--model haiku` for Tier-2 extraction and for gate/report segments; keep the default model for coding segments. The `agents` map + `_MODEL_FLAG` plumbing already exists. | workflow `agents` map, `claude_code.py` | Large latency + cost cut on non-coding calls |
| 8 | `--max-turns` cap for report-only segments. | argv template | Bounds worst-case segment time |

### P2 — Structural (biggest single latency win, larger effort)

| # | Change | Expected effect |
|---|---|---|
| 9 | **Session reuse**: keep ONE `claude` process alive per run via `-p --input-format stream-json --output-format stream-json` (or `--resume <session-id>` per segment). Segments become messages to a warm session instead of cold spawns. | Amortizes CLI boot, MCP init, and cache writes across the run; turns the 10–16 s floor into ~1–3 s per segment |
| 10 | **Segment weight limits**: split heavyweight `agentAction` steps into their own segments (or per-step `bundle: false`); per-step timeout override. | Restores incremental feedback + isolates timeout blast radius for the SAFe mega-segment |
| 11 | **Parallel fan-out** for independent steps (frontend/backend/database agents) — needs a graph primitive for parallel branches with a join. | Up to ~3× on the coding phase of SAFe-style flows |
| 12 | **File-pass large data variables**: persist big values to a run-scoped file and inject a path + preview instead of the full JSON into every later prompt. | Stops re-billing large payloads on each segment |

---

## 5. Suggested implementation order

1. P0 items 3 + 5 (Tier-2 guard, failure surfacing) — smallest diffs, removes the
   pathological behavior outright.
2. P0 items 1 + 2 (engine-native question/systemAction) — deletes whole classes of
   LLM calls and makes loop caps deterministic.
3. P1 items 6 + 7 (MCP off by default, model tiering) — config-level, no architecture
   change.
4. P2 item 9 (session reuse) — the biggest single latency win; design the stream-json
   child-process protocol first.
5. P2 items 10–12 as follow-ups driven by the SAFe workflow's needs.

---

## 6. Appendix: how the numbers were gathered

- Traces: `.botcircuits/sessions/*-session.json`; per-event timestamps diffed by
  transition type (`action_before→action_after` = segment CLI call duration,
  `action_after→slot_resolve` = Tier-2 call duration).
- Token usage: `ActionUsage` blocks recorded on `action_after` events
  (`usage.run_usage.usage_from_stdout` parsing the claude-code JSON envelope).
- Loop diagnosis: `step_enter` counts per step id; `captured_slots` on every
  `action_after`; `requested`/`resolved` on every `slot_resolve` event.
