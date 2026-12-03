# TUI UX audit

Three sessions drove the real Rust TUI (`uv run atlas`, tmux, 140x45 with one
resize to 100x30, real OpenRouter key) through the tasks below. **Provenance:**
the `before/` captures (`flood-`, `burn-`, `ndvi-`) are live-model runs.
The per-fix `fix*-before.txt` / `fix*-after.txt` pairs compare two builds:
- Before: the pre-fix `atlas-tui` binary with origin/main Python.
- After: `tui/target/debug/atlas-tui` built after the last `tui/src` edit,
  with the Python of commit b82375c (all recaptured after it; the binary is newer than every `tui/src` file).
- Live-model runs (deepseek via OpenRouter): fixes 1, 2 and 5 (`bash sleep 180`,
  cancel with Esc, then Ctrl+R) and fix 4 (two parallel `get_satellite_data` calls).
- Real backend, no model call: fix 3 (`/artifacts` over a seeded workspace).
- The `~` shortening in `/artifacts` is not visible in any capture (the
  workspace is under /private/tmp); a unit test covers it.
- A cancelled `bash` returns a normal result (`Command cancelled`); the TUI now recognises it.
- Fixes 1, 2 and 5 are focused crops of one live session per side.
- `idle-ctrlr-after.txt` shows Ctrl+R on a fresh idle session (the "nothing to resume" notice).
Captures are in
`local/pr-evidence/tui-ux/before/` (gitignored; named `flood-NN`, `burn-NN`,
`ndvi-NN`, `.txt`). Frictions seen in more than one task are merged and ranked by
severity x frequency x user impact. Source pointers were checked against
`tui/src` at the time of writing.

## Per-task results

| Task | Completed | Notes |
|---|---|---|
| Sentinel-1 flood map (Valencia) | Yes, after 1 cancel and a prose "continue" | $0.014, ~32K tokens. Good overlay map and honest caveats. Cancel took ~50 s to take effect. |
| Sentinel-2 burn severity | Yes (HLS-S30 substituted, said so) | ~35 min, $0.226. Whole-file downloads (~3.2 GB), cancel left chips without sidecars, ~25 wasted tool calls. Approvals prompted despite documented default `allow`. |
| 12-month NDVI series | Yes (10 dates, said so), after 2 cancels | ~40 min, $0.089. Retry download ran past 10 min with no progress. Figure x-axis labels show only the year (geo render bug, not TUI). |

What worked: `/help`, Esc/Ctrl+O/Shift+Up expansion, `/copy` (clean markdown),
resize reflow, draft kept while the agent works, cost and tok/s in the footer.

## Ranked friction points

Severity: critical > high > medium > low. "Frequency" is how many of the three
tasks hit it.

### 1. Long tool calls give no progress, and cancel and timeouts take minutes (critical, 3/3) — DEFERRED (operator decision)

The most-hit friction of all three sessions. A `get_satellite_data` call ran for
1-10+ minutes with only a spinner and an elapsed timer: no bytes, files or scenes
done, so the user cannot tell a slow download from a hung one. Esc took 50-110 s
to take effect because the download loop does not poll the cancel scope, and one
retry ran past 10 minutes before the 600 s cap stopped it. Items 3, 6 and 11 are
the visible and agent-side parts of this one problem.
Captures: `flood-05-download`, `flood-10-esc-once`, `burn-07-fetching3`,
`ndvi-05-fetching-12s`, `ndvi-17-over-600s`.
Files: `tui/src/render/transcript.rs` and `tui/src/app.rs` (`ToolEntry`, the
running-row label), `tui/src/protocol.rs` (new event); Python
`src/atlas/agent/rpc.py`, `src/atlas/agent/tools/retrieve_data_tool.py`.
Fix: add an additive `tool_progress` event (call id, bytes done, files done/total)
emitted by the download loop, show it on the running row
(`Fetch ... 412 MB, 3/9 files, 1m06s`), and have the download loop poll
`RunScope.cancelled` between chunks so Esc is prompt.
**Deferred:** this needs a protocol and backend change, which this PR keeps out of
scope (TUI only plus one small list handler). Operator decision whether to take
it as the next PR; it should be first in line. The TUI half already shipped here
(labels distinguish parallel fetches, one cancel notice) is the groundwork.

### 2. Failed and cancelled tool rows look like successes (high, 3/3) — FIXED (fix 1)

**Status: fixed (top-5 fix 1).** Cancelled rows read `cancelled` with a yellow
`⊘` glyph (`ToolEntry::is_cancelled`, `render/transcript.rs`), failed rows show the
first error line, rows still running when a cancelled turn ends are marked
cancelled, and the stacked cancel notices collapse into one
(`App::drop_cancel_notices`). Test: `cancelled_and_failed_tool_rows_say_why_and_cancel_notices_collapse`.
Captures: `local/pr-evidence/tui-ux/fix1-before.txt`, `fix1-after.txt`.

`ToolEntry::collapsed_label` appends a bare " failed" with no cause, and a
user-cancelled tool is rendered as an ordinary finished row with a duration
(`Fetch satellite data (1m 53s)`). Tools that return a `Fix:` error but
`ok=true` render as normal rows. The reader must expand each row to learn why.
Captures: `flood-15-cancel-wait3`, `burn-13-esc1_after`, `burn-29-failed_expand`,
`ndvi-13-cancelled`, `ndvi-19-cancel2`.
Files: `tui/src/app.rs` (`ToolEntry::collapsed_label`), `tui/src/render/transcript.rs`.
Fix: show the first error line (clipped, red) after "failed"; mark a tool that
was running when the turn was cancelled as "cancelled" with a distinct glyph.
Python side (`src/atlas/agent/rpc.py` step payload) may also set `ok=false`
when the result carries a `Fix:` line.

### 3. Cancel feedback is slow, repeated and contradictory (high, 3/3) — FIXED (fix 1)

Esc during a download prints "cancel requested; the tool stops at its next
check", the spinner continues for 50-110 s, a second Esc adds "Still stopping",
then "Stopped at your request" and "turn cancelled; conversation kept" are
stacked, with the status already `ready`. The slowness is backend
(download loop does not poll the scope); the messaging is TUI.
Captures: `flood-10-esc-once`, `flood-13-esc-twice`, `burn-13-esc1_after`,
`ndvi-09-esc1`, `ndvi-18-double-esc`.
Files: `tui/src/app.rs` (`cancel_message`, `CANCEL_*` strings,
done handling), `tui/src/input.rs` (`cancel_stage`).
Fix: one notice that is replaced (not appended) when the turn ends; collapse
"Stopped" and "turn cancelled" into one line that says partial downloads are
kept. (Done: one notice, "Stopped at your request; conversation kept"; the
backend's duplicate response text is suppressed.) Backend (out of scope here): poll the cancel flag between download chunks.

### 4. Ctrl+R "resume" is a silent no-op after a user cancel (high, 3/3) — FIXED (fix 2)

**Status: fixed (top-5 fix 2), TUI and backend.** The backend now accepts
`resume` after a user cancel (`AgentSession._advance` sets `interrupted` from
`run.cancelled`; the cancelled history is pairing-valid). This is a small Python
backend change in `src/atlas/agent/session.py` that the operator can defer; the
flag is persisted in `state.json`/session meta (pinned in
`tests/test_rpc_cancel_resume.py`). A reloaded interrupted session opens in
`Status::Stopped`, so Ctrl+R works there too. If a resumed turn later errors,
the backend keeps `interrupted` true (the same as any mid-turn failure). Verified end to end
through the JSON-RPC server with a ScriptedModel in
`tests/test_rpc_cancel_resume.py`. fix2 captures are live-model; the JSON-RPC path
is additionally pinned by tests/test_rpc_cancel_resume.py.
`App::resumable` is set when a turn ends
cancelled and cleared by the next done, error or new conversation;
`App::can_resume` (limit stop or cancel) gates Ctrl+R in `input.rs` and the
`Ctrl+R resume` footer hint in `render/status.rs`. Ctrl+R with nothing to resume
shows a transient "nothing to resume after a cancel or limit stop" footer hint (cleared on the next key). Test:
`ctrl_r_resumes_after_cancel_and_explains_when_idle`. Captures:
`local/pr-evidence/tui-ux/fix2-before.txt`, `fix2-after.txt`.

**Original problem and fix plan.** The help overlay advertises Ctrl+R for an interrupted turn, but
`tui/src/input.rs`  only fires when `status == Status::Stopped`, and a
user cancel ends in `Status::Ready`. No message, no hint in the footer.
Captures: `flood-16-ctrl-r`, `burn-14-ctrl_r`, `ndvi-14-ctrl-r`.
Files: `tui/src/input.rs`, `tui/src/app.rs` (done handling),
`tui/src/render/status.rs` / `tui/src/render/overlays.rs` (hint).
Fix: record "last turn was cancelled" and let Ctrl+R resume in that state; show
"Ctrl+R resume" in the footer after a cancel; print "nothing to resume" when
the key is not applicable.

### 5. Figures and tables cannot be found or opened (high, 3/3) — FIXED (fix 3)

The deliverable is a workspace-relative path in prose. `/artifacts` prints only
the session id (`artifacts: 232b023937af`) because analysis products live in
`<workspace>/.atlas/analysis`, not the per-session dir. No open or copy-path
action exists.
Captures: `flood-24-artifacts`, `burn-40-artifacts2`, `ndvi-27-artifacts`.
Files: `tui/src/commands.rs` (`/artifacts`), `tui/src/app.rs` (list
rendering), Python `src/atlas/agent/layout.py` (`list_entries`) and
`src/atlas/agent/rpc.py` (list handler).
Fix: `/artifacts` lists files under `.atlas/analysis/{figures,tables,exports}`
with absolute path, size and mtime (newest first); optionally `/open N`.
Status: fixed. The list payload gains an optional `files` array (additive;
`items` unchanged) from `layout.list_analysis_files`; the TUI renders size, age
and the absolute path (`~` for the home directory). No `/open`. Captures: `fix3-before.txt`, `fix3-after.txt`.

### 6. Running tool rows carry no arguments; parallel rows are indistinguishable (high, 3/3; critical for ndvi) — FIXED (fix 4)

Two parallel `Fetch satellite data… 1m06s` rows are identical. The summary
shown is whatever Python sends in `tool_start`; for satellite tools it is empty,
so source, dates and ids are invisible until expansion. No progress either
(bytes, files); that needs a backend event.
Captures: `flood-05-download`, `burn-07-fetching3`, `ndvi-05-fetching-12s`,
`ndvi-17-over-600s`.
Files: `tui/src/app.rs` (`ToolEntry::collapsed_label`, `clean_tool_summary`),
`tui/src/render/transcript.rs`; Python `tool_summary` in
`src/atlas/agent/runtime.py` for satellite tools.
Fix (TUI-only part): when the summary is empty, derive a short one from
`arguments` (source, date range, stack id, scene tail). Real progress events
are a larger protocol change (see Deferred).

Fixed: `tool_summary` now gives `get_satellite_data` a source, date range and
location summary, and `ToolEntry::collapsed_label` falls back to an argument
summary when the summary is empty. Progress events remain deferred.

Side note from the fix 4 capture: a failed fetch shows a stray `- (arguments):` header in
its error row (validation error wording); not addressed here.

### 7. Stale tok/s and unlabelled footer numbers (medium, 3/3) — PARTLY FIXED (fix 5)

Fixed: stale tok/s and spend (now labelled "spent $"). Deferred: the
context-meter denominator (fixed 1M constant, so the bar stays near empty).

`StreamThroughput::displayed` (`tui/src/app.rs`) falls back to the last
rate when not streaming, so `300 tok/s` sits in the footer for minutes during
a tool wait or when idle. Spend (`$0.014`) was unlabelled; the context meter
denominator is the fixed 1M compaction constant so the bar stays near empty.
Captures: `flood-15-cancel-wait3`, `burn-05-fetching`, `ndvi-05-fetching-12s`.
Files: `tui/src/render/status.rs` , `tui/src/app.rs`.
Fix: show tok/s only while a stream is live, otherwise dimmed with a "last"
prefix or hidden; label spend.

### 8. Approval prompts: cryptic, sometimes false, repeated per tool (medium, 2/3)

`overwrite=true` dialogs say "replaces existing output" even for new ids and
hide the arguments; `a` (session) covers one tool only; no bell on wait.
Captures: `burn-22-approval2`, `ndvi-20-approval`, `ndvi-22-repeated-approval`.
Files: `tui/src/approval.rs`, `tui/src/render/overlays.rs`; Python approval
payload. Note the session default differs from the documented `allow`
(`.atlas/agent.toml` absent -> `ask` observed): clarify docs or default.
Fix: show the tool arguments in the dialog, say 'replaces existing output' only
when the id exists, let `a` cover a tool family, ring the bell on wait. Deferred.

### 9. Scroll/follow state and off-screen notices (medium, 2/3)

After expanding a thought, follow is lost and only a faint "new output (End)"
hint remains; `/copy` and `/artifacts` confirmations land off-screen when
scrolled up. Files: `tui/src/app.rs` (`push_notice`, scroll),
`tui/src/render/transcript.rs`, `tui/src/render/status.rs`.
Captures: `burn-30-not_following`, `burn-39-copy`.
Severity: medium. Fix: keep follow on when an expand toggles, and show notices pinned in the footer when scrolled up. Deferred.

### 10. Blank-row spacing and top-anchored transcript (medium, 2/3)

Each tool/thought row is followed by a blank line; short transcripts anchor to
the top with a large void above the composer. At 100x30 only ~8 tool rows fit.
Files: `tui/src/render/transcript.rs`, `tui/src/render/mod.rs`.
Captures: `flood-03-first-progress`, `ndvi-16-resize-100x30`.
Severity: medium. Fix: drop the blank row between collapsed tool rows and bottom-anchor short transcripts. Deferred.

### 11. Agent-side issues (not TUI, flagged for the PR text) (medium, 3/3) — DEFERRED (backend)

Whole-file downloads for small windows (~1-3 GB), 600 s cap not firing on one
retry, chips left without sidecars after a cancel, `prepare_stack` scene-id
mismatch, 429s without visible retry, NDVI figure x-axis shows only the year,
`matplotlib` missing so the agent hand-drew a chart. Files:
`src/atlas/agent/tools/retrieve_data_tool.py`, `src/atlas/geo`. Out of scope
for this PR (no backend changes).
Fix: stream-window downloads, honour the 600 s cap on retries, write sidecars before the chip. Deferred (backend).

### 12. Thought blocks: uncapped expansion, selection lands on thoughts (low, 3/3)

Expanded thoughts dump up to 178 lines; Shift+Up selects thoughts before tools.
Files: `tui/src/app.rs` (`select_expandable`, `toggle_selected`),
`tui/src/render/transcript.rs`. Captures: `flood-06-expand-running`,
`burn-26-expand_tool`, `ndvi-07-expand-running`.
Severity: low. Fix: cap expanded thoughts at ~30 lines with a 'more' marker; skip thoughts in Shift+Up. Deferred.

### 13. Right-edge text/scrollbar collision and resize artifacts (low, 3/3)

Long paths touch the scrollbar column; after a resize stray border glyphs
remain. Files: `tui/src/markdown.rs`, `tui/src/render/transcript.rs` (Scrollbar
~L123), `tui/src/main.rs` (resize event). Captures: `flood-22-final`,
`burn-11-resize100x30`.
Severity: low. Fix: wrap markdown at width minus the scrollbar column; clear the terminal on resize. Deferred.

### 14. Help overlay: tools as labels only, clipped, "Ctrl+" typo (low, 3/3)

Files: `tui/src/render/overlays.rs`, `tui/src/commands.rs`.
Captures: `flood-02-help`, `ndvi-02-help`, `ndvi-03-help-scroll`.
Severity: low. Fix: show one-line tool descriptions, scroll the overlay, fix the 'Ctrl+' typo. Deferred.

### 15. Startup shows a blank screen for several seconds; long workspace path in banner (low, 2/3)

Files: `tui/src/render/mod.rs`, `tui/src/process.rs`. Capture: `flood-01-startup`.
Severity: low. Fix: draw the banner before the backend is ready with a 'starting' status; elide the middle of long paths. Deferred.

### 16. Composer: Esc cancels the turn instead of clearing a draft; Ctrl+U unbound (low, 1/3)

Files: `tui/src/input.rs`, `tui/src/render/composer.rs`. Capture: `burn-12-esc1`.
Severity: low. Fix: Esc clears a non-empty draft first, cancels only on an empty one; bind Ctrl+U. Deferred.

### 17. Alt-screen only, no scrollback after quit (low, 1/3)

Files: `tui/src/main.rs` (alternate screen). Capture: `ndvi-23-final-scrollback`.
Severity: low. Fix: print a transcript summary to the main screen on quit. Deferred.

## Top 5 to fix in this PR

Chosen for impact and for being contained in `tui/src` (plus one small Python
list-handler change).

1. **(done) Failed and cancelled rows state what happened** (items 2 and 3). Files:
   `tui/src/app.rs`, `tui/src/render/transcript.rs`, `tui/src/tests.rs`.
   Includes collapsing the stacked cancel notices into one.
2. **(done) Ctrl+R works after a user cancel, with a footer hint and a "nothing to
   resume" notice** (item 4). Files: `tui/src/input.rs`, `tui/src/app.rs`,
   `tui/src/render/status.rs`, `src/atlas/agent/session.py` (backend; operator
   may defer), `tests/test_rpc_cancel_resume.py`.
3. **(done) `/artifacts` lists real analysis files** with absolute paths (item 5).
   Files: `src/atlas/agent/rpc.py`, `src/atlas/agent/layout.py`,
   `tui/src/app.rs`. *Operator may defer:* touches the Python side of the
   protocol and the list payload shape; no `/open` action in this PR.
4. **(done) Running rows show an arguments summary** so parallel fetches are
   distinguishable (item 6). Files: `tui/src/app.rs`,
   `tui/src/render/transcript.rs`. *Operator may defer the Python-side summary
   for satellite tools; the TUI fallback from `arguments` is the minimum.*
5. **(partly done) tok/s only while streaming; spend labelled** (item 7; the context-meter denominator is deferred). Files:
   `tui/src/app.rs` (`StreamThroughput::displayed`), `tui/src/render/status.rs`.

### After-capture reproduction

Use `cd tui && cargo build`, then in tmux (`tmux new -d -s a -x 140 -y 45`,
launch `uv run atlas` from a scratch workspace with a real key):

1. Send "Fetch Sentinel-2 L2A for a 5 km box near Valencia, 2024-10, then stop",
   press Esc during `Fetch satellite data`. Capture before and after: the row
   must read "cancelled", one notice only, no stale tok/s.
2. After the cancel settles, press Ctrl+R: the turn must resume (before: no-op).
   Press Ctrl+R on a fresh idle session: "nothing to resume" notice.
3. Run any satellite task that writes a figure, then `/artifacts`: lists
   figure/table paths with sizes (before: only the session id).
4. Ask for two parallel `get_satellite_data` calls: rows show source and dates
   (before: identical rows).
5. Wait with a tool running and idle after a turn: footer has no stale tok/s.

## Deferred (not in top 5)

Item 1: tool progress events (bytes/files) and backend cancel polling need a protocol and backend change; approval-dialog rewrite; scrollback/alt-screen; thought caps;
help overlay layout; blank-row spacing (cheap but visually invasive, bundle
later).
