//! Core TUI state, live streaming transcript, and v2 server message reducer.

use serde_json::Value;
use std::path::PathBuf;
use std::time::Instant;

use ratatui::layout::Rect;
use ratatui::text::Line;
use tui_textarea::{CursorMove, TextArea};

use crate::approval::PermissionPrompt;
use crate::commands::{completions_for, fuzzy_filter, CompletionList};
use crate::history::PromptHistory;
use crate::markdown::render_markdown;
use crate::protocol::{
    clip_chars, format_duration, format_elapsed, ArtifactFile, CatalogEntry, DonePayload,
    ErrorPayload, ReplayMessage, ServerMessage, SessionInfo, StatusSnapshot, StepPayload,
};
use crate::selection::TextSelection;
use crate::theme::Theme;

pub const STILL_STOPPING: &str =
    "Still stopping. Ctrl+C quits; the conversation is saved up to the last finished step.";

/// Cooperative tools poll the cancel flag between steps of their own work.
const COOPERATIVE_TOOLS: [&str; 10] = [
    "get_satellite_data",
    "prepare_stack",
    "time_series",
    "composite",
    "band_math",
    "classify",
    "change_detect",
    "area_table",
    "render_map",
    "export_geotiff",
];

/// Human-readable label for a registered tool name (never exposes raw `snake_case`).
pub fn tool_display_name(raw: &str) -> String {
    match raw {
        "bash" | "bash_tool" => return "Run command".into(),
        "read_file" | "read_files" => return "Read".into(),
        "write_file" => return "Write".into(),
        "edit_file" | "patch_file" => return "Edit".into(),
        "apply_patch" => return "Apply patch".into(),
        "ls" => return "List files".into(),
        "glob" => return "Find files".into(),
        "grep" => return "Search".into(),
        "outline" => return "Outline".into(),
        "find_references" => return "Find references".into(),
        "run_tests" => return "Run tests".into(),
        "diagnostics" => return "Diagnostics".into(),
        "git_status" => return "Git status".into(),
        "git_diff" => return "Git diff".into(),
        "git_commit" => return "Git commit".into(),
        "web_fetch" => return "Fetch web page".into(),
        "update_plan" => return "Update plan".into(),
        "read_plan" => return "Read plan".into(),
        "jobs" => return "Background jobs".into(),
        "list_tools" => return "List tools".into(),
        "spawn_agent" => return "Subagent".into(),
        "use_skill" => return "Use skill".into(),
        "author_skill" => return "Draft skill".into(),
        "satellite_guide" => return "Satellite guide".into(),
        "get_satellite_data" => return "Fetch satellite data".into(),
        "prepare_stack" => return "Prepare stack".into(),
        "inspect_stack" => return "Inspect stack".into(),
        "band_math" => return "Band math".into(),
        "classify" => return "Classify".into(),
        "change_detect" => return "Detect change".into(),
        "area_table" => return "Area table".into(),
        "composite" => return "Composite".into(),
        "time_series" => return "Time series".into(),
        "render_map" => return "Render map".into(),
        "export_geotiff" => return "Export GeoTIFF".into(),
        "spectral_indices" => return "Spectral indices".into(),
        "rsicc_tool" => return "Compare imagery".into(),
        "cloud_mask" | "mask_clouds" => return "Cloud mask".into(),
        "burn_severity" => return "Burn severity".into(),
        "water_extent" => return "Water extent".into(),
        "sar_flood" => return "SAR flood".into(),
        "rgb_change" => return "RGB change".into(),
        "segment_landcover" => return "Land cover".into(),
        "burn_scar" => return "Burn scar".into(),
        "flood_mask" => return "Flood mask".into(),
        "" | "tool" => return "Tool".into(),
        _ => {}
    }
    let words = raw.trim().replace('_', " ");
    let mut chars = words.chars();
    match chars.next() {
        Some(first) => first.to_uppercase().collect::<String>() + chars.as_str(),
        None => "Tool".into(),
    }
}

/// Strips leading raw tool-name and redundant verb prefixes from a tool summary.
pub fn clean_tool_summary<'a>(tool: &str, raw_summary: &'a str) -> (&'a str, bool) {
    let raw = raw_summary.trim();
    let stripped = raw
        .strip_prefix(&format!("{tool}:"))
        .or_else(|| raw.strip_prefix(&format!("{tool} ")))
        .map(str::trim)
        .unwrap_or_else(|| if raw == tool { "" } else { raw });
    if matches!(tool, "bash" | "bash_tool") {
        if let Some(rest) = stripped.strip_prefix("run in background:") {
            return (rest.trim(), true);
        }
        if let Some(rest) = stripped.strip_prefix("run:") {
            return (rest.trim(), false);
        }
    } else if tool == "run_tests" {
        if let Some(rest) = stripped.strip_prefix("run:") {
            return (rest.trim(), false);
        }
    } else if tool == "git_commit" {
        if let Some(rest) = stripped.strip_prefix("git commit:") {
            return (rest.trim(), false);
        }
    } else if tool == "spawn_agent" {
        if let Some(rest) = stripped.strip_prefix("spawn writing subagent:") {
            return (rest.trim(), false);
        }
    }
    (stripped, false)
}

/// `lat,lon` or `west,south,east,north` (2 dp) from fetch arguments, when present.
fn location_text(map: &serde_json::Map<String, Value>) -> Option<String> {
    if let (Some(lat), Some(lon)) = (
        map.get("latitude").and_then(Value::as_f64),
        map.get("longitude").and_then(Value::as_f64),
    ) {
        return Some(format!("{lat:.2},{lon:.2}"));
    }
    let from_bbox = map.get("bbox").and_then(|b| {
        let nums: Vec<f64> = if let Some(o) = b.as_object() {
            ["west", "south", "east", "north"]
                .iter()
                .filter_map(|k| o.get(*k).and_then(Value::as_f64))
                .collect()
        } else {
            b.as_array()?.iter().filter_map(Value::as_f64).collect()
        };
        (nums.len() == 4).then(|| {
            nums.iter()
                .map(|v| format!("{v:.2}"))
                .collect::<Vec<_>>()
                .join(",")
        })
    });
    from_bbox.or_else(|| polygon_envelope(map.get("polygon")?))
}

/// Envelope (`west,south,east,north`) of a `[[lon, lat], ...]` ring.
fn polygon_envelope(poly: &Value) -> Option<String> {
    let mut e = [f64::MAX, f64::MAX, f64::MIN, f64::MIN];
    let ring = poly.as_array().filter(|r| !r.is_empty())?;
    for v in ring {
        let p = v.as_array()?;
        let (x, y) = (p.first()?.as_f64()?, p.get(1)?.as_f64()?);
        e = [e[0].min(x), e[1].min(y), e[2].max(x), e[3].max(y)];
    }
    Some(e.map(|v| format!("{v:.2}")).join(","))
}

/// Derives a short "source dates" label from tool arguments when the backend sent no summary.
pub fn argument_summary(args: Option<&Value>) -> String {
    let Some(map) = args.and_then(Value::as_object) else {
        return String::new();
    };
    let text = |k: &str| map.get(k).and_then(Value::as_str).filter(|s| !s.is_empty());
    let source = map
        .get("sources")
        .and_then(Value::as_array)
        .map(|a| {
            a.iter()
                .filter_map(Value::as_str)
                .take(2)
                .collect::<Vec<_>>()
                .join(",")
        })
        .filter(|s| !s.is_empty())
        .or_else(|| text("data_type").map(str::to_string));
    let mut parts: Vec<String> = source.into_iter().collect();
    if let (Some(a), Some(b)) = (text("start_date"), text("end_date")) {
        parts.push(format!("{a}..{b}"));
    }
    if let Some(place) = location_text(map) {
        parts.push(place);
    }
    if parts.is_empty() {
        if let Some(v) = text("id")
            .or_else(|| text("stack"))
            .or_else(|| text("path"))
        {
            parts.push(v.to_string());
        }
    }
    parts.join(" ")
}

/// The single end-of-turn notice after a user cancel (replaces the response text).
const CANCEL_DONE: &str = "Stopped at your request; conversation kept";

/// True for the transient notices the Esc cancel flow pushes.
pub fn is_cancel_notice(text: &str) -> bool {
    text == STILL_STOPPING
        || text.starts_with("cancelling")
        || text.starts_with("cancel requested")
        || text.starts_with(CANCEL_DONE)
}

/// Backend wording the cancel flow keys on. Keep in step with `src/atlas/agent/runtime.py`
/// (`error="cancelled by the user"`) and `tools/BashTool.py` (`Command cancelled`); the Python
/// test `test_cancel_wordings_are_pinned` fails if either changes.
/// `_STOPPED_CANCELLED` in runtime.py, the response text the TUI replaces with one notice.
const STOPPED_ECHO: &str = "Stopped at your request.";
const CANCEL_ERROR: &str = "cancelled by the user";
const CANCEL_RESULT_BASH: &str = "Command cancelled";
const CANCEL_RESULT_PLAIN: &str = "cancelled";

/// True when the backend says the user cancelled the call, in its error or, for tools that
/// return a normal result after a kill (`bash`, geo tools), in the result's first line.
fn mentions_cancel(d: &StepPayload) -> bool {
    let first = d.text.lines().next().unwrap_or("").trim();
    d.error
        .as_deref()
        .is_some_and(|e| e.to_lowercase().contains(CANCEL_ERROR))
        || first == CANCEL_RESULT_PLAIN
        || first.starts_with(CANCEL_RESULT_BASH)
}

/// Words the first Esc by what is running; never promises more than the tool class delivers.
pub fn cancel_message(activity: &Option<Activity>) -> String {
    match activity {
        Some(
            Activity::Thinking
            | Activity::Responding
            | Activity::Working
            | Activity::ToolCalling(_),
        ) => "cancelling...".into(),
        Some(Activity::ToolExecuting(name)) => match name.as_str() {
            "bash" | "bash_tool" | "run_tests" => "cancelling the running command...".into(),
            tool if COOPERATIVE_TOOLS.contains(&tool) => {
                "cancel requested; the tool stops at its next check".into()
            }
            other => format!(
                "cancel requested; {} is still running and the turn stops right after it returns",
                tool_display_name(other)
            ),
        },
        None => "cancel requested; the turn stops at the next step".into(),
    }
}

pub fn session_row(info: &SessionInfo) -> String {
    let prompt = clip_chars(&info.prompt, 60);
    let mut row = format!(
        "{}  {}  {}  {} msgs  {}",
        info.id, info.saved, info.model, info.messages, prompt
    );
    if info.interrupted {
        row.push_str(" [interrupted]");
    }
    if info.stopped_for_limit {
        row.push_str(" [limit]");
    }
    row
}

pub fn human_size(bytes: u64) -> String {
    match bytes {
        b if b as f64 >= 1023.5 * 1024.0 => format!("{:.1} MB", b as f64 / (1u64 << 20) as f64),
        b if b >= 1 << 10 => format!("{:.0} KB", b as f64 / 1024.0),
        b => format!("{b} B"),
    }
}

fn human_age(mtime: f64, now: f64) -> String {
    let secs = (now - mtime).max(0.0) as u64;
    match secs {
        s if s < 60 => format!("{s}s ago"),
        s if s < 3600 => format!("{}m ago", s / 60),
        s if s < 86_400 => format!("{}h ago", s / 3600),
        s => format!("{}d ago", s / 86_400),
    }
}

/// Replaces a leading `home` directory with `~` so long absolute paths stay readable.
pub fn tilde_path(path: &str, home: Option<&str>) -> String {
    match home.filter(|h| !h.is_empty() && *h != "/") {
        Some(h) => match path.strip_prefix(h) {
            Some(rest) if rest.starts_with('/') => format!("~{rest}"),
            _ => path.to_string(),
        },
        None => path.to_string(),
    }
}

/// One `/artifacts` row: size and age first, then the absolute path (`~` for home).
pub fn artifact_row(file: &ArtifactFile, now: f64) -> String {
    let home = std::env::var("HOME").ok();
    format!(
        "{:>9}  {:>7}  {}",
        human_size(file.size),
        human_age(file.mtime, now),
        tilde_path(&file.path, home.as_deref())
    )
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum Status {
    #[default]
    Ready,
    Waiting,
    Stopped,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Activity {
    Thinking,
    Responding,
    Working,
    ToolCalling(String),
    ToolExecuting(String),
}

pub struct ModelPickerState {
    pub loading: bool,
    pub filter: TextArea<'static>,
    pub index: usize,
}

pub struct KeyInputState {
    pub provider: String,
    pub scope: String,
    pub editor: TextArea<'static>,
}

#[derive(Default)]
pub enum Mode {
    #[default]
    Compose,
    ModelPicker(ModelPickerState),
    Help(usize),
    KeyInput(KeyInputState),
}

pub struct ToolHit {
    pub y: u16,
    pub height: u16,
    pub index: usize,
}

#[derive(Debug, Clone, Default)]
pub struct ToolEntry {
    pub data: StepPayload,
    pub running: bool,
    pub live_output: String,
    pub expanded: bool,
}

impl ToolEntry {
    /// True when the backend reported the call as cancelled by the user.
    pub fn is_cancelled(&self) -> bool {
        self.data.error_kind.as_deref() == Some("cancelled")
    }

    pub fn collapsed_label(&self) -> String {
        let d = &self.data;
        let (cleaned, in_background) = clean_tool_summary(&d.name, &d.summary);
        let mut s = if in_background {
            "Run in background".into()
        } else {
            tool_display_name(&d.name)
        };
        let fallback;
        let cleaned = if cleaned.is_empty() {
            fallback = argument_summary(d.arguments.as_ref());
            fallback.as_str()
        } else {
            cleaned
        };
        let summary = clip_chars(cleaned, 84);
        if !summary.is_empty() {
            s.push(' ');
            s.push_str(&summary);
        }
        if self.running {
            s.push('…');
        } else {
            if self.is_cancelled() {
                s.push_str(" cancelled");
            } else if !d.ok {
                s.push_str(" failed");
                let first = d.error.as_deref().and_then(|e| {
                    let mut lines = e.lines().map(str::trim).filter(|l| !l.is_empty());
                    let head = lines.next()?;
                    // A header such as "Invalid arguments for x:" says nothing; use the detail.
                    if head.ends_with(':') {
                        lines.next().or(Some(head))
                    } else {
                        Some(head)
                    }
                });
                if let Some(line) = first {
                    s.push_str(": ");
                    s.push_str(&clip_chars(line, 80));
                }
            }
            if d.duration_ms > 0 {
                s.push_str(&format!(" ({})", format_duration(d.duration_ms)));
            }
        }
        s
    }

    pub fn has_details(&self) -> bool {
        let d = &self.data;
        let ne = |o: &Option<String>| o.as_deref().is_some_and(|s| !s.is_empty());
        !d.text.is_empty()
            || !self.live_output.is_empty()
            || ne(&d.error)
            || ne(&d.diff)
            || ne(&d.omitted)
            || !d.artifacts.is_empty()
            || d.notes.iter().any(|n| !n.trim().is_empty())
            || d.arguments
                .as_ref()
                .is_some_and(|v| !v.is_null() && v.as_object().is_none_or(|m| !m.is_empty()))
    }
}

pub enum TranscriptEntry {
    User(String),
    Thought {
        text: String,
        expanded: bool,
        streaming: bool,
    },
    Assistant {
        text: String,
        streaming: bool,
        cached_width: usize,
        cached_lines: Vec<Line<'static>>,
    },
    Tool(Box<ToolEntry>),
    Notice {
        text: String,
        is_error: bool,
    },
}

impl TranscriptEntry {
    pub fn assistant(text: String, streaming: bool) -> Self {
        Self::Assistant {
            text,
            streaming,
            cached_width: 0,
            cached_lines: Vec::new(),
        }
    }

    pub fn assistant_lines(&mut self, width: usize, theme: &Theme) -> &[Line<'static>] {
        let Self::Assistant {
            text,
            cached_width: cw,
            cached_lines: cl,
            ..
        } = self
        else {
            return &[];
        };
        if *cw != width || cl.is_empty() {
            (*cl, *cw) = (render_markdown(text, width, theme), width);
        }
        cl
    }
}

#[derive(Debug, Default)]
pub struct StreamThroughput {
    pub started: Option<Instant>,
    pub chars: usize,
    pub live_tps: Option<f64>,
    pub last_tps: Option<f64>,
}

impl StreamThroughput {
    pub fn note_delta(&mut self, text: &str, now: Instant) {
        let count = text.chars().count();
        if count == 0 {
            return;
        }
        let started = *self.started.get_or_insert(now);
        self.chars = self.chars.saturating_add(count);
        self.refresh(started, now);
    }

    pub fn tick(&mut self, now: Instant) {
        if let Some(started) = self.started {
            self.refresh(started, now);
        }
    }

    fn refresh(&mut self, started: Instant, now: Instant) {
        let elapsed = now.saturating_duration_since(started).as_secs_f64();
        if elapsed >= 0.15 && self.chars >= 4 {
            let tps = (self.chars as f64 / 4.0) / elapsed;
            if tps.is_finite() && tps > 0.0 {
                self.live_tps = Some(tps);
                self.last_tps = Some(tps);
            }
        }
    }

    pub fn end_stream(&mut self) {
        self.started = None;
        self.chars = 0;
        self.live_tps = None;
    }

    pub fn record_status(&mut self, tps: Option<f64>, streaming_model: bool) {
        if let Some(v) = tps.filter(|t| t.is_finite() && *t > 0.0) {
            self.last_tps = Some(v);
            if streaming_model && self.started.is_none() {
                self.live_tps = Some(v);
            }
        }
    }

    pub fn reset(&mut self) {
        *self = Self::default();
    }

    /// Rate to show in the footer: only while a stream is live. A held rate
    /// from an earlier stream is stale during tool waits and idle, so hide it.
    pub fn displayed(&self) -> (Option<f64>, bool) {
        match self.live_tps.filter(|t| t.is_finite() && *t > 0.0) {
            Some(live) => (Some(live), true),
            None => (None, false),
        }
    }
}

#[derive(Default)]
pub struct App {
    pub workspace: PathBuf,
    pub session_id: String,
    pub tools: Vec<String>,
    pub key_set: bool,
    pub status_snapshot: StatusSnapshot,
    pub throughput: StreamThroughput,
    pub transcript: Vec<TranscriptEntry>,
    pub composer: TextArea<'static>,
    pub prompt_history: PromptHistory,
    pub mode: Mode,
    pub status: Status,
    pub waiting_from_stopped: bool,
    /// True after a user cancel: the conversation is intact and Ctrl+R continues it.
    pub resumable: bool,
    pub session_open: bool,
    pub last_stderr: Option<String>,
    pub activity: Option<Activity>,
    pub activity_since: Option<Instant>,
    pub cancel_stage: u8,
    pub pending_permission: Option<PermissionPrompt>,
    pub cached_models: Vec<CatalogEntry>,
    pub known_skills: Vec<String>,
    pub session_names: Vec<String>,
    pub preview_sha: Option<(String, String)>,
    pub menu_dismissed: bool,
    pub menu_index: usize,
    pub menu_interacted: bool,
    pub scroll: usize,
    pub scroll_max: usize,
    pub viewport_height: usize,
    pub follow: bool,
    pub unseen_output: bool,
    pub selected: Option<usize>,
    pub reveal_selected: bool,
    pub tool_hits: Vec<ToolHit>,
    pub screen_area: Rect,
    pub text_selection: Option<TextSelection>,
    pub copy_selection: bool,
    pub status_notice: Option<String>,
    pub ticks: u32,
    pub dirty: bool,
    pub lookup_context: bool,
    pub compacting: bool,
}

impl App {
    pub fn new(workspace: PathBuf, prompt_history: PromptHistory) -> Self {
        let mut composer = TextArea::default();
        composer.set_tab_length(2);
        Self {
            workspace,
            key_set: true,
            composer,
            prompt_history,
            session_open: true,
            viewport_height: 20,
            follow: true,
            dirty: true,
            ..Default::default()
        }
    }

    pub fn in_flight(&self) -> bool {
        matches!(self.status, Status::Waiting)
    }

    /// True when the bottom activity bar should render (suppressed if the live
    /// transcript already shows an active thinking or running-tool spinner).
    pub fn show_activity_bar(&self) -> bool {
        if !self.in_flight() {
            return false;
        }
        let streaming_thought = self.transcript.iter().any(|e| {
            matches!(
                e,
                TranscriptEntry::Thought {
                    streaming: true,
                    ..
                }
            )
        });
        if streaming_thought
            && matches!(
                self.activity,
                None | Some(Activity::Thinking | Activity::Working)
            )
        {
            return false;
        }
        let running_tool = self
            .transcript
            .iter()
            .any(|e| matches!(e, TranscriptEntry::Tool(t) if t.running));
        if running_tool && matches!(self.activity, Some(Activity::ToolExecuting(_))) {
            return false;
        }
        true
    }

    pub fn elapsed_suffix(&self) -> Option<String> {
        self.activity_since
            .map(|since| since.elapsed().as_secs())
            .filter(|&secs| secs >= 5)
            .map(format_elapsed)
    }

    /// Sets the activity; the elapsed clock restarts only when it changes.
    pub fn set_activity(&mut self, next: Option<Activity>) {
        if next != self.activity {
            self.activity_since = next.as_ref().map(|_| Instant::now());
        }
        self.activity = next;
    }

    pub fn composer_text(&self) -> String {
        self.composer.lines().join("\n")
    }

    pub fn set_composer_text(&mut self, text: &str) {
        self.composer = TextArea::default();
        self.composer.set_tab_length(2);
        if !text.is_empty() {
            self.composer.insert_str(text);
        }
        (self.menu_index, self.menu_interacted, self.dirty) = (0, false, true);
    }

    pub fn clear_composer(&mut self) {
        self.set_composer_text("");
        self.menu_dismissed = false;
    }

    pub fn set_composer_cursor_byte(&mut self, byte_offset: usize) {
        let text = self.composer_text();
        let pre = &text[..byte_offset.min(text.len())];
        let row = pre.bytes().filter(|&b| b == b'\n').count();
        let col = pre[pre.rfind('\n').map_or(0, |i| i + 1)..].chars().count();
        self.composer
            .move_cursor(CursorMove::Jump(row as u16, col as u16));
    }

    pub fn active_completions(&self) -> Option<CompletionList> {
        if !matches!(self.mode, Mode::Compose)
            || self.menu_dismissed
            || self.pending_permission.is_some()
        {
            return None;
        }
        let (row, col) = self.composer.cursor();
        let lines = self.composer.lines();
        let prev: usize = lines.iter().take(row).map(|l| l.len() + 1).sum();
        let cur: usize = lines
            .get(row)
            .map_or(0, |l| l.chars().take(col).map(char::len_utf8).sum());
        completions_for(
            &self.composer_text(),
            prev + cur,
            &self.workspace,
            &self.known_skills,
            &self.session_names,
        )
    }

    pub fn filtered_models(&self, query: &str) -> Vec<&CatalogEntry> {
        fuzzy_filter(&self.cached_models, query, |m| m.id.as_str())
    }

    pub fn push_notice(&mut self, text: impl Into<String>, is_error: bool) {
        self.transcript.push(TranscriptEntry::Notice {
            text: text.into(),
            is_error,
        });
        self.unseen_output |= !self.follow;
        self.dirty = true;
    }

    /// Removes "cancelling..." style notices after the last user message, wherever they sit,
    /// so one final notice replaces the stack even if a late tool row landed after them.
    pub fn drop_cancel_notices(&mut self) {
        let start = self
            .transcript
            .iter()
            .rposition(|e| matches!(e, TranscriptEntry::User(_)))
            .map_or(0, |i| i + 1);
        let mut idx = 0;
        self.transcript.retain(|e| {
            let keep = idx < start
                || !matches!(e, TranscriptEntry::Notice { text, .. } if is_cancel_notice(text));
            idx += 1;
            keep
        });
    }

    fn note_or(&mut self, note: Option<String>, fallback: String, is_error: bool) {
        self.push_notice(note.filter(|s| !s.is_empty()).unwrap_or(fallback), is_error);
    }

    fn opt_note(&mut self, note: Option<String>) {
        if let Some(n) = note.filter(|s| !s.is_empty()) {
            self.push_notice(n, false);
        }
    }

    pub fn last_reply(&self) -> Option<&str> {
        self.transcript.iter().rev().find_map(|e| match e {
            TranscriptEntry::Assistant { text, .. } if !text.is_empty() => Some(text.as_str()),
            _ => None,
        })
    }

    pub fn expandable_indices(&self) -> Vec<usize> {
        self.transcript
            .iter()
            .enumerate()
            .filter_map(|(i, e)| match e {
                TranscriptEntry::Tool(t) if t.has_details() => Some(i),
                TranscriptEntry::Thought { text, .. } if !text.is_empty() => Some(i),
                _ => None,
            })
            .collect()
    }

    pub fn set_expanded(&mut self, index: usize, open: Option<bool>) {
        let slot = match self.transcript.get_mut(index) {
            Some(TranscriptEntry::Tool(t)) if t.has_details() => &mut t.expanded,
            Some(TranscriptEntry::Thought { expanded, text, .. }) if !text.is_empty() => expanded,
            _ => return,
        };
        let target = open.unwrap_or(!*slot);
        if *slot != target {
            *slot = target;
            (self.selected, self.reveal_selected, self.dirty) = (Some(index), true, true);
        }
    }

    pub fn toggle_selected(&mut self, open: Option<bool>) {
        if let Some(i) = self.selected {
            self.set_expanded(i, open);
        }
    }

    pub fn select_expandable(&mut self, delta: isize) {
        let items = self.expandable_indices();
        if items.is_empty() {
            return;
        }
        let pos = self
            .selected
            .and_then(|c| items.iter().position(|&i| i == c));
        let next = match pos {
            Some(p) if delta < 0 => items[p.saturating_sub(1)],
            Some(p) => items[(p + 1).min(items.len() - 1)],
            None if delta < 0 => *items.last().unwrap(),
            None => items[0],
        };
        (self.selected, self.reveal_selected, self.dirty) = (Some(next), true, true);
    }

    pub fn scroll_by(&mut self, delta: isize) {
        if delta < 0 {
            (self.follow, self.scroll) = (false, self.scroll.saturating_sub(delta.unsigned_abs()));
        } else {
            let next = self.scroll.saturating_add(delta as usize);
            (self.follow, self.scroll) = (next >= self.scroll_max, next.min(self.scroll_max));
            self.unseen_output &= !self.follow;
        }
        self.dirty = true;
    }

    pub fn jump_scroll(&mut self, bottom: bool) {
        (self.follow, self.scroll) = (bottom, [0, self.scroll_max][usize::from(bottom)]);
        (self.unseen_output, self.dirty) = (self.unseen_output && !bottom, true);
    }

    pub fn displayed_tps(&self) -> (Option<f64>, bool) {
        self.throughput.displayed()
    }

    pub fn reset_conversation(&mut self) {
        self.transcript.clear();
        self.throughput.reset();
        (self.status, self.waiting_from_stopped, self.cancel_stage) = (Status::Ready, false, 0);
        self.resumable = false;
        self.set_activity(None);
        (self.pending_permission, self.selected) = (None, None);
        (self.reveal_selected, self.scroll, self.scroll_max) = (false, 0, 0);
        (self.follow, self.unseen_output, self.dirty) = (true, false, true);
    }

    pub fn note_session_closed(&mut self) {
        if !std::mem::replace(&mut self.session_open, false) {
            return;
        }
        self.throughput.end_stream();
        self.set_activity(None);
        (
            self.pending_permission,
            self.status,
            self.waiting_from_stopped,
            self.cancel_stage,
        ) = (None, Status::Ready, false, 0);
        let d = self.last_stderr.as_deref().unwrap_or("session ended");
        self.push_notice(format!("error: {d}"), true);
    }

    fn finalize_streams(&mut self) {
        for e in &mut self.transcript {
            if let TranscriptEntry::Assistant { streaming, .. }
            | TranscriptEntry::Thought { streaming, .. } = e
            {
                *streaming = false;
            }
        }
    }

    fn find_tool(&mut self, id: &str, running_only: bool) -> Option<&mut ToolEntry> {
        (!id.is_empty()).then(|| {
            self.transcript.iter_mut().rev().find_map(|e| match e {
                TranscriptEntry::Tool(t)
                    if t.data.call_id == id && (!running_only || t.running) =>
                {
                    Some(t.as_mut())
                }
                _ => None,
            })
        })?
    }

    /// True when Ctrl+R has something to continue (limit stop or user cancel).
    pub fn can_resume(&self) -> bool {
        self.status == Status::Stopped || (self.resumable && self.status == Status::Ready)
    }

    fn adopt_status(&mut self, mut status: StatusSnapshot, streaming_model: bool) {
        self.throughput
            .record_status(status.tokens_per_second, streaming_model);
        if status.tokens_per_second.is_none() {
            status.tokens_per_second = self.throughput.last_tps;
        }
        self.status_snapshot = status;
    }

    fn adopt_meta(
        &mut self,
        mut st: StatusSnapshot,
        model: String,
        goal: String,
        skills: Vec<String>,
    ) {
        if st.model.is_empty() {
            st.model = model;
        }
        if st.goal.is_none() && !goal.is_empty() {
            st.goal = Some(goal);
        }
        if st.active_skills.is_empty() {
            st.active_skills = skills;
        }
        self.throughput.reset();
        self.throughput.record_status(st.tokens_per_second, false);
        self.status_snapshot = st;
    }

    pub fn apply(&mut self, msg: ServerMessage) {
        use ServerMessage as S;
        use TranscriptEntry as E;
        self.dirty = true;
        match msg {
            S::Ready(r) => {
                let mut st = r.status;
                self.session_id = r.session_id;
                if !r.workspace.is_empty() {
                    self.workspace = PathBuf::from(&r.workspace);
                    st.workspace.get_or_insert(r.workspace);
                }
                st.yolo_enabled |= r.yolo_enabled;
                (self.tools, self.key_set, self.lookup_context) =
                    (r.tools, r.key_set, r.key_set && st.context_limit.is_none());
                self.adopt_meta(st, r.model, r.goal, r.active_skills);
            }
            S::Phase { phase, detail } => self.apply_phase(&phase, detail.as_deref().unwrap_or("")),
            S::ThoughtDelta { text } if !text.is_empty() => {
                self.throughput.note_delta(&text, Instant::now());
                match self.transcript.last_mut() {
                    Some(E::Thought {
                        text: b,
                        streaming: true,
                        ..
                    }) => b.push_str(&text),
                    _ => {
                        self.transcript.push(E::Thought {
                            text,
                            expanded: false,
                            streaming: true,
                        });
                        self.selected = Some(self.transcript.len() - 1);
                    }
                }
                self.unseen_output |= !self.follow;
            }
            S::ContentDelta { text } if !text.is_empty() => {
                self.throughput.note_delta(&text, Instant::now());
                if let Some(E::Thought { streaming, .. }) = self.transcript.last_mut() {
                    *streaming = false;
                }
                if matches!(
                    self.activity,
                    None | Some(Activity::Thinking | Activity::Working)
                ) {
                    self.set_activity(Some(Activity::Responding));
                }
                match self.transcript.last_mut() {
                    Some(E::Assistant {
                        text: b,
                        streaming: true,
                        cached_width,
                        ..
                    }) => {
                        b.push_str(&text);
                        *cached_width = 0;
                    }
                    _ => self.transcript.push(E::assistant(text, true)),
                }
                self.unseen_output |= !self.follow;
            }
            S::ToolStart {
                call_id,
                name,
                summary,
            } => {
                self.finalize_streams();
                self.throughput.end_stream();
                self.set_activity(Some(Activity::ToolExecuting(name.clone())));
                let data = StepPayload {
                    call_id,
                    name,
                    summary,
                    ..Default::default()
                };
                self.transcript.push(E::Tool(Box::new(ToolEntry {
                    data,
                    running: true,
                    ..Default::default()
                })));
                self.selected = Some(self.transcript.len() - 1);
                self.unseen_output |= !self.follow;
            }
            S::ToolOutputDelta { call_id, chunk } if !chunk.is_empty() => {
                if let Some(t) = self.find_tool(&call_id, false) {
                    t.live_output.push_str(&chunk);
                    self.unseen_output |= !self.follow;
                }
            }
            S::Step(s) => self.apply_step(*s),
            S::PermissionRequest(p) => {
                self.throughput.end_stream();
                self.pending_permission = Some(PermissionPrompt::new(*p));
                self.status = Status::Waiting;
                self.set_activity(None);
            }
            S::Status { status } => {
                if std::mem::take(&mut self.compacting) {
                    self.push_notice("context compacted", false);
                }
                let streaming_model =
                    self.in_flight() && !matches!(self.activity, Some(Activity::ToolExecuting(_)));
                self.adopt_status(status, streaming_model);
            }
            S::Done(d) => self.apply_done(*d),
            S::Compacted { compaction, status } => {
                (self.compacting, self.status_notice) = (false, None);
                if !status.model.is_empty()
                    || status.context_used > 0
                    || status.context_limit.is_some()
                {
                    let prev_model = self.status_snapshot.model.clone();
                    self.adopt_status(status, false);
                    if self.status_snapshot.model.is_empty() {
                        self.status_snapshot.model = prev_model;
                    }
                }
                let note = compaction
                    .notice()
                    .unwrap_or_else(|| "nothing to compact".into());
                self.push_notice(note, false);
            }
            S::SessionLoaded(s) => {
                self.reset_conversation();
                self.session_id = s.session_id.clone();
                let saved_model = s.model.clone();
                let count = s.messages.len();
                self.adopt_meta(s.status, s.model, s.goal, s.active_skills);
                if s.omitted > 0 {
                    self.push_notice(format!("{} earlier items not shown", s.omitted), false);
                }
                self.transcript
                    .extend(s.messages.into_iter().map(replay_to_entry));
                let model_tag = if saved_model.is_empty() {
                    String::new()
                } else {
                    format!(" ({saved_model})")
                };
                self.push_notice(
                    format!("resumed {}: {count} items{model_tag}", s.session_id),
                    false,
                );
                self.status = if s.stopped_for_limit || s.interrupted {
                    Status::Stopped
                } else {
                    Status::Ready
                };
            }
            S::Undo { ok, path, message } => {
                let fb = match (ok, path) {
                    (true, Some(p)) => format!("restored {p}"),
                    (false, Some(p)) => format!("undo failed for {p}"),
                    (true, None) => "checkpoint restored".into(),
                    (false, None) => "nothing to undo".into(),
                };
                self.note_or((!message.is_empty()).then_some(message), fb, !ok);
                (self.status, self.waiting_from_stopped) = (Status::Ready, false);
                self.set_activity(None);
            }
            S::Models {
                mut models,
                selected,
            } => {
                if !selected.is_empty() && self.status_snapshot.model.is_empty() {
                    self.status_snapshot.model = selected;
                }
                let cur = &self.status_snapshot.model;
                if self.status_snapshot.context_limit.is_none() {
                    self.status_snapshot.context_limit = models
                        .iter()
                        .find(|m| &m.id == cur)
                        .and_then(|m| m.context_length);
                }
                if !cur.is_empty() && !models.iter().any(|m| &m.id == cur) {
                    models.push(CatalogEntry {
                        id: cur.clone(),
                        supports_tools: true,
                        ..Default::default()
                    });
                }
                self.cached_models = models;
                if let Mode::ModelPicker(st) = &mut self.mode {
                    (st.loading, st.index) = (false, 0);
                }
            }
            S::ModelSelected {
                model,
                context_length,
                mut status,
            } => {
                if status.model.is_empty() {
                    status.model = model.clone();
                }
                status.context_limit = status.context_limit.or(context_length);
                if self.status_snapshot.model != status.model {
                    self.throughput.reset();
                }
                self.adopt_status(status, false);
                self.mode = Mode::Compose;
                self.push_notice(format!("model {model}"), false);
            }
            S::List {
                kind,
                items,
                note,
                sessions,
                files,
                files_total,
            } => {
                if kind == "artifacts" && !files.is_empty() {
                    let now = std::time::SystemTime::now()
                        .duration_since(std::time::UNIX_EPOCH)
                        .map_or(0.0, |d| d.as_secs_f64());
                    let total = files_total.max(files.len());
                    let mut text = if total > files.len() {
                        format!("analysis files (showing newest {} of {total})", files.len())
                    } else {
                        format!("analysis files ({total}, newest first)")
                    };
                    for file in &files {
                        text.push('\n');
                        text.push_str(&artifact_row(file, now));
                    }
                    self.push_notice(text, false);
                    self.opt_note(note);
                    return;
                }
                if kind == "sessions" && !sessions.is_empty() {
                    self.session_names = sessions.iter().map(|s| s.id.clone()).collect();
                    for info in &sessions {
                        self.push_notice(session_row(info), false);
                    }
                    self.opt_note(note);
                    return;
                }
                if kind == "sessions" {
                    self.session_names = items.clone();
                } else if kind == "skills" {
                    self.known_skills = items.clone();
                }
                let joined = items.join(", ");
                let body = [joined.as_str(), "(none)"][usize::from(joined.is_empty())];
                self.push_notice(format!("{kind}: {body}"), false);
                self.opt_note(note);
            }
            S::Goal {
                text,
                cleared,
                status,
            } => {
                self.adopt_status(status, false);
                let msg = match (cleared, text.is_empty()) {
                    (true, _) => "goal cleared".into(),
                    (_, true) => "no goal set".into(),
                    _ => format!("goal: {text}"),
                };
                self.push_notice(msg, false);
            }
            S::Skill {
                name,
                active,
                note,
                status,
            } => {
                self.adopt_status(status, false);
                if !name.is_empty() && !self.known_skills.contains(&name) {
                    self.known_skills.push(name.clone());
                }
                let fb = [
                    format!("skill {name} inactive"),
                    format!("using skill {name}"),
                ][usize::from(active)]
                .clone();
                self.note_or(note, fb, false);
            }
            S::SaveSkill { name, path, note } => {
                self.push_notice(format!("saved skill {name} ({path})"), false);
                self.opt_note(note);
            }
            S::EnablePreview {
                name,
                sha256,
                files,
                note,
            } => {
                self.preview_sha = Some((name.clone(), sha256.clone()));
                let (s, n) = (&sha256[..sha256.len().min(8)], files.len());
                self.push_notice(
                    format!(
                        "draft skill {name} ({s}, {n} files) — `/enable-skill {name} confirm {s}`"
                    ),
                    false,
                );
                self.opt_note(note);
            }
            S::EnabledSkill {
                name,
                enabled,
                note,
            } => {
                let fb = [
                    format!("skill {name} not enabled"),
                    format!("enabled skill {name}"),
                ][usize::from(enabled)]
                .clone();
                self.note_or(note, fb, !enabled);
            }
            S::KeySet {
                provider,
                key_set,
                note,
            } => {
                if provider.eq_ignore_ascii_case("openrouter") || provider.is_empty() {
                    self.key_set = key_set;
                    self.lookup_context = key_set && self.status_snapshot.context_limit.is_none();
                }
                self.mode = Mode::Compose;
                let p = [provider.as_str(), "API"][usize::from(provider.is_empty())];
                let verb = ["removed", "configured"][usize::from(key_set)];
                self.note_or(note, format!("{p} key {verb}"), false);
            }
            S::Yolo {
                enabled,
                mut status,
            } => {
                status.yolo_enabled = enabled;
                self.adopt_status(status, false);
                if enabled {
                    self.pending_permission = None;
                }
                let msg = [
                    "YOLO off: tool calls require approval",
                    "YOLO on: tool calls run without approval",
                ][usize::from(enabled)];
                self.push_notice(msg, false);
            }
            S::Error(e) => self.apply_error(*e),
            _ => {}
        }
    }

    fn apply_phase(&mut self, phase: &str, d: &str) {
        let next = match phase {
            "thinking" => {
                self.throughput.end_stream();
                Some(Activity::Thinking)
            }
            "working" => {
                self.throughput.end_stream();
                Some(Activity::Working)
            }
            "tool_calling" => Some(Activity::ToolCalling(d.into())),
            "tool_executing" => {
                self.throughput.end_stream();
                Some(Activity::ToolExecuting(d.into()))
            }
            "idle" => {
                self.throughput.end_stream();
                if std::mem::take(&mut self.compacting) && !d.is_empty() {
                    self.push_notice(d, false);
                }
                None
            }
            _ => None,
        };
        self.set_activity(next);
    }

    fn apply_step(&mut self, mut s: StepPayload) {
        self.throughput.end_stream();
        if self
            .pending_permission
            .as_ref()
            .is_some_and(|p| p.payload.id == s.call_id)
        {
            self.pending_permission = None;
        }
        self.finalize_streams();
        let cancel_requested = self.cancel_stage > 0;
        if let Some(t) = self.find_tool(&s.call_id, true) {
            if s.summary.is_empty() {
                s.summary = std::mem::take(&mut t.data.summary);
            }
            (t.data, t.running) = (s, false);
            if cancel_requested && t.data.error_kind.is_none() && mentions_cancel(&t.data) {
                t.data.error_kind = Some("cancelled".into());
            }
        } else {
            self.transcript
                .push(TranscriptEntry::Tool(Box::new(ToolEntry {
                    data: s,
                    ..Default::default()
                })));
            self.selected = Some(self.transcript.len() - 1);
        }
        self.unseen_output |= !self.follow;
    }

    fn apply_done(&mut self, d: DonePayload) {
        use TranscriptEntry as E;
        if d.cancelled {
            self.drop_cancel_notices();
        }
        self.throughput.end_stream();
        self.set_activity(None);
        (
            self.status_notice,
            self.pending_permission,
            self.cancel_stage,
        ) = (None, None, 0);
        self.waiting_from_stopped = false;
        self.resumable = d.cancelled;
        self.adopt_status(d.status, false);
        let has_thought = self
            .transcript
            .iter()
            .rev()
            .take_while(|e| !matches!(e, E::User(_)))
            .any(|e| matches!(e, E::Thought { .. }));
        let trailing_assistant = matches!(
            self.transcript.last(),
            Some(E::Assistant {
                streaming: true,
                ..
            })
        );
        if let Some(t) = d.thoughts.filter(|s| !has_thought && !s.trim().is_empty()) {
            let entry = E::Thought {
                text: t,
                expanded: false,
                streaming: false,
            };
            if trailing_assistant {
                self.transcript.insert(self.transcript.len() - 1, entry);
            } else {
                self.transcript.push(entry);
            }
        }
        let cancel_echo = d.cancelled && d.response.trim() == STOPPED_ECHO;
        if !d.response.is_empty() && !cancel_echo {
            match self.transcript.last_mut() {
                Some(E::Assistant {
                    text,
                    streaming: true,
                    cached_width,
                    ..
                }) => {
                    if text.is_empty() || d.response.len() > text.len() {
                        (*text, *cached_width) = (d.response, 0);
                    }
                }
                _ => self.transcript.push(E::assistant(d.response, false)),
            }
        }
        self.finalize_streams();
        if d.cancelled {
            for e in self
                .transcript
                .iter_mut()
                .rev()
                .take_while(|e| !matches!(e, E::User(_)))
            {
                if let E::Tool(t) = e {
                    if t.running {
                        t.running = false;
                        t.data.ok = false;
                        t.data.error_kind = Some("cancelled".into());
                    }
                }
            }
        }
        for (hit, msg, err) in [
            (d.cancelled, CANCEL_DONE, false),
            (
                d.stopped_for_budget,
                "stopped at token or spend budget in .atlas/agent.toml",
                false,
            ),
            (
                d.stopped_for_context,
                "stopped: the conversation no longer fits the model context; run /compact or start /new",
                true,
            ),
        ] {
            if hit {
                self.push_notice(msg, err);
            }
        }
        if let Some(notice) = d.compaction.notice() {
            self.push_notice(notice, false);
        }
        self.status = [Status::Ready, Status::Stopped][usize::from(d.stopped_for_limit)];
    }

    fn apply_error(&mut self, e: ErrorPayload) {
        self.throughput.end_stream();
        self.set_activity(None);
        (
            self.status_notice,
            self.pending_permission,
            self.cancel_stage,
            self.compacting,
        ) = (None, None, 0, false);
        if matches!(self.mode, Mode::ModelPicker(ref s) if s.loading) {
            self.mode = Mode::Compose;
        }
        self.resumable = false;
        self.finalize_streams();
        if let Some(s) = e.status {
            self.adopt_status(s, false);
        }
        let mut detail = format!("error: {}", e.message);
        if let Some(c) = e.http_status {
            detail.push_str(&format!(" (HTTP {c})"));
        }
        if let Some(s) = e.elapsed_seconds {
            detail.push_str(&format!(" [{s:.1}s]"));
        }
        if let Some(b) = e.error_body.filter(|b| !b.trim().is_empty()) {
            detail.push('\n');
            detail.extend(b.chars().take(240));
        }
        self.push_notice(detail, true);
        self.status = [Status::Ready, Status::Stopped]
            [usize::from(std::mem::take(&mut self.waiting_from_stopped))];
        self.follow = true;
    }
}

fn replay_to_entry(msg: ReplayMessage) -> TranscriptEntry {
    match msg.role.as_str() {
        "user" => TranscriptEntry::User(msg.text),
        "thought" => TranscriptEntry::Thought {
            text: msg.text,
            expanded: false,
            streaming: false,
        },
        "tool" => {
            let data = StepPayload {
                name: msg.name.unwrap_or_else(|| "tool".into()),
                summary: msg.summary.unwrap_or_default(),
                ok: msg.ok.unwrap_or(true),
                text: msg.text,
                diff: msg.diff,
                ..Default::default()
            };
            TranscriptEntry::Tool(Box::new(ToolEntry {
                data,
                ..Default::default()
            }))
        }
        _ => TranscriptEntry::assistant(msg.text, false),
    }
}
