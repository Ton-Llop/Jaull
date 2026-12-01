//! Monitor: what the running llama-server is doing, refreshed every second, as the TUI's
//! Server monitor shows it. `jaull serve monitor` reads the server (the same reader and rates as
//! the TUI) for as long as it runs, so the page opens with the last minute already in it, chats
//! included; nothing here estimates anything.

use std::collections::VecDeque;
use std::io::{BufRead, BufReader};
use std::process::Stdio;
use std::rc::Rc;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;
use std::time::Instant;

use serde_json::Value;
use slint::{ComponentHandle, ModelRc, VecModel};

use crate::format::{text, thousands, GIB};
use crate::jaull::{self, Job};
use crate::{AppWindow, SlotRow};

/// One minute of generation speed for the chart, a reading a second.
const HISTORY: usize = 60;

/// Which opening of the page is current. Leaving and coming back quickly starts a new reader
/// while the old one is still ending: only the current one may draw or mark the job ended.
static OPENING: AtomicU64 = AtomicU64::new(0);

fn gib(bytes: Option<f64>) -> String {
    bytes.map(|b| format!("{:.1} GiB", b / GIB)).unwrap_or_else(|| "?".into())
}

fn uptime(seconds: u64) -> String {
    let (hours, rest) = (seconds / 3600, seconds % 3600);
    match (hours, rest / 60) {
        (0, 0) => format!("{seconds} s"),
        (0, minutes) => format!("{minutes} min"),
        (hours, minutes) => format!("{hours} h {minutes} min"),
    }
}

/// Starts reading the server once it runs; `stop` ends it when it stops.
pub fn start(window: &AppWindow, job: &Arc<Job>) {
    let mine = OPENING.fetch_add(1, Ordering::SeqCst) + 1;
    job.cancel();
    let current = move || OPENING.load(Ordering::SeqCst) == mine;
    let mut cmd = jaull::command();
    cmd.args(["serve", "monitor"]).stdout(Stdio::piped()).stderr(Stdio::null());
    let mut child = match cmd.spawn() {
        Ok(child) => child,
        Err(e) => {
            window.set_monitor_note(format!("Could not start Jaull: {e}").into());
            return;
        }
    };
    let pid = child.id();
    job.started(pid);
    window.set_monitor_note("Connecting to the server…".into());
    window.set_monitor_chart(ModelRc::default());
    window.set_monitor_peak("".into());
    let stdout = child.stdout.take().expect("stdout is piped");
    let weak = window.as_weak();
    let job = Arc::clone(job);
    std::thread::spawn(move || {
        let mut history: VecDeque<f32> = VecDeque::with_capacity(HISTORY);
        let mut header = String::new();
        let mut since: Option<(Instant, u64)> = None;
        let mut total_context: Option<u64> = None;
        for line in BufReader::new(stdout).lines().map_while(Result::ok) {
            if !current() {
                break;
            }
            let Ok(event) = serde_json::from_str::<Value>(&line) else { continue };
            match event["event"].as_str() {
                Some("server") => {
                    total_context = event["total_context"].as_u64();
                    since = event["up_seconds"].as_u64().map(|up| (Instant::now(), up));
                    let people = match event["users"].as_u64() {
                        Some(1) | None => "1 person".to_string(),
                        Some(n) => format!("{n} people"),
                    };
                    let context = event["context_per_user"].as_u64().map(|c| format!(", {} tokens each", thousands(c))).unwrap_or_default();
                    header = format!("{} · {}/v1 · {people}{context}", text(&event["alias"]), text(&event["url"]));
                }
                Some("snapshot") => {
                    if let Some(rate) = event["generation_tokens_per_second"].as_f64() {
                        if history.len() == HISTORY {
                            history.pop_front();
                        }
                        history.push_back(rate as f32);
                    }
                    let up = since.map(|(at, base)| base + at.elapsed().as_secs());
                    let update = Update::from(&event, &header, up, total_context, &history);
                    let weak = weak.clone();
                    let _ = slint::invoke_from_event_loop(move || {
                        if let Some(window) = weak.upgrade().filter(|_| current()) {
                            update.apply(&window);
                        }
                    });
                }
                Some("unavailable") | Some("stopped") => {
                    let message = text(&event["message"]);
                    let stopped = event["event"].as_str() == Some("stopped");
                    let weak = weak.clone();
                    let _ = slint::invoke_from_event_loop(move || {
                        if let Some(window) = weak.upgrade().filter(|_| current()) {
                            window.set_monitor_live(!stopped);
                            window.set_monitor_note(if stopped { message } else { format!("Not answering: {message}") }.into());
                        }
                    });
                }
                _ => {}
            }
        }
        // Left the page, or opened it again: this process only has to go.
        let _ = child.kill();
        let _ = child.wait();
        job.ended_if(pid);
    });
}

pub fn stop(job: &Job) {
    OPENING.fetch_add(1, Ordering::SeqCst);
    job.cancel();
}

/// Everything one reading changes on the page, worked out off the UI thread.
struct Update {
    header: String,
    answering: i32,
    waiting: i32,
    generation: String,
    prompt: String,
    chart: Vec<f32>,
    peak: String,
    pool_fraction: f32,
    pool_text: String,
    slots: Vec<SlotRow>,
    ram_used: f32,
    ram_text: String,
    ram_low: bool,
    process: String,
    note: String,
}

impl Update {
    fn from(event: &Value, header: &str, up: Option<u64>, total_context: Option<u64>, history: &VecDeque<f32>) -> Self {
        let rate = |key: &str, digits: usize| {
            event[key].as_f64().map(|r| format!("{r:.digits$}")).unwrap_or_else(|| "–".into())
        };
        let peak = history.iter().copied().fold(0.0_f32, f32::max);
        let slots: Vec<SlotRow> = event["slots"]
            .as_array()
            .into_iter()
            .flatten()
            .map(|slot| {
                let used = slot["used_tokens"].as_u64().unwrap_or(0);
                let cap = slot["n_ctx"].as_u64().unwrap_or(0).max(1);
                SlotRow {
                    label: format!("Conversation {}", slot["id"].as_u64().unwrap_or(0) + 1).into(),
                    fraction: (used as f32 / cap as f32).min(1.0),
                    text: format!("{} / {}", thousands(used), thousands(cap)).into(),
                    busy: slot["busy"].as_bool().unwrap_or(false),
                }
            })
            .collect();
        let used: u64 = event["slots"].as_array().into_iter().flatten().map(|s| s["used_tokens"].as_u64().unwrap_or(0)).sum();
        let (pool_fraction, pool_text) = match (event["slots"].is_array(), total_context) {
            (true, Some(total)) if total > 0 => (
                (used as f32 / total as f32).min(1.0),
                format!("{} / {} tokens ({:.0} %)", thousands(used), thousands(total), used as f64 * 100.0 / total as f64),
            ),
            _ => (0.0, String::new()),
        };
        let available = event["ram_available_bytes"].as_f64();
        let total = event["ram_total_bytes"].as_f64();
        let (ram_used, ram_text) = match (available, total) {
            (Some(free), Some(all)) if all > 0.0 => (((all - free) / all) as f32, format!("{} free of {}", gib(Some(free)), gib(Some(all)))),
            _ => (0.0, "?".into()),
        };
        let vram = match (event["process_vram_bytes"].as_f64(), event["gpu_memory_source"].as_str()) {
            // Windows' counters: the card the model uses, and the system RAM the GPU maps
            // (what an integrated GPU uses instead of VRAM).
            (Some(bytes), Some("wddm")) => format!(
                "GPU memory (this server) {} on the card · {} shared (Windows counters)",
                gib(Some(bytes)),
                gib(event["process_gpu_shared_bytes"].as_f64())
            ),
            (Some(bytes), _) => format!("VRAM (this server) {}", gib(Some(bytes))),
            (None, _) => "GPU memory per process is not readable here (NVIDIA, or Windows for any card)".into(),
        };
        let process = format!("llama-server RAM {} · {vram}", gib(event["process_ram_bytes"].as_f64()));
        let mut note = event["note"].as_str().unwrap_or("").to_string();
        if event["asleep"].as_bool() == Some(true) && note.is_empty() {
            note = "Asleep: the model left the GPU after a while without requests; the next one wakes it.".into();
        }
        let header = match up {
            Some(seconds) => format!("{header} · up {}", uptime(seconds)),
            None => header.to_string(),
        };
        Update {
            header,
            answering: event["answering"].as_i64().unwrap_or(0) as i32,
            waiting: event["waiting"].as_i64().unwrap_or(0) as i32,
            generation: rate("generation_tokens_per_second", 1),
            prompt: rate("prompt_tokens_per_second", 0),
            chart: history.iter().map(|r| if peak > 0.0 { r / peak } else { 0.0 }).collect(),
            peak: if peak > 0.0 { format!("peak {peak:.1} tok/s") } else { "no generation yet".into() },
            pool_fraction,
            pool_text,
            slots,
            ram_used,
            ram_text,
            ram_low: event["ram_low"].as_bool().unwrap_or(false),
            process,
            note,
        }
    }

    fn apply(self, window: &AppWindow) {
        window.set_monitor_live(true);
        window.set_monitor_header(self.header.into());
        window.set_monitor_answering(self.answering);
        window.set_monitor_waiting(self.waiting);
        window.set_monitor_generation(self.generation.into());
        window.set_monitor_prompt(self.prompt.into());
        window.set_monitor_chart(ModelRc::from(Rc::new(VecModel::from(self.chart))));
        window.set_monitor_peak(self.peak.into());
        window.set_monitor_pool_fraction(self.pool_fraction);
        window.set_monitor_pool_text(self.pool_text.into());
        window.set_monitor_slots(ModelRc::from(Rc::new(VecModel::from(self.slots))));
        window.set_monitor_ram_used(self.ram_used);
        window.set_monitor_ram_text(self.ram_text.into());
        window.set_monitor_ram_low(self.ram_low);
        window.set_monitor_process(self.process.into());
        window.set_monitor_note(self.note.into());
    }
}

#[cfg(test)]
mod tests {
    use super::{uptime, Update};
    use serde_json::json;
    use std::collections::VecDeque;

    #[test]
    fn a_reading_becomes_the_page() {
        let event = json!({
            "answering": 1, "waiting": 0, "generation_tokens_per_second": 46.76,
            "prompt_tokens_per_second": 110.4, "asleep": false, "note": null,
            "slots": [{"id": 0, "n_ctx": 8192, "used_tokens": 2048, "busy": true}],
            "process_ram_bytes": 675143680u64, "process_vram_bytes": null,
            "ram_available_bytes": 4294967296u64, "ram_total_bytes": 17179869184u64, "ram_low": false,
        });
        let history: VecDeque<f32> = [20.0, 40.0].into_iter().collect();
        let update = Update::from(&event, "Qwen", Some(125), Some(8192), &history);
        assert_eq!((update.generation.as_str(), update.prompt.as_str()), ("46.8", "110"));
        assert_eq!(update.chart, vec![0.5, 1.0]);
        assert_eq!(update.pool_text, "2,048 / 8,192 tokens (25 %)");
        assert!((update.ram_used - 0.75).abs() < 1e-6);
        assert_eq!(update.header, "Qwen · up 2 min");
        assert_eq!(update.slots[0].text.as_str(), "2,048 / 8,192");
        assert_eq!(uptime(7300), "2 h 1 min");
    }
}
