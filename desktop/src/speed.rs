//! Speed on this PC: `jaull benchmark --json` for a downloaded model (the TUI's llama_bench_v2,
//! pp512 and tg128, five repetitions). The Speed page follows llama-bench run by run, from the
//! `progress` lines Jaull passes on, and lists the speeds stored for the model
//! (`jaull benchmark --history`). The records are Jaull's; this only shows them.

use std::collections::VecDeque;
use std::io::{BufRead, BufReader};
use std::path::PathBuf;
use std::process::Stdio;
use std::rc::Rc;
use std::sync::Arc;

use serde_json::Value;
use slint::{ComponentHandle, Model, ModelRc, SharedString, VecModel};

use crate::format::text;
use crate::jaull::{self, Job};
use crate::{AppWindow, SpeedRun};

/// The lines kept in "What it is doing": the milestones of a whole measurement fit.
const LOG_LINES: usize = 12;

/// The milestones worth a line in "What it is doing", in plain words; None for the rest. Each
/// run ("run 3 of 5") already shows in the status line and the bar.
fn milestone(event: &Value) -> Option<String> {
    let message = event["message"].as_str().unwrap_or("");
    if event["finished"].is_string() {
        return Some(format!("Done. {message}"));
    }
    if message.starts_with("Test ") {
        return Some(message.to_string());
    }
    match message {
        "Planning how to run it on this PC" => Some("Planning where it runs: CPU, GPU and how many layers".into()),
        "Downloading artifact" => Some("Downloading the model file (it stays on disk)".into()),
        "Verifying artifact" => Some("Checking the file is complete".into()),
        "Fully verifying selected GGUF" => Some("Checking the file against its SHA-256".into()),
        m if m.starts_with("Running llama_bench_v2") => Some("Starting llama-bench: a 512-token prompt, then 128 tokens written, 5 runs each".into()),
        _ => None,
    }
}

/// The percentage in Jaull's download line ("Downloading artifact ███░ 37 %  1.0 / 2.7 GiB").
fn download_percent(message: &str) -> Option<f32> {
    let rest = message.strip_prefix("Downloading artifact ")?;
    let before = rest.split(" %").next()?;
    before.split_whitespace().last()?.parse::<f32>().ok()
}

/// "Last measured here", under the buttons: the newest stored speed; nothing when there is none.
fn last_line(runs: &[Value]) -> String {
    let Some(run) = runs.first() else {
        return String::new();
    };
    let row = history_row(run);
    format!("Last measured here {}: {} · {} · {}", row.when, row.writing, row.reading, row.place)
}

/// Fills `last-speed` for one model (Results and Setup show it under Measure speed). Read
/// from the stored records, so it shows at once.
pub fn last_speed(window: &AppWindow, repo: &str, quant: &str) {
    let line = if repo.is_empty() || quant.is_empty() { String::new() } else { last_line(&stored_runs(repo, quant)) };
    window.set_last_speed(line.into());
}

fn place(backend: &str, layers: &str) -> String {
    match layers {
        "0" | "" => "on the CPU".to_string(),
        "-1" | "all" => format!("{}, all layers on the GPU", backend.to_uppercase()),
        n => format!("{}, {n} layers on the GPU", backend.to_uppercase()),
    }
}

/// One stored run, as a row of the history.
fn history_row(run: &Value) -> SpeedRun {
    let speed = |name: &str, what: &str| match run[format!("{name}_tokens_per_second")].as_f64() {
        Some(value) => format!("{value:.1} tok/s {what}"),
        None => format!("– {what}"),
    };
    // 2026-12-01T09:38:08+00:00 -> 2026-12-01 09:38 UTC
    let when = run["created_at"].as_str().unwrap_or("");
    let when = if when.len() >= 16 { format!("{} {} UTC", &when[..10], &when[11..16]) } else { when.to_string() };
    SpeedRun {
        when: when.into(),
        writing: speed("generation", "writing").into(),
        reading: speed("prompt", "reading the prompt").into(),
        place: place(run["backend"].as_str().unwrap_or("?"), run["gpu_layers"].as_str().unwrap_or("")).into(),
        method: text(&run["methodology"]).into(),
    }
}

/// Where Jaull keeps its benchmark records (`jaull.paths.user_data_dir("benchmarks")` on
/// Windows): `%LOCALAPPDATA%\jaull\benchmarks`.
fn benchmarks_dir() -> Option<PathBuf> {
    let base = std::env::var_os("LOCALAPPDATA")
        .map(PathBuf::from)
        .or_else(|| std::env::var_os("USERPROFILE").map(|home| PathBuf::from(home).join("AppData").join("Local")))?;
    Some(base.join("jaull").join("benchmarks"))
}

/// One stored record as the history rows read it (the shape of `jaull benchmark --history`),
/// or None when it is not a successful measurement of this repository and quantization.
fn stored_run(envelope: &Value, repo: &str, quant: &str) -> Option<Value> {
    let record = &envelope["benchmark"];
    let artifact = &record["artifact"];
    let same_file = artifact["repo_id"].as_str()?.eq_ignore_ascii_case(repo)
        && artifact["quantization"].as_str().unwrap_or("").eq_ignore_ascii_case(quant);
    let observation = &record["observation"];
    let measurements = observation["measurements"].as_array()?;
    if !same_file || observation["success"].as_bool() != Some(true) || measurements.is_empty() {
        return None;
    }
    let speed = |kind: &str| measurements.iter().find(|m| m["kind"] == kind).and_then(|m| m["mean_tokens_per_second"].as_f64());
    let layers = &record["gpu_layers"];
    let gpu_layers = if layers["full_offload"].as_bool() == Some(true) { "all".to_string() } else { layers["count"].as_u64().unwrap_or(0).to_string() };
    Some(serde_json::json!({
        "created_at": record["identity"]["created_at"],
        "methodology": observation["methodology"],
        "backend": record["requested_backend"],
        "gpu_layers": gpu_layers,
        "prompt_tokens_per_second": speed("prefill"),
        "generation_tokens_per_second": speed("generation"),
    }))
}

/// The speeds Jaull stored for one model, newest first, read straight from its records: a few
/// milliseconds, where starting Jaull to ask costs about two seconds. Unreadable files are skipped.
fn stored_runs(repo: &str, quant: &str) -> Vec<Value> {
    let Some(entries) = benchmarks_dir().and_then(|dir| std::fs::read_dir(dir).ok()) else { return Vec::new() };
    let mut runs: Vec<Value> = entries
        .flatten()
        .filter(|entry| entry.path().extension().is_some_and(|ext| ext == "json"))
        .filter_map(|entry| std::fs::read_to_string(entry.path()).ok())
        .filter_map(|text| serde_json::from_str::<Value>(&text).ok())
        .filter_map(|envelope| stored_run(&envelope, repo, quant))
        .collect();
    // ISO dates in one time zone sort as text.
    runs.sort_by(|a, b| b["created_at"].as_str().cmp(&a["created_at"].as_str()));
    runs
}

/// Fills "Speeds stored for this model" on the Speed page.
fn load_history(window: &AppWindow, repo: &str, quant: &str) {
    let rows: Vec<SpeedRun> = stored_runs(repo, quant).iter().map(history_row).collect();
    window.set_speed_history_note(if rows.is_empty() { "None yet: this is the first measurement of this file." } else { "" }.into());
    window.set_speed_history(ModelRc::from(Rc::new(VecModel::from(rows))));
}

/// One line for the window: both speeds, how sure they are, and where it ran.
fn summary(result: &Value) -> String {
    let speed = |name: &str| -> String {
        match result[format!("{name}_tokens_per_second")].as_f64() {
            Some(mean) => {
                let spread = result[format!("{name}_stddev")].as_f64().unwrap_or(0.0);
                format!("{mean:.1} tok/s (± {spread:.1})")
            }
            None => "not measured".into(),
        }
    };
    let backend = result["backend"].as_str().unwrap_or("?").to_uppercase();
    let place = match result["n_gpu_layers"].as_str() {
        Some("0") | None => "on the CPU".to_string(),
        Some("-1") | Some("all") => format!("{backend}, all layers on the GPU"),
        Some(n) => format!("{backend}, {n} layers on the GPU"),
    };
    format!(
        "Writing: {} · Reading the prompt: {} · {place}, {} runs. Saved by Jaull.",
        speed("generation"),
        speed("prompt"),
        result["repetitions"].as_u64().unwrap_or(0),
    )
}

/// Results: whether the selected recommendation's exact file is among the downloaded ones.
pub fn check_rec_downloaded(window: &AppWindow) {
    let recs = window.get_recs();
    let Some(rec) = recs.row_data(window.get_selected().max(0) as usize) else {
        window.set_rec_downloaded(false);
        return;
    };
    let local = window.get_local_models();
    let found = local.iter().any(|m| m.repo.eq_ignore_ascii_case(&rec.repo) && !m.quant.is_empty() && m.quant.eq_ignore_ascii_case(&rec.quant));
    window.set_rec_downloaded(found);
}

/// The calibration model of Jaull's CPU speed prediction (D135), for the Speed page's history.
const CALIBRATION_REPO: &str = "bartowski/SmolLM2-1.7B-Instruct-GGUF";
const CALIBRATION_QUANT: &str = "Q8_0";

/// `download`: the user agreed to download a file that is not on disk first.
pub fn measure(window: &AppWindow, job: &Arc<Job>, repo: &str, quant: &str, download: bool) {
    if job.running() || window.get_server_busy() || window.get_server_running() {
        return;
    }
    let mut cmd = jaull::command();
    cmd.args(["benchmark", repo, "--json"]);
    if download {
        cmd.arg("--download");
    }
    if !quant.is_empty() {
        cmd.args(["-q", quant]);
    }
    let label = if quant.is_empty() { repo.to_string() } else { format!("{repo} · {quant}") };
    run(window, job, cmd, label, repo, quant, false);
}

/// Results: `jaull calibrate-speed`, the calibration model on the CPU, so CPU plans get a
/// predicted speed. `download`: the user agreed to download it first.
pub fn calibrate(window: &AppWindow, job: &Arc<Job>, download: bool) {
    if job.running() || window.get_server_busy() || window.get_server_running() {
        return;
    }
    let mut cmd = jaull::command();
    cmd.args(["calibrate-speed", "--json"]);
    if download {
        cmd.arg("--download");
    }
    let label = format!("CPU speed calibration · {CALIBRATION_REPO} · {CALIBRATION_QUANT}");
    run(window, job, cmd, label, CALIBRATION_REPO, CALIBRATION_QUANT, true);
}

/// The banner's note: what calibrating costs on this PC.
fn calibration_note(status: &Value) -> String {
    let size = status["size_bytes"].as_f64().map(|b| format!("{:.1} GB", b / 1e9));
    match (status["downloaded"].as_bool(), size) {
        (Some(true), _) => "The calibration model is already on this PC; measuring takes a minute or two.".into(),
        (_, Some(size)) => format!("It downloads a {size} model first, then measures for a minute or two."),
        _ => "It downloads a small model first, then measures for a minute or two.".into(),
    }
}

/// After a search with CPU plans and no predicted speed: asks Jaull whether this PC is
/// calibrated, in the background, and shows the banner only when it is not.
pub fn calibration_status(window: &AppWindow) {
    let weak = window.as_weak();
    let asked_for = crate::search::SEARCH_ID.load(std::sync::atomic::Ordering::SeqCst);
    std::thread::spawn(move || {
        let mut cmd = jaull::command();
        cmd.args(["calibrate-speed", "--status", "--json"]).stdout(Stdio::piped()).stderr(Stdio::null());
        let Ok(output) = cmd.output() else { return };
        let status = String::from_utf8_lossy(&output.stdout)
            .lines()
            .filter_map(|line| serde_json::from_str::<Value>(line).ok())
            .find(|event| event["event"] == "calibration");
        let Some(status) = status else { return };
        if status["calibrated"].as_bool() != Some(false) {
            return;
        }
        let note = calibration_note(&status);
        let downloaded = status["downloaded"].as_bool() == Some(true);
        let _ = slint::invoke_from_event_loop(move || {
            let Some(window) = weak.upgrade() else { return };
            // A newer search may have started or finished while Jaull answered: the banner is
            // only for the list on screen, and only while it still lacks a speed.
            let current = crate::search::SEARCH_ID.load(std::sync::atomic::Ordering::SeqCst);
            if current != asked_for || window.get_searching() || !crate::search::awaits_calibration(&window) {
                return;
            }
            window.set_calibration_note(note.into());
            window.set_calibration_downloaded(downloaded);
            window.set_calibration_needed(true);
        });
    });
}

/// Runs one `jaull benchmark`-shaped measurement on the Speed page: progress, then the result.
fn run(window: &AppWindow, job: &Arc<Job>, mut cmd: std::process::Command, label: String,
       repo: &str, quant: &str, calibration: bool) {
    cmd.stdout(Stdio::piped()).stderr(Stdio::null());
    let mut child = match cmd.spawn() {
        Ok(child) => child,
        Err(e) => {
            window.set_speed_status(format!("Could not start Jaull: {e}").into());
            return;
        }
    };
    job.started(child.id());
    window.set_speed_running(true);
    window.set_speed_result("".into());
    window.set_speed_status("Preparing: checking the file and planning where it runs".into());
    window.set_speed_model(label.into());
    window.set_calibration_done(false);
    window.set_speed_fraction(0.0);
    window.set_speed_step("".into());
    window.set_speed_reading("".into());
    window.set_speed_writing("".into());
    window.set_speed_log(ModelRc::default());
    window.set_page(9);
    load_history(window, repo, quant);
    let stdout = child.stdout.take().expect("stdout is piped");
    let weak = window.as_weak();
    let job = Arc::clone(job);
    let (repo, quant) = (repo.to_string(), quant.to_string());
    std::thread::spawn(move || {
        let mut outcome: Option<Result<Value, String>> = None;
        let mut log: VecDeque<SharedString> = VecDeque::with_capacity(LOG_LINES);
        for line in BufReader::new(stdout).lines().map_while(Result::ok) {
            let Ok(event) = serde_json::from_str::<Value>(&line) else { continue };
            match event["event"].as_str() {
                Some("progress") => {
                    let message = text(&event["message"]);
                    if let Some(line) = milestone(&event) {
                        if log.len() == LOG_LINES {
                            log.pop_front();
                        }
                        log.push_back(line.into());
                    }
                    let lines: Vec<SharedString> = log.iter().cloned().collect();
                    let weak = weak.clone();
                    let _ = slint::invoke_from_event_loop(move || {
                        let Some(window) = weak.upgrade() else { return };
                        window.set_speed_log(ModelRc::from(Rc::new(VecModel::from(lines))));
                        let speed = event["tokens_per_second"].as_f64().map(|v| format!("{v:.1}"));
                        // A download reports its own bar in the message; the step bar waits.
                        if let Some(percent) = download_percent(&message) {
                            window.set_speed_fraction(percent / 100.0);
                            window.set_speed_step("downloading".into());
                        }
                        match (event["finished"].as_str(), speed) {
                            (Some("prompt"), Some(v)) => window.set_speed_reading(v.into()),
                            (Some("generation"), Some(v)) => window.set_speed_writing(v.into()),
                            _ => window.set_speed_status(message.into()),
                        }
                        if let (Some(step), Some(steps)) = (event["step"].as_u64(), event["steps"].as_u64()) {
                            if steps > 0 {
                                window.set_speed_fraction(step as f32 / steps as f32);
                                window.set_speed_step(format!("step {} of {steps}", step + 1).into());
                            }
                        }
                    });
                }
                Some("result") => outcome = Some(Ok(event)),
                Some("error") => outcome = Some(Err(text(&event["message"]))),
                _ => {}
            }
        }
        let _ = child.wait();
        let cancelled = job.ended();
        let _ = slint::invoke_from_event_loop(move || {
            let Some(window) = weak.upgrade() else { return };
            window.set_speed_running(false);
            window.set_speed_step("".into());
            match (cancelled, outcome) {
                (true, _) => window.set_speed_status("Cancelled. Nothing was saved.".into()),
                (false, Some(Ok(result))) => {
                    window.set_speed_status("Measured on this PC and saved.".into());
                    window.set_speed_fraction(1.0);
                    let speed = |name: &str| result[format!("{name}_tokens_per_second")].as_f64().map(|v| format!("{v:.1}")).unwrap_or_default();
                    window.set_speed_reading(speed("prompt").into());
                    window.set_speed_writing(speed("generation").into());
                    window.set_speed_result(summary(&result).into());
                    load_history(&window, &repo, &quant);
                    last_speed(&window, &repo, &quant);
                    if calibration {
                        window.set_speed_status("This PC is calibrated: search again to see the predicted speed of the CPU plans.".into());
                        window.set_calibration_needed(false);
                        window.set_calibration_done(true);
                    }
                }
                (false, Some(Err(message))) => window.set_speed_status(format!("Could not measure it: {message}").into()),
                (false, None) => window.set_speed_status("Jaull ended without a result.".into()),
            }
        });
    });
}

#[cfg(test)]
mod tests {
    use super::{calibration_note, download_percent, history_row, last_line, milestone, summary};

    #[test]
    fn the_calibration_note_says_what_it_downloads() {
        let missing = serde_json::json!({"downloaded": false, "size_bytes": 1_820_414_944u64});
        assert_eq!(calibration_note(&missing), "It downloads a 1.8 GB model first, then measures for a minute or two.");
        let present = serde_json::json!({"downloaded": true, "size_bytes": 1_820_414_944u64});
        assert!(calibration_note(&present).starts_with("The calibration model is already on this PC"));
    }

    #[test]
    fn a_download_line_gives_its_percentage() {
        assert_eq!(download_percent("Downloading artifact ████░░░░ 37 %  1.0 / 2.7 GiB"), Some(37.0));
        assert_eq!(download_percent("Downloading artifact"), None);
        assert_eq!(download_percent("Writing: run 1 of 5"), None);
    }
    use serde_json::json;

    #[test]
    fn only_milestones_reach_the_log_and_the_newest_run_is_the_last_speed() {
        let run = json!({"message": "Reading the prompt: run 3 of 5", "step": 3, "steps": 12});
        let loading = json!({"message": "Test 2 of 2: loading the model", "step": 6, "steps": 12});
        let done = json!({"message": "Writing: 63.5 tok/s", "finished": "generation", "tokens_per_second": 63.5});
        assert_eq!(milestone(&run), None);
        assert_eq!(milestone(&json!({"message": "Scanning hardware"})), None);
        assert_eq!(milestone(&loading).as_deref(), Some("Test 2 of 2: loading the model"));
        assert_eq!(milestone(&done).as_deref(), Some("Done. Writing: 63.5 tok/s"));

        let runs = [
            json!({"created_at": "2026-12-01T09:38:08+00:00", "backend": "cpu", "gpu_layers": "0",
                   "prompt_tokens_per_second": 226.29, "generation_tokens_per_second": 63.47}),
            json!({"created_at": "2026-11-30T10:00:00+00:00", "backend": "cpu", "gpu_layers": "0"}),
        ];
        assert_eq!(last_line(&runs), "Last measured here 2026-12-01 09:38 UTC: 63.5 tok/s writing · 226.3 tok/s reading the prompt · on the CPU");
        assert_eq!(last_line(&[]), "");
    }

    #[test]
    fn a_stored_record_is_read_only_for_its_own_file_and_when_it_measured() {
        // The envelope `BenchmarkStore.save` writes (tests/test_desktop_contract.py keeps it so).
        let envelope = json!({"schema_version": 1, "benchmark": {
            "identity": {"benchmark_id": "bench-1", "created_at": "2026-12-01T09:38:08.123456Z"},
            "artifact": {"repo_id": "Qwen/Qwen2.5-0.5B-Instruct-GGUF", "quantization": "Q4_K_M"},
            "requested_backend": "vulkan", "gpu_layers": {"count": null, "full_offload": true},
            "observation": {"success": true, "methodology": "llama_bench_v2", "measurements": [
                {"kind": "prefill", "mean_tokens_per_second": 226.29},
                {"kind": "generation", "mean_tokens_per_second": 63.47},
            ]},
        }});
        let run = super::stored_run(&envelope, "qwen/qwen2.5-0.5b-instruct-gguf", "q4_k_m").expect("same file");
        assert_eq!((run["gpu_layers"].as_str(), run["generation_tokens_per_second"].as_f64()), (Some("all"), Some(63.47)));
        assert!(super::stored_run(&envelope, "Qwen/Qwen2.5-0.5B-Instruct-GGUF", "Q8_0").is_none());
        let mut failed = envelope.clone();
        failed["benchmark"]["observation"]["success"] = json!(false);
        assert!(super::stored_run(&failed, "Qwen/Qwen2.5-0.5B-Instruct-GGUF", "Q4_K_M").is_none());
    }

    #[test]
    fn a_stored_run_becomes_a_history_row() {
        let run = json!({
            "created_at": "2026-12-01T09:38:08+00:00", "methodology": "llama_bench_v2",
            "backend": "vulkan", "gpu_layers": "all",
            "prompt_tokens_per_second": 226.29, "generation_tokens_per_second": 63.47,
        });
        let row = history_row(&run);
        assert_eq!(row.when.as_str(), "2026-12-01 09:38 UTC");
        assert_eq!((row.writing.as_str(), row.reading.as_str()), ("63.5 tok/s writing", "226.3 tok/s reading the prompt"));
        assert_eq!(row.place.as_str(), "VULKAN, all layers on the GPU");
        let cpu = json!({"backend": "cpu", "gpu_layers": "0"});
        assert_eq!((history_row(&cpu).place.as_str(), history_row(&cpu).writing.as_str()), ("on the CPU", "– writing"));
    }

    #[test]
    fn the_summary_names_both_speeds_and_where_it_ran() {
        let result = json!({
            "backend": "cuda", "n_gpu_layers": "29", "repetitions": 5,
            "prompt_tokens_per_second": 1563.0, "prompt_stddev": 6.0,
            "generation_tokens_per_second": 59.2, "generation_stddev": 0.1,
        });
        assert_eq!(
            summary(&result),
            "Writing: 59.2 tok/s (± 0.1) · Reading the prompt: 1563.0 tok/s (± 6.0) · CUDA, 29 layers on the GPU, 5 runs. Saved by Jaull."
        );
        let cpu = json!({"backend": "cpu", "n_gpu_layers": "0", "repetitions": 5});
        assert!(summary(&cpu).contains("not measured") && summary(&cpu).contains("on the CPU"));
    }
}
