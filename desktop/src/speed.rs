//! Speed on this PC: `jaull benchmark --json` for a downloaded model (the TUI's llama_bench_v2,
//! pp512 and tg128, five repetitions). The record is stored by Jaull; this shows the numbers.

use std::io::{BufRead, BufReader};
use std::process::Stdio;
use std::sync::Arc;

use serde_json::Value;
use slint::ComponentHandle;

use crate::format::text;
use crate::jaull::{self, Job};
use crate::AppWindow;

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

pub fn measure(window: &AppWindow, job: &Arc<Job>, repo: &str, quant: &str) {
    if job.running() || window.get_server_busy() || window.get_server_running() {
        return;
    }
    let mut cmd = jaull::command();
    cmd.args(["benchmark", repo, "--json"]);
    if !quant.is_empty() {
        cmd.args(["-q", quant]);
    }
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
    window.set_speed_status("Preparing… (about a minute for a small model, a few for a large one)".into());
    let stdout = child.stdout.take().expect("stdout is piped");
    let weak = window.as_weak();
    let job = Arc::clone(job);
    std::thread::spawn(move || {
        let mut outcome: Option<Result<String, String>> = None;
        for line in BufReader::new(stdout).lines().map_while(Result::ok) {
            let Ok(event) = serde_json::from_str::<Value>(&line) else { continue };
            match event["event"].as_str() {
                Some("progress") => {
                    let message = text(&event["message"]);
                    let weak = weak.clone();
                    let _ = slint::invoke_from_event_loop(move || {
                        if let Some(window) = weak.upgrade() {
                            window.set_speed_status(message.into());
                        }
                    });
                }
                Some("result") => outcome = Some(Ok(summary(&event))),
                Some("error") => outcome = Some(Err(text(&event["message"]))),
                _ => {}
            }
        }
        let _ = child.wait();
        let cancelled = job.ended();
        let _ = slint::invoke_from_event_loop(move || {
            let Some(window) = weak.upgrade() else { return };
            window.set_speed_running(false);
            match (cancelled, outcome) {
                (true, _) => window.set_speed_status("Cancelled. Nothing was saved.".into()),
                (false, Some(Ok(result))) => {
                    window.set_speed_status("Measured on this PC.".into());
                    window.set_speed_result(result.into());
                }
                (false, Some(Err(message))) => window.set_speed_status(format!("Could not measure it: {message}").into()),
                (false, None) => window.set_speed_status("Jaull ended without a result.".into()),
            }
        });
    });
}

#[cfg(test)]
mod tests {
    use super::summary;
    use serde_json::json;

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
