//! Advanced tools: `jaull inspect|estimate|doctor`, shown as their plain-text report.

use std::sync::Arc;

use slint::ComponentHandle;

use crate::jaull::{self, Job};
use crate::AppWindow;

/// `job` lets Cancel end a tool that takes long (an inspect of a big repository, a slow network).
pub fn run_tool(window: &AppWindow, job: &Arc<Job>, tool: i32, repo: &str, quant: &str, context: &str) {
    if job.running() {
        return;
    }
    let mut cmd = jaull::command();
    match tool {
        1 => {
            cmd.args(["inspect", repo.trim()]);
        }
        2 => {
            cmd.args(["estimate", repo.trim()]);
            if !quant.trim().is_empty() {
                cmd.args(["-q", quant.trim()]);
            }
            if !context.trim().is_empty() {
                cmd.args(["-c", context.trim()]);
            }
        }
        _ => {
            cmd.arg("doctor");
        }
    }
    // Wide enough for the long paths Doctor and Inspect print; the output scrolls sideways.
    cmd.env("NO_COLOR", "1").env("COLUMNS", "200").env("TERM", "dumb");
    window.set_tool_running(true);
    window.set_tool_output("".into());
    let weak = window.as_weak();
    let job = Arc::clone(job);
    std::thread::spawn(move || {
        let output = match job.output(cmd) {
            Ok(None) => "Cancelled.".to_string(),
            Ok(Some(out)) => {
                let mut text = String::from_utf8_lossy(&out.stdout).to_string();
                let err = String::from_utf8_lossy(&out.stderr);
                if !err.trim().is_empty() {
                    text.push('\n');
                    text.push_str(&err);
                }
                jaull::strip_ansi(&text)
            }
            Err(e) => format!("Could not start Jaull: {e}"),
        };
        let _ = slint::invoke_from_event_loop(move || {
            if let Some(window) = weak.upgrade() {
                window.set_tool_running(false);
                window.set_tool_output(output.trim_end().into());
            }
        });
    });
}
