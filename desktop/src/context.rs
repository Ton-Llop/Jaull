//! Context on this PC (Results): the TUI's Context tab. `jaull estimate --context-sweep --json`
//! estimates the model at several contexts and names the largest one that still fits; this
//! only lays out what Jaull computed. It is asked for, not run for every selection, because a
//! sweep estimates the model several times.

use std::rc::Rc;
use std::sync::atomic::{AtomicU64, Ordering};

use serde_json::Value;
use slint::{ComponentHandle, ModelRc, VecModel};

use crate::format::{thousands, GIB};
use crate::jaull;
use crate::{AppWindow, ContextRow};

/// Which request is current: a sweep for a model the user has left is not shown.
static ASKED: AtomicU64 = AtomicU64::new(0);

/// Plain words for a status, as the result card uses them.
fn status_words(status: &str) -> &'static str {
    match status {
        "comfortable" => "fits comfortably",
        "compatible" => "fits",
        "tight" => "fits, little room to spare",
        "memory_pressure" => "only with other programs closed",
        "offloading_required" => "partly on the processor",
        "insufficient" => "does not fit",
        _ => "not known",
    }
}

/// The rows, the headline and the notes of one sweep.
fn layout(sweep: &Value) -> (Vec<ContextRow>, String, String) {
    let points = sweep["points"].as_array().cloned().unwrap_or_default();
    let peak = points.iter().filter_map(|p| p["total_bytes"].as_f64()).fold(0.0, f64::max);
    let largest = sweep["largest_fitting"].as_u64();
    let rows = points
        .iter()
        .map(|p| {
            let tokens = p["context_length"].as_u64().unwrap_or(0);
            let total = p["total_bytes"].as_f64();
            let status = p["status"].as_str().unwrap_or("unknown");
            ContextRow {
                tokens: thousands(tokens).into(),
                fraction: match total {
                    Some(t) if peak > 0.0 => (t / peak) as f32,
                    _ => 0.0,
                },
                total: total.map(|t| format!("{:.1} GiB", t / GIB)).unwrap_or_else(|| "?".into()).into(),
                kv: p["kv_cache_bytes"].as_f64().map(|k| format!("KV cache {:.2} GiB", k / GIB)).unwrap_or_default().into(),
                status: status.into(),
                words: status_words(status).into(),
                largest: largest == Some(tokens),
            }
        })
        .collect();
    let headline = match largest {
        Some(tokens) => format!("Largest context that fits: {} tokens", thousands(tokens)),
        None => "Largest context that fits: none of these".into(),
    };
    let confidence = points.iter().filter_map(|p| p["confidence"].as_str()).next().unwrap_or("unknown");
    let mut notes: Vec<String> = sweep["notes"].as_array().into_iter().flatten().filter_map(|n| n.as_str().map(str::to_string)).collect();
    notes.insert(0, format!("Estimated from the model's files and this PC's free memory now (confidence {confidence}); nothing was downloaded."));
    (rows, headline, notes.join(" "))
}

/// Results → Context on this PC: runs the sweep for the selected recommendation.
pub fn sweep(window: &AppWindow, repo: &str, quant: &str) {
    let mine = ASKED.fetch_add(1, Ordering::SeqCst) + 1;
    window.set_context_busy(true);
    window.set_context_rows(ModelRc::default());
    window.set_context_headline("".into());
    window.set_context_note("Estimating the memory at each context… (a few seconds)".into());
    let mut args = vec!["estimate".to_string(), repo.to_string(), "--context-sweep".into(), "--json".into()];
    if !quant.is_empty() {
        args.extend(["-q".to_string(), quant.to_string()]);
    }
    let weak = window.as_weak();
    std::thread::spawn(move || {
        let args: Vec<&str> = args.iter().map(String::as_str).collect();
        let result = jaull::run_json(&args);
        let _ = slint::invoke_from_event_loop(move || {
            let Some(window) = weak.upgrade() else { return };
            if ASKED.load(Ordering::SeqCst) != mine {
                return;
            }
            window.set_context_busy(false);
            match result {
                Ok(report) if report["context_sweep"].is_object() => {
                    let (rows, headline, note) = layout(&report["context_sweep"]);
                    window.set_context_rows(ModelRc::from(Rc::new(VecModel::from(rows))));
                    window.set_context_headline(headline.into());
                    window.set_context_note(note.into());
                }
                Ok(_) => window.set_context_note("Jaull gave no context estimate for this model.".into()),
                Err(message) => window.set_context_note(message.into()),
            }
        });
    });
}

/// Another recommendation is selected: its context has not been estimated yet.
pub fn forget(window: &AppWindow) {
    ASKED.fetch_add(1, Ordering::SeqCst);
    window.set_context_busy(false);
    window.set_context_rows(ModelRc::default());
    window.set_context_headline("".into());
    window.set_context_note("".into());
}

#[cfg(test)]
mod tests {
    use super::layout;
    use serde_json::json;

    #[test]
    fn a_sweep_becomes_rows_with_the_largest_marked() {
        // From `jaull estimate Qwen/Qwen2.5-7B-Instruct-GGUF -q Q3_K_M --context-sweep --json`.
        let sweep = json!({
            "largest_fitting": 4096, "native_limit": 131072,
            "notes": ["Capped at the model's native context of 131072 tokens."],
            "points": [
                {"context_length": 2048, "total_bytes": 5380412515u64, "kv_cache_bytes": 117440512, "status": "tight", "confidence": "low"},
                {"context_length": 4096, "total_bytes": 5497853027u64, "kv_cache_bytes": 234881024, "status": "tight", "confidence": "low"},
                {"context_length": 8192, "total_bytes": 5732734051u64, "kv_cache_bytes": 469762048, "status": "memory_pressure", "confidence": "low"},
            ],
        });
        let (rows, headline, note) = layout(&sweep);
        assert_eq!(headline, "Largest context that fits: 4,096 tokens");
        assert_eq!(rows.iter().filter(|r| r.largest).map(|r| r.tokens.to_string()).collect::<Vec<_>>(), ["4,096"]);
        assert_eq!((rows[0].total.as_str(), rows[0].kv.as_str()), ("5.0 GiB", "KV cache 0.11 GiB"));
        assert_eq!(rows[2].words.as_str(), "only with other programs closed");
        assert!((rows[2].fraction - 1.0).abs() < 1e-6);
        assert!(note.contains("confidence low") && note.contains("131072"));
    }
}
