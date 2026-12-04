//! Hardware screen: what `jaull scan --json` detects.

use std::rc::Rc;

use serde_json::Value;
use slint::{ComponentHandle, ModelRc, SharedString, VecModel};

use crate::format::{gib, text, GIB};
use crate::{jaull, AppWindow, Row};

/// Runs the scan in the background and fills the Hardware screen and the header.
pub fn start_scan(window: &AppWindow) {
    window.set_busy(true);
    window.set_status("Detecting hardware… (a few seconds)".into());
    let weak = window.as_weak();
    std::thread::spawn(move || {
        let result = jaull::run_json(&["scan", "--json"]).map(|v| {
            let hw = &v["hardware"];
            (hardware_rows(hw), machine_summary(hw), hw["memory"]["total_bytes"].as_f64().unwrap_or(0.0))
        });
        let _ = slint::invoke_from_event_loop(move || {
            let Some(window) = weak.upgrade() else { return };
            match result {
                Ok((rows, (cores, accelerator), ram_bytes)) => {
                    window.set_machine_cores(cores.into());
                    window.set_machine_accelerator(accelerator.into());
                    if ram_bytes > 0.0 {
                        window.set_ram_total_gib((ram_bytes / GIB) as f32);
                    }
                    let model: Vec<Row> = rows
                        .into_iter()
                        .map(|(label, value)| Row { label: SharedString::from(label), value: SharedString::from(value) })
                        .collect();
                    window.set_rows(ModelRc::from(Rc::new(VecModel::from(model))));
                    window.set_status("Detected by Jaull.".into());
                }
                Err(message) => window.set_status(message.into()),
            }
            window.set_busy(false);
        });
    });
}

/// Turn the `hardware` object of `jaull scan --json` into label/value rows.
fn hardware_rows(hw: &Value) -> Vec<(String, String)> {
    let mut rows = Vec::new();
    let os = match hw["os_version"].as_str() {
        Some(version) => format!("{} ({version})", text(&hw["os"])),
        None => text(&hw["os"]),
    };
    rows.push(("Operating system".into(), os));
    rows.push(("Processor".into(), text(&hw["cpu"]["model"])));
    rows.push((
        "Cores".into(),
        format!(
            "{} physical, {} logical",
            hw["cpu"]["physical_cores"].as_u64().map_or("?".into(), |n| n.to_string()),
            hw["cpu"]["logical_cores"].as_u64().map_or("?".into(), |n| n.to_string())
        ),
    ));
    rows.push((
        "Memory (RAM)".into(),
        format!(
            "{} total, {} free now",
            gib(&hw["memory"]["total_bytes"]).unwrap_or_else(|| "?".into()),
            gib(&hw["memory"]["available_bytes"]).unwrap_or_else(|| "?".into())
        ),
    ));
    for gpu in hw["gpus"].as_array().into_iter().flatten() {
        let vram = gib(&gpu["vram_total_bytes"]).map_or(String::new(), |v| format!(", {v} of video memory"));
        rows.push(("Graphics card".into(), format!("{}{vram}", text(&gpu["name"]))));
    }
    for acc in hw["accelerators"].as_array().into_iter().flatten() {
        let memory = match gib(&acc["dedicated_memory_bytes"]) {
            Some(v) => format!("{v} dedicated"),
            None if acc["shared_memory"].as_bool() == Some(true) => "shares the system RAM".into(),
            None => "memory unknown".into(),
        };
        let backends: Vec<String> = acc["backends"]
            .as_array()
            .into_iter()
            .flatten()
            .filter(|b| b["availability"].as_str() == Some("available"))
            .map(|b| text(&b["backend"]).to_uppercase())
            .collect();
        let usable = if backends.is_empty() { "none detected".to_string() } else { backends.join(", ") };
        rows.push((
            "Accelerator".into(),
            format!("{} ({}, {memory}); can run with: {usable}", text(&acc["name"]), text(&acc["type"])),
        ));
    }
    for disk in hw["storage"].as_array().into_iter().flatten() {
        rows.push((
            format!("Disk {}", text(&disk["mountpoint"])),
            format!(
                "{} free of {}",
                gib(&disk["available_bytes"]).unwrap_or_else(|| "?".into()),
                gib(&disk["total_bytes"]).unwrap_or_else(|| "?".into())
            ),
        ));
    }
    for warning in hw["warnings"].as_array().into_iter().flatten() {
        rows.push(("Warning".into(), text(warning)));
    }
    rows
}

/// For the header, which puts the RAM (total and free now) between them: the cores, and the
/// first accelerator with a usable backend.
fn machine_summary(hw: &Value) -> (String, String) {
    let cores = match (hw["cpu"]["physical_cores"].as_u64(), hw["cpu"]["logical_cores"].as_u64()) {
        (Some(p), Some(l)) => format!("{p}C/{l}T"),
        _ => String::new(),
    };
    let mut parts = Vec::new();
    if let Some(acc) = hw["accelerators"].as_array().and_then(|a| a.first()) {
        let backend = acc["backends"]
            .as_array()
            .into_iter()
            .flatten()
            .find(|b| b["availability"].as_str() == Some("available"))
            .map(|b| text(&b["backend"]));
        parts.push(match backend {
            Some(b) => format!("{} · {b}", text(&acc["name"])),
            None => text(&acc["name"]),
        });
    }
    (cores, parts.join(" · "))
}

/// RAM free right now, in GiB, as Windows counts it (what Jaull calls available memory).
#[cfg(windows)]
pub fn available_ram_gib() -> Option<f32> {
    use windows_sys::Win32::System::SystemInformation::{GlobalMemoryStatusEx, MEMORYSTATUSEX};
    // SAFETY: GlobalMemoryStatusEx only fills the struct it is given, sized by dwLength.
    unsafe {
        let mut status: MEMORYSTATUSEX = std::mem::zeroed();
        status.dwLength = std::mem::size_of::<MEMORYSTATUSEX>() as u32;
        (GlobalMemoryStatusEx(&mut status) != 0).then(|| (status.ullAvailPhys as f64 / GIB) as f32)
    }
}

#[cfg(not(windows))]
pub fn available_ram_gib() -> Option<f32> {
    None
}

/// Hardware screen: keeps the integrated GPU's memory set by hand (or forgets it with an empty
/// field) and detects again, so the rows and every later search use it.
pub fn set_gpu_memory(window: &AppWindow, value: &str) {
    let gib = if value.trim().is_empty() {
        None
    } else {
        match jaull::parse_gib(value) {
            Some(gib) => Some(gib),
            None => {
                window.set_status("Write the GPU memory in GiB, for example 96.".into());
                return;
            }
        }
    };
    if let Err(error) = jaull::set_gpu_memory_gib(gib) {
        window.set_status(format!("Could not save the GPU memory: {error}").into());
        return;
    }
    window.set_gpu_memory_text(gib.map_or(String::new(), |gib| format!("{gib}")).into());
    start_scan(window);
}
