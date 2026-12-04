//! Starting the Python engine: one `python -m jaull <command>` process per action.

use std::path::{Path, PathBuf};
use std::process::{Command, Output, Stdio};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Mutex;

use serde_json::Value;

#[cfg(windows)]
const CREATE_NO_WINDOW: u32 = 0x0800_0000;

/// How to start Jaull: JAULL_PYTHON (an interpreter with Jaull installed), then the Python
/// the installer puts next to this executable, then this checkout's virtualenv, then a
/// `jaull` on PATH. Python is started directly, with `-m jaull`, so that cancelling a
/// search can end the whole process tree.
pub fn command() -> Command {
    let bundled = std::env::current_exe()
        .ok()
        .and_then(|exe| exe.parent().map(|dir| dir.join("python").join("python.exe")))
        .filter(|python| python.exists())
        .map(|python| python.to_string_lossy().into_owned());
    let python = std::env::var("JAULL_PYTHON").ok().or(bundled).or_else(|| {
        let dev = concat!(env!("CARGO_MANIFEST_DIR"), "/../.venv/Scripts/python.exe");
        Path::new(dev).exists().then(|| dev.to_string())
    });
    let mut cmd = match python {
        Some(python) => {
            let mut cmd = Command::new(python);
            cmd.args(["-m", "jaull"]);
            cmd
        }
        None => Command::new("jaull"),
    };
    // Into a pipe, Python on Windows writes in the old code page (cp1252), and the window reads
    // UTF-8: ✓, … and accented paths came out as ◆?. Ask for UTF-8 everywhere.
    cmd.env("PYTHONUTF8", "1").env("PYTHONIOENCODING", "utf-8");
    if let Some(gib) = gpu_memory_gib() {
        cmd.env(GPU_MEMORY_ENV, gib);
    }
    hide_console(&mut cmd);
    cmd
}

/// Read by the engine's hardware detection (jaull/hardware/gpu_memory_override.py).
const GPU_MEMORY_ENV: &str = "JAULL_GPU_MEMORY_GIB";

/// The integrated GPU's memory set on the Hardware screen (issue #32), kept between sessions.
fn gpu_memory_file() -> Option<PathBuf> {
    std::env::var_os("LOCALAPPDATA").map(|base| PathBuf::from(base).join("jaull").join("desktop-gpu-memory-gib.txt"))
}

pub fn gpu_memory_gib() -> Option<String> {
    let text = std::fs::read_to_string(gpu_memory_file()?).ok()?;
    let text = text.trim();
    (!text.is_empty()).then(|| text.to_string())
}

/// Saves the value, or forgets it with None.
pub fn set_gpu_memory_gib(gib: Option<f32>) -> std::io::Result<()> {
    let Some(path) = gpu_memory_file() else { return Ok(()) };
    match gib {
        Some(gib) => {
            if let Some(dir) = path.parent() {
                std::fs::create_dir_all(dir)?;
            }
            std::fs::write(path, format!("{gib}"))
        }
        None if path.exists() => std::fs::remove_file(path),
        None => Ok(()),
    }
}

/// "96", "15,5" or "15.5" as GiB; None for anything that is not a positive number.
pub fn parse_gib(text: &str) -> Option<f32> {
    text.trim().replace(',', ".").parse::<f32>().ok().filter(|gib| gib.is_finite() && *gib > 0.0)
}

/// Ends a process and its children (the virtualenv's python.exe starts another one).
pub fn kill_tree(pid: u32) {
    let mut cmd = Command::new("taskkill");
    cmd.args(["/F", "/T", "/PID", &pid.to_string()]).stdout(Stdio::null()).stderr(Stdio::null());
    hide_console(&mut cmd);
    let _ = cmd.status();
}

/// A Jaull process the window can cancel: a search, a model start, a tool, a llama.cpp install.
#[derive(Default)]
pub struct Job {
    pid: Mutex<Option<u32>>,
    cancelled: AtomicBool,
}

impl Job {
    pub fn started(&self, pid: u32) {
        *self.pid.lock().unwrap() = Some(pid);
        self.cancelled.store(false, Ordering::SeqCst);
    }

    /// The process ended; true when it ended because of `cancel`.
    pub fn ended(&self) -> bool {
        *self.pid.lock().unwrap() = None;
        self.cancelled.load(Ordering::SeqCst)
    }

    /// Forgets `pid` if it is still the job's: a newer process may have taken its place.
    pub fn ended_if(&self, pid: u32) {
        let mut current = self.pid.lock().unwrap();
        if *current == Some(pid) {
            *current = None;
        }
    }

    pub fn running(&self) -> bool {
        self.pid.lock().unwrap().is_some()
    }

    /// Ends the process tree; false when nothing was running.
    pub fn cancel(&self) -> bool {
        let Some(pid) = *self.pid.lock().unwrap() else { return false };
        self.cancelled.store(true, Ordering::SeqCst);
        kill_tree(pid);
        true
    }

    /// Like `Command::output`, but `cancel` can end it: then it returns `None`.
    pub fn output(&self, mut cmd: Command) -> std::io::Result<Option<Output>> {
        let child = cmd.stdout(Stdio::piped()).stderr(Stdio::piped()).spawn()?;
        self.started(child.id());
        let out = child.wait_with_output();
        if self.ended() {
            return Ok(None);
        }
        out.map(Some)
    }
}

/// Runs a command that prints one JSON document and waits for it.
pub fn run_json(args: &[&str]) -> Result<Value, String> {
    let out = command()
        .args(args)
        .output()
        .map_err(|e| format!("Could not start Jaull: {e}"))?;
    if !out.status.success() {
        let err = String::from_utf8_lossy(&out.stderr);
        return Err(format!("Jaull failed: {}", err.trim()));
    }
    serde_json::from_slice(&out.stdout).map_err(|e| format!("Unexpected output from Jaull: {e}"))
}

/// `jaull serve stop`, waiting for it; true when it worked.
pub fn serve_stop() -> bool {
    command()
        .args(["serve", "stop"])
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .status()
        .map(|s| s.success())
        .unwrap_or(false)
}

/// Removes terminal colour codes, in case a tool prints them anyway.
pub fn strip_ansi(text: &str) -> String {
    let mut out = String::with_capacity(text.len());
    let mut chars = text.chars().peekable();
    while let Some(c) = chars.next() {
        if c == '\u{1b}' {
            if chars.peek() == Some(&'[') {
                chars.next();
                for c in chars.by_ref() {
                    if c.is_ascii_alphabetic() {
                        break;
                    }
                }
            }
            continue;
        }
        out.push(c);
    }
    out
}

/// Without this every Jaull process would flash a console window.
fn hide_console(cmd: &mut Command) {
    #[cfg(windows)]
    {
        use std::os::windows::process::CommandExt;
        cmd.creation_flags(CREATE_NO_WINDOW);
    }
    #[cfg(not(windows))]
    let _ = cmd;
}

#[cfg(test)]
mod tests {
    use super::parse_gib;

    #[test]
    fn gpu_memory_accepts_a_decimal_comma_and_rejects_the_rest() {
        assert_eq!(parse_gib(" 96 "), Some(96.0));
        assert_eq!(parse_gib("15,5"), Some(15.5));
        for bad in ["", "abc", "0", "-4", "inf", "NaN"] {
            assert_eq!(parse_gib(bad), None, "{bad}");
        }
    }
}
