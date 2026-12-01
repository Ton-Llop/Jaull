//! The model server Jaull runs (llama-server): start, cancel, stop and install llama.cpp.

use std::io::{BufRead, BufReader};
use std::process::Stdio;
use std::rc::Rc;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};

use serde_json::Value;
use slint::{ComponentHandle, ModelRc, VecModel};

use crate::format::{text, thousands};
use crate::jaull::{self, Job};
use crate::qr;
use crate::{AppWindow, Msg};

/// Where the chat sends its requests.
#[derive(Clone)]
pub struct Endpoint {
    pub url: String,
    pub key: String,
    pub alias: String,
    /// Jaull's self-signed certificate when the server uses HTTPS (shared on the network).
    pub cert: Option<String>,
}

/// What the Chat page shows about the running server.
#[derive(Default)]
struct ServerInfo {
    alias: String,
    lan_url: String,
    firewall_rule: String,
    sharing: String,
    /// llama.cpp's own chat page, when it was asked for.
    chat_page: String,
    /// How to run opencode so it trusts the certificate, on this PC and inside WSL.
    opencode_command: String,
    wsl_command: String,
    /// The opencode.json Jaull wrote for this server (it holds the API key), to copy.
    opencode_config: String,
}

/// The model server, as far as this window knows it.
#[derive(Default)]
pub struct Server {
    pub endpoint: Mutex<Option<Endpoint>>,
    /// The llama-server this window started (its pid), so closing the window stops that
    /// process and no other: one started later from the CLI or the TUI is left alone.
    own_pid: Mutex<Option<u64>>,
    /// Tokens of context each person has; 0 when Jaull did not say.
    pub context_per_user: AtomicU64,
    /// The conversation sent with every message (role, content).
    pub history: Mutex<Vec<(String, String)>>,
    /// The `serve start` still downloading or starting, so it can be cancelled.
    start: Job,
    /// When the window began waiting for a server that was still loading at start-up.
    waiting_since: Mutex<Option<std::time::Instant>>,
    /// The last start asked for (repo, quantization, how): once llama.cpp is installed,
    /// the same start goes on by itself.
    last_start: Mutex<Option<(String, String, ServeRequest)>>,
}

fn read_key(path: &str) -> Option<String> {
    std::fs::read_to_string(path).ok().map(|key| key.trim().to_string()).filter(|key| !key.is_empty())
}

fn set_server_ready(window: &AppWindow, server: &Server, endpoint: Endpoint, info: ServerInfo) {
    // For a phone: the chat page only helps when it is reachable on the network.
    let shared_page = !info.lan_url.is_empty() && !info.chat_page.is_empty();
    let page = |white_box: bool| if shared_page { qr::image(&info.chat_page, white_box) } else { None }.unwrap_or_default();
    window.set_chat_page_qr(page(false));
    window.set_chat_page_qr_white(page(true));
    window.set_key_qr(qr::image(&endpoint.key, false).unwrap_or_default());
    window.set_key_qr_white(qr::image(&endpoint.key, true).unwrap_or_default());
    window.set_server_url(endpoint.url.clone().into());
    window.set_server_key(endpoint.key.clone().into());
    window.set_server_lan_url(info.lan_url.into());
    window.set_firewall_rule(info.firewall_rule.into());
    window.set_server_sharing(info.sharing.into());
    window.set_chat_page_url(info.chat_page.into());
    window.set_opencode_command(info.opencode_command.into());
    window.set_wsl_command(info.wsl_command.into());
    window.set_opencode_config(info.opencode_config.into());
    *server.endpoint.lock().unwrap() = Some(endpoint);
    window.set_server_running(true);
    window.set_server_status(format!("{} is running.", info.alias).into());
}

/// At start-up: is a Jaull server already running (started by the TUI, the CLI or an earlier window)?
pub fn check_server(window: &AppWindow, server: &Arc<Server>) {
    let weak = window.as_weak();
    let server = Arc::clone(server);
    std::thread::spawn(move || {
        // A server that is running but not answering yet is loading its model: wait for it
        // (up to 10 minutes) instead of telling the person that nothing runs.
        let mut waited = false;
        let status = loop {
            let status = server_status();
            let running = status["running"].as_bool() == Some(true);
            let healthy = status["healthy"].as_bool() == Some(true);
            if !running || healthy || (waited && server_waited_too_long(&server)) {
                break status;
            }
            if !waited {
                waited = true;
                server.waiting_since.lock().unwrap().replace(std::time::Instant::now());
                let alias = text(&status["alias"]);
                let weak = weak.clone();
                let _ = slint::invoke_from_event_loop(move || {
                    if let Some(window) = weak.upgrade() {
                        if !window.get_server_busy() && !window.get_server_running() {
                            window.set_server_status(format!("{alias} is loading (started outside this window)…").into());
                        }
                    }
                });
            }
            std::thread::sleep(std::time::Duration::from_secs(2));
        };
        let ready = status["running"].as_bool() == Some(true) && status["healthy"].as_bool() == Some(true);
        let found = ready
            .then(|| {
                let url = status["url"].as_str()?.to_string();
                let key = status["api_key_path"].as_str().and_then(read_key)?;
                Some((url, key))
            })
            .flatten();
        let _ = slint::invoke_from_event_loop(move || {
            let Some(window) = weak.upgrade() else { return };
            if window.get_server_busy() || window.get_server_running() {
                return;
            }
            let Some((url, key)) = found else {
                if waited {
                    window.set_server_status("The model that was loading did not become ready.".into());
                }
                return;
            };
            let alias = text(&status["alias"]);
            let endpoint = Endpoint { url, key, alias: alias.clone(), cert: status["tls_cert"].as_str().map(str::to_string) };
            let info = ServerInfo { alias, sharing: "Started outside this window.".into(), ..Default::default() };
            server.context_per_user.store(status["context_per_user"].as_u64().unwrap_or(0), Ordering::SeqCst);
            set_server_ready(&window, &server, endpoint, info);
        });
    });
}

fn server_waited_too_long(server: &Server) -> bool {
    server.waiting_since.lock().unwrap().is_some_and(|since| since.elapsed() > std::time::Duration::from_secs(600))
}

/// How to start the server: for this window's chat, or for several people.
#[derive(Clone)]
pub struct ServeRequest {
    pub users: i32,
    /// Tokens per person; empty leaves Jaull's default.
    pub context: String,
    pub shared: bool,
    pub lan: bool,
    /// The TUI's other choices: HTTPS, llama.cpp's chat page, the prompt cache, adding the
    /// server to the opencode on this PC, and a port (empty: Jaull's).
    pub https: bool,
    pub web_ui: bool,
    pub cache: bool,
    pub opencode: bool,
    pub port: String,
    /// Once it runs, show the Server monitor instead of the chat (a server for other people).
    pub open_monitor: bool,
}

impl ServeRequest {
    /// For this window's chat: this PC only, and nothing else on the PC changes.
    pub fn for_chat(context: String) -> Self {
        Self {
            users: 1,
            context,
            shared: false,
            lan: false,
            https: false,
            web_ui: false,
            cache: true,
            opencode: false,
            port: String::new(),
            open_monitor: false,
        }
    }
}

/// What `serve start` ended with.
enum Outcome {
    Started(Endpoint, Box<ServerInfo>, u64),
    /// The message, and the backend to install when llama.cpp is what is missing.
    Failed(String, Option<String>),
}

fn started(event: &Value) -> Outcome {
    let Some(key) = event["api_key_path"].as_str().and_then(read_key) else {
        return Outcome::Failed("The server started but its API key could not be read.".into(), None);
    };
    let users = event["users"].as_u64().unwrap_or(1);
    let context = event["context_per_user"].as_u64().unwrap_or(0);
    let pool = event["total_context"].as_u64().unwrap_or(context);
    let sharing = match users {
        1 => format!("1 person, {} tokens of context.", thousands(context)),
        n if context.saturating_mul(n) > pool => {
            format!("{n} people at once sharing {} tokens (up to {} per person).", thousands(pool), thousands(context))
        }
        n => format!("{n} people at once, {} tokens each.", thousands(context)),
    };
    let endpoint = Endpoint {
        url: text(&event["url"]),
        key,
        alias: text(&event["alias"]),
        cert: event["tls_cert"].as_str().map(str::to_string),
    };
    let field = |name: &str| event[name].as_str().unwrap_or("").to_string();
    let chat_page = if event["web_ui"].as_bool() == Some(true) {
        format!("{}/", event["lan_url"].as_str().or(event["url"].as_str()).unwrap_or(""))
    } else {
        String::new()
    };
    let info = ServerInfo {
        alias: text(&event["alias"]),
        lan_url: field("lan_url"),
        firewall_rule: field("firewall_rule"),
        sharing,
        chat_page,
        opencode_command: field("opencode_command"),
        wsl_command: field("wsl_command"),
        opencode_config: event["opencode_config_path"]
            .as_str()
            .and_then(|path| std::fs::read_to_string(path).ok())
            .unwrap_or_default(),
    };
    Outcome::Started(endpoint, Box::new(info), context)
}

fn failed(event: &Value) -> Outcome {
    // `reason` says what went wrong without reading the message (jaull serve start --json).
    let backend = (event["reason"].as_str() == Some("runtime_missing"))
        .then(|| event["backend"].as_str().map(str::to_string))
        .flatten();
    Outcome::Failed(text(&event["message"]), backend)
}

pub fn use_model(window: &AppWindow, server: &Arc<Server>, repo: &str, quant: &str, request: ServeRequest) {
    if window.get_server_busy() || window.get_server_running() || window.get_replying() {
        return;
    }
    *server.last_start.lock().unwrap() = Some((repo.to_string(), quant.to_string(), request.clone()));
    // A new model starts a new conversation: the last one must not show while this one loads.
    window.set_messages(ModelRc::from(Rc::new(VecModel::<Msg>::default())));
    window.set_chat_note("".into());
    let mut cmd = jaull::command();
    cmd.args(["serve", "start", repo, "--json"]);
    if !quant.is_empty() {
        cmd.args(["-q", quant]);
    }
    if !request.context.is_empty() {
        cmd.args(["--context", &request.context]);
    }
    cmd.args(["--users", &request.users.max(1).to_string()]);
    if request.shared {
        cmd.arg("--shared-context");
    }
    if request.lan {
        cmd.arg("--lan");
    }
    // Explicit, so what the window shows is what runs (Jaull's default follows --lan).
    cmd.arg(if request.https { "--https" } else { "--no-https" });
    if request.web_ui {
        cmd.arg("--web-ui");
    }
    if !request.cache {
        cmd.arg("--no-prompt-cache");
    }
    if !request.opencode {
        cmd.arg("--no-opencode-config");
    }
    if let Ok(port) = request.port.trim().parse::<u16>() {
        cmd.args(["--port", &port.to_string()]);
    }
    cmd.stdout(Stdio::piped()).stderr(Stdio::null());
    let mut child = match cmd.spawn() {
        Ok(child) => child,
        Err(e) => {
            window.set_server_status(format!("Could not start Jaull: {e}").into());
            return;
        }
    };
    server.start.started(child.id());
    window.set_server_busy(true);
    window.set_server_starting(true);
    window.set_runtime_backend("".into());
    window.set_page(4);
    window.set_server_status(format!("Preparing {repo}… The first time it downloads the model, which can take a while.").into());
    let stdout = child.stdout.take().expect("stdout is piped");
    let weak = window.as_weak();
    let server = Arc::clone(server);
    let open_monitor = request.open_monitor;
    std::thread::spawn(move || {
        let mut outcome = None;
        for line in BufReader::new(stdout).lines().map_while(Result::ok) {
            let Ok(event) = serde_json::from_str::<Value>(&line) else { continue };
            match event["event"].as_str() {
                Some("progress") => {
                    let message = text(&event["message"]);
                    let weak = weak.clone();
                    let _ = slint::invoke_from_event_loop(move || {
                        if let Some(window) = weak.upgrade() {
                            window.set_server_status(message.into());
                        }
                    });
                }
                // llama-server runs: from now on this pid is this window's to stop.
                Some("launched") => *server.own_pid.lock().unwrap() = event["pid"].as_u64(),
                Some("started") => {
                    *server.own_pid.lock().unwrap() = event["pid"].as_u64();
                    outcome = Some(started(&event));
                }
                Some("error") => outcome = Some(failed(&event)),
                _ => {}
            }
        }
        let _ = child.wait();
        let cancelled = server.start.ended();
        if cancelled {
            // Ended halfway: the llama-server it launched (detached, so it outlives the start)
            // must not stay behind. Only that pid: before `launched` nothing of this window's
            // runs, and a server running then belongs to someone else (the TUI, a terminal).
            stop_if_own(&server);
            *server.own_pid.lock().unwrap() = None;
        }
        let _ = slint::invoke_from_event_loop(move || {
            let Some(window) = weak.upgrade() else { return };
            window.set_server_busy(false);
            window.set_server_starting(false);
            if cancelled {
                window.set_server_status("Cancelled. Nothing is running.".into());
                return;
            }
            match outcome {
                Some(Outcome::Started(endpoint, info, context)) => {
                    server.history.lock().unwrap().clear();
                    server.context_per_user.store(context, Ordering::SeqCst);
                    window.set_messages(ModelRc::from(Rc::new(VecModel::<Msg>::default())));
                    window.set_chat_note("".into());
                    set_server_ready(&window, &server, endpoint, *info);
                    // Still watching the start: a server from the form goes on to its monitor.
                    if open_monitor && window.get_page() == 4 {
                        window.set_page(8);
                    }
                }
                Some(Outcome::Failed(message, backend)) => {
                    if let Some(backend) = backend {
                        window.set_runtime_backend(backend.into());
                    }
                    window.set_server_status(format!("Could not start the model: {message}").into());
                }
                None => window.set_server_status("Jaull ended without starting the model.".into()),
            }
        });
    });
}

/// Cancel: ends the `serve start` that is downloading or starting the model.
pub fn cancel_start(window: &AppWindow, server: &Server) {
    if server.start.cancel() {
        window.set_server_status("Cancelling…".into());
    }
}

pub fn stop_model(window: &AppWindow, server: &Arc<Server>) {
    window.set_server_busy(true);
    window.set_server_status("Stopping the model…".into());
    let weak = window.as_weak();
    let server = Arc::clone(server);
    std::thread::spawn(move || {
        let ok = jaull::serve_stop();
        let _ = slint::invoke_from_event_loop(move || {
            let Some(window) = weak.upgrade() else { return };
            window.set_server_busy(false);
            if ok {
                *server.endpoint.lock().unwrap() = None;
                *server.own_pid.lock().unwrap() = None;
                window.set_server_running(false);
                window.set_server_status("The model is stopped and its memory is free.".into());
            } else {
                window.set_server_status("Jaull could not stop the model.".into());
            }
        });
    });
}

/// Which limit check is the latest: an older answer that arrives late is dropped.
#[derive(Default)]
pub struct LimitChecks(AtomicU64);

/// `jaull serve limit`: the largest context per person for a downloaded model and a number of
/// people, as the TUI's Set up a local server shows it before starting.
pub fn check_limit(window: &AppWindow, checks: &Arc<LimitChecks>, repo: &str, quant: &str, users: i32) {
    let mine = checks.0.fetch_add(1, Ordering::SeqCst) + 1;
    window.set_limit_largest(-1);
    window.set_limit_status("Working out the largest context…".into());
    let mut cmd = jaull::command();
    cmd.args(["serve", "limit", repo, "--users", &users.max(1).to_string(), "--json"]);
    if !quant.is_empty() {
        cmd.args(["-q", quant]);
    }
    let weak = window.as_weak();
    let checks = Arc::clone(checks);
    std::thread::spawn(move || {
        let answer = cmd.output().map_err(|e| e.to_string()).and_then(|out| {
            serde_json::from_slice::<Value>(&out.stdout)
                .map_err(|_| String::from_utf8_lossy(&out.stderr).trim().to_string())
        });
        let _ = slint::invoke_from_event_loop(move || {
            let Some(window) = weak.upgrade() else { return };
            if checks.0.load(Ordering::SeqCst) != mine {
                return;
            }
            let limit = match answer {
                Ok(limit) if limit["error"].is_null() => limit,
                Ok(limit) => {
                    let message = text(&limit["error"]);
                    window.set_limit_status(format!("Could not work out the largest context: {message}").into());
                    return;
                }
                Err(message) => {
                    window.set_limit_status(format!("Could not work out the largest context: {message}").into());
                    return;
                }
            };
            let users = limit["users"].as_u64().unwrap_or(1);
            let who = if users == 1 { "one person".to_string() } else { format!("each of {users} people") };
            let native = limit["native"]
                .as_u64()
                .map(|n| format!(" The model was trained for {}.", thousands(n)))
                .unwrap_or_default();
            match limit["largest_per_user"].as_u64() {
                Some(largest) => {
                    window.set_limit_largest(largest.min(i32::MAX as u64) as i32);
                    window.set_limit_status(
                        format!("Largest context for {who} on this machine now: {} tokens.{native}", thousands(largest)).into(),
                    );
                }
                None => {
                    window.set_limit_largest(0);
                    window.set_limit_status(
                        format!("This model does not fit for serving {who} on this machine now: free memory counts.").into(),
                    );
                }
            }
        });
    });
}

/// When the window closes: end a start that is still running, and stop a model this
/// window started, so neither keeps gigabytes of memory busy. Other servers are left alone.
pub fn shut_down(server: &Server) {
    // A start still running is ended too; its llama-server, if it had launched, is this
    // window's and has its pid.
    server.start.cancel();
    stop_if_own(server);
}

/// Stops the running server only if it is the one this window launched (same pid).
fn stop_if_own(server: &Server) {
    let Some(own) = *server.own_pid.lock().unwrap() else { return };
    if server_status()["pid"].as_u64() == Some(own) {
        jaull::serve_stop();
    }
}

/// `jaull serve status --json`, or Null when it cannot be read.
fn server_status() -> Value {
    jaull::command()
        .args(["serve", "status", "--json"])
        .output()
        .ok()
        .and_then(|out| serde_json::from_slice(&out.stdout).ok())
        .unwrap_or(Value::Null)
}

/// `jaull runtime install --backend <b>`: the pinned llama.cpp build, downloaded and checked.
/// `job` lets Cancel end it.
pub fn install_runtime(window: &AppWindow, job: &Arc<Job>, server: &Arc<Server>, backend: &str) {
    if job.running() {
        return;
    }
    window.set_runtime_installing(true);
    window.set_server_status(format!("Installing llama.cpp ({backend})… a few hundred MB.").into());
    let mut cmd = jaull::command();
    cmd.args(["runtime", "install", "--backend", backend]).env("NO_COLOR", "1");
    let weak = window.as_weak();
    let job = Arc::clone(job);
    let server = Arc::clone(server);
    std::thread::spawn(move || {
        let result = job.output(cmd);
        let _ = slint::invoke_from_event_loop(move || {
            let Some(window) = weak.upgrade() else { return };
            window.set_runtime_installing(false);
            match result {
                Ok(None) => window.set_server_status("llama.cpp install cancelled. Nothing was installed.".into()),
                Ok(Some(out)) if out.status.success() => {
                    window.set_runtime_backend("".into());
                    // The model it was needed for starts now; it was already downloaded.
                    let again = server.last_start.lock().unwrap().clone();
                    match again {
                        Some((repo, quant, request)) => {
                            window.set_server_status("llama.cpp is installed. Starting the model…".into());
                            use_model(&window, &server, &repo, &quant, request);
                        }
                        None => window.set_server_status("llama.cpp is installed. Start the model again.".into()),
                    }
                }
                Ok(Some(out)) => {
                    let err = String::from_utf8_lossy(&out.stderr);
                    window.set_server_status(format!("Could not install llama.cpp: {}", jaull::strip_ansi(err.trim())).into());
                }
                Err(e) => window.set_server_status(format!("Could not start Jaull: {e}").into()),
            }
        });
    });
}

#[cfg(test)]
mod tests {
    use super::{failed, Outcome};
    use serde_json::json;

    #[test]
    fn a_missing_llama_cpp_offers_the_backend_jaull_names() {
        let event = json!({"event": "error", "code": 6, "reason": "runtime_missing", "backend": "vulkan",
                           "message": "llama-server was not found."});
        let Outcome::Failed(message, backend) = failed(&event) else { panic!("expected a failure") };
        assert_eq!((message.as_str(), backend.as_deref()), ("llama-server was not found.", Some("vulkan")));
        // Other errors offer nothing, even if their text mentions an install command.
        let other = json!({"event": "error", "code": 5, "message": "Run `jaull runtime install --backend cpu`"});
        let Outcome::Failed(_, backend) = failed(&other) else { panic!("expected a failure") };
        assert_eq!(backend, None);
    }
}
