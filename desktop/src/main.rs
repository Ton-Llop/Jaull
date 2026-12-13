// Jaull desktop, experiment: a light window over the existing Python engine.
// The engine runs only while it is needed (one `python -m jaull ... --json` process per
// action), so nothing but this window stays in memory when the app is idle.
//
// This file only connects the window (ui/app.slint) to the modules that do the work:
//   jaull     starting the engine and ending its processes
//   format    JSON values as words (GiB, thousands)
//   icon      the window's icon at the screen's scale (Windows)
//   hardware  the Hardware screen (jaull scan)
//   search    Your needs and Results (jaull recommend)
//   server    starting, cancelling and stopping the model (jaull serve), installing llama.cpp
//   chat      the conversation with llama-server
//   speed     measuring a downloaded model's speed, and its stored speeds (jaull benchmark)
//   context   Results: the largest context that fits (jaull estimate --context-sweep)
//   storage   downloaded files (jaull storage)
//   qr        QR codes for a phone (chat page address, API key)
//   monitor   the Server monitor page (jaull serve monitor, read while a server runs)
//   tools     Advanced tools (jaull inspect, estimate, doctor)
#![windows_subsystem = "windows"]

mod chat;
mod context;
mod format;
mod hardware;
mod icon;
mod jaull;
mod monitor;
mod qr;
mod search;
mod server;
mod speed;
mod storage;
mod tools;

use std::sync::Arc;

use slint::ComponentHandle;

slint::include_modules!();

fn main() -> Result<(), slint::PlatformError> {
    // The software renderer keeps the window at a few MiB; the default OpenGL one loaded
    // the graphics driver and used about 110 MiB in the hello-world measurement.
    if std::env::var_os("SLINT_BACKEND").is_none() {
        std::env::set_var("SLINT_BACKEND", "winit-software");
    }
    let window = AppWindow::new()?;
    let search = Arc::new(jaull::Job::default());
    let tool = Arc::new(jaull::Job::default());
    let install = Arc::new(jaull::Job::default());
    let speed_job = Arc::new(jaull::Job::default());
    let monitor_job = Arc::new(jaull::Job::default());
    let server = Arc::new(server::Server::default());
    let turn = Arc::new(chat::Turn::default());

    // Each callback gets a weak handle to the window (and the state it needs) and does nothing
    // if the window is already gone.
    macro_rules! on {
        ($setter:ident, |$window:ident $(, $arg:ident)*| $body:expr) => {{
            let weak = window.as_weak();
            window.$setter(move |$($arg),*| {
                if let Some($window) = weak.upgrade() {
                    $body
                }
            });
        }};
    }

    on!(on_rescan, |w| hardware::start_scan(&w));
    on!(on_set_gpu_memory, |w, value| hardware::set_gpu_memory(&w, &value));
    // q: the same as closing the window, so the clean-up after `run` happens.
    on!(on_toggle_fullscreen, |w| {
        let window = w.window();
        window.set_fullscreen(!window.is_fullscreen());
    });
    on!(on_quit, |w| {
        let _ = w.hide();
        let _ = slint::quit_event_loop();
    });

    let s = Arc::clone(&search);
    on!(on_find, |w| search::start_search(&w, &s));
    let s = Arc::clone(&search);
    on!(on_cancel, |w| if s.cancel() {
        w.set_search_status("Cancelling…".into());
    });

    let s = Arc::clone(&server);
    on!(on_use_model, |w, repo, quant, context| {
        let request = server::ServeRequest::for_chat(context.to_string());
        server::use_model(&w, &s, &repo, &quant, request);
    });
    let s = Arc::clone(&server);
    on!(on_serve_model, |w, repo, quant, users, context, shared, lan| {
        let request = server::ServeRequest {
            users,
            context: context.to_string(),
            shared,
            lan,
            https: w.get_serve_https(),
            web_ui: w.get_serve_web_ui(),
            cache: w.get_serve_cache(),
            opencode: w.get_serve_opencode(),
            port: w.get_serve_port().to_string(),
            // As in the TUI: a server started from the form opens the monitor.
            open_monitor: true,
        };
        server::use_model(&w, &s, &repo, &quant, request);
    });
    let limits = Arc::new(server::LimitChecks::default());
    on!(on_check_limit, |w, repo, quant, users| server::check_limit(&w, &limits, &repo, &quant, users));
    let s = Arc::clone(&server);
    on!(on_cancel_start, |w| server::cancel_start(&w, &s));
    let s = Arc::clone(&server);
    on!(on_stop_model, |w| server::stop_model(&w, &s));
    let j = Arc::clone(&install);
    let s = Arc::clone(&server);
    on!(on_install_runtime, |w, backend| server::install_runtime(&w, &j, &s, &backend));
    let j = Arc::clone(&install);
    on!(on_cancel_install, |_w| {
        j.cancel();
    });

    let (s, t) = (Arc::clone(&server), Arc::clone(&turn));
    on!(on_send, |w, message| chat::send(&w, &s, &t, &message));
    let (s, t) = (Arc::clone(&server), Arc::clone(&turn));
    on!(on_stop_reply, |w| chat::stop_reply(&w, &s, &t));
    on!(on_chat_edited, |w| chat::cap_input(&w));

    let j = Arc::clone(&speed_job);
    on!(on_measure_speed, |w, repo, quant, download| speed::measure(&w, &j, &repo, &quant, download));
    let j = Arc::clone(&speed_job);
    on!(on_calibrate_speed, |w, download| speed::calibrate(&w, &j, download));
    on!(on_check_rec_downloaded, |w| speed::check_rec_downloaded(&w));
    on!(on_last_speed_for, |w, repo, quant| speed::last_speed(&w, &repo, &quant));
    on!(on_sweep_context, |w, repo, quant| context::sweep(&w, &repo, &quant));
    on!(on_forget_context, |w| context::forget(&w));
    let j = Arc::clone(&speed_job);
    on!(on_cancel_speed, |_w| {
        j.cancel();
    });

    let j = Arc::clone(&monitor_job);
    on!(on_monitor_reading, |w, running| if running { monitor::start(&w, &j) } else { monitor::stop(&j) });

    on!(on_refresh_storage, |w| storage::refresh(&w));
    on!(on_remove_model, |w, repo, filename| storage::remove(&w, vec![repo.to_string(), filename.to_string()]));
    on!(on_remove_logs, |w| storage::remove(&w, vec!["--evaluation-logs".to_string()]));
    let j = Arc::clone(&tool);
    on!(on_run_tool, |w, which, repo, quant, context| tools::run_tool(&w, &j, which, &repo, &quant, &context));
    let j = Arc::clone(&tool);
    on!(on_cancel_tool, |_w| {
        j.cancel();
    });

    window.set_gpu_memory_text(jaull::gpu_memory_gib().unwrap_or_default().into());
    hardware::start_scan(&window);
    server::check_server(&window, &server);
    // `run`, split so the icon can be set once the window exists.
    window.show()?;
    // The header's free RAM, every 3 s: one system call, nothing redraws unless it changes.
    let weak = window.as_weak();
    let refresh_free_ram = move || {
        if let (Some(window), Some(free)) = (weak.upgrade(), hardware::available_ram_gib()) {
            window.set_ram_free_gib(free);
        }
    };
    refresh_free_ram();
    let ram_timer = slint::Timer::default();
    ram_timer.start(slint::TimerMode::Repeated, std::time::Duration::from_secs(3), refresh_free_ram);
    // Once the event loop runs: Slint sets its own 256-pixel icon while it prepares the window.
    let weak = window.as_weak();
    slint::Timer::single_shot(std::time::Duration::from_millis(200), move || {
        if let Some(window) = weak.upgrade() {
            icon::use_exe_icon(window.window());
        }
    });
    let result = slint::run_event_loop();
    let _ = window.hide();
    // Closing the window must not leave a search, a tool or an install running in the
    // background, a download or start half done, nor a model this window started holding
    // gigabytes of memory.
    search.cancel();
    tool.cancel();
    install.cancel();
    speed_job.cancel();
    monitor_job.cancel();
    server::shut_down(&server);
    result
}
