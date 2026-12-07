//! One CUDA model per bridge. Only the bridge owns the worker's private pipes.
//! Supports both single-line request/response (`exchange`), live GPU LoRA adapter
//! control (`adapter_command`), and true token-by-token streaming (`exchange_stream`).
use std::io::{BufRead, BufReader, Read, Write};
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::sync::mpsc::{self, Receiver, Sender};
use std::thread::{self, JoinHandle};
use std::time::Duration;

use super::native_inference::InferenceError;

enum WorkerJob {
    Single {
        request: String,
        reply: Sender<Option<String>>,
    },
    // Reserved for the streaming bridge endpoint; the current HTTP bridge uses Single.
    #[allow(dead_code)]
    Stream {
        request: String,
        events: Sender<StreamEvent>,
    },
}

// Events are produced by the streaming path, which is not exposed by the
// current HTTP bridge. Keep the type until that endpoint is enabled.
#[allow(dead_code)]
enum StreamEvent {
    Token(u32),
    Done(&'static str),
    Error(InferenceError),
}

const LOST: InferenceError = (
    "503 Service Unavailable",
    "resident engine stopped before responding",
);

#[cfg(windows)]
mod win_job {
    use std::ffi::c_void;
    use std::os::windows::io::AsRawHandle;
    use std::process::Child;

    const JOB_OBJECT_EXTENDED_LIMIT_INFORMATION: u32 = 9;
    const JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE: u32 = 0x0000_2000;

    #[repr(C)]
    struct JobObjectBasicLimitInformation {
        per_process_user_time_limit: i64,
        per_job_user_time_limit: i64,
        limit_flags: u32,
        minimum_working_set_size: usize,
        maximum_working_set_size: usize,
        active_process_limit: u32,
        affinity: usize,
        priority_class: u32,
        scheduling_class: u32,
    }

    #[repr(C)]
    struct IoCounters {
        _data: [u64; 6],
    }

    #[repr(C)]
    struct JobObjectExtendedLimitInformation {
        basic: JobObjectBasicLimitInformation,
        io: IoCounters,
        process_memory_limit: usize,
        job_memory_limit: usize,
        peak_process_memory_used: usize,
        peak_job_memory_used: usize,
    }

    #[link(name = "kernel32")]
    unsafe extern "system" {
        fn CreateJobObjectW(attrs: *const c_void, name: *const u16) -> *mut c_void;
        fn SetInformationJobObject(job: *mut c_void, class: u32, info: *const c_void, len: u32) -> i32;
        fn AssignProcessToJobObject(job: *mut c_void, process: *mut c_void) -> i32;
        fn CloseHandle(handle: *mut c_void) -> i32;
    }

    /// Owns a Windows Job Object with KILL_ON_JOB_CLOSE so the child CUDA process
    /// and its VRAM are ALWAYS reclaimed by the OS if inkling2-shell exits or crashes.
    pub struct KillOnCloseJob(*mut c_void);
    unsafe impl Send for KillOnCloseJob {}

    impl KillOnCloseJob {
        pub fn attach(child: &Child) -> Option<Self> {
            unsafe {
                let job = CreateJobObjectW(std::ptr::null(), std::ptr::null());
                if job.is_null() {
                    return None;
                }
                let mut info: JobObjectExtendedLimitInformation = std::mem::zeroed();
                info.basic.limit_flags = JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE;
                let ok_set = SetInformationJobObject(
                    job,
                    JOB_OBJECT_EXTENDED_LIMIT_INFORMATION,
                    (&info as *const JobObjectExtendedLimitInformation).cast(),
                    std::mem::size_of::<JobObjectExtendedLimitInformation>() as u32,
                );
                if ok_set == 0 || AssignProcessToJobObject(job, child.as_raw_handle().cast()) == 0 {
                    CloseHandle(job);
                    return None;
                }
                Some(Self(job))
            }
        }
    }

    impl Drop for KillOnCloseJob {
        fn drop(&mut self) {
            if !self.0.is_null() {
                unsafe { CloseHandle(self.0); }
                self.0 = std::ptr::null_mut();
            }
        }
    }
}

pub struct ResidentEngine {
    pub model: PathBuf,
    pub capacity: usize,
    child: Child,
    #[cfg(windows)]
    _job: Option<win_job::KillOnCloseJob>,
    requests: Option<Sender<WorkerJob>>,
    reader: Option<JoinHandle<()>>,
}

impl ResidentEngine {
    pub fn start(binary: &Path, model: &Path, capacity: usize) -> Result<Self, InferenceError> {
        let mut command = Command::new(binary);
        command
            .arg("serve-token-ids")
            .arg(model)
            .arg("--context")
            .arg(capacity.to_string())
            .env_remove("INKLING2_BRIDGE_TOKEN")
            .env_remove("INKLING2_INFERENCE_TOKEN")
            .env_remove("INKLING2_UPSTREAM_API_KEY")
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::inherit());
        #[cfg(windows)]
        {
            use std::os::windows::process::CommandExt;
            command.creation_flags(0x08000000); // CREATE_NO_WINDOW
        }
        let mut child = command.spawn().map_err(|_| LOST)?;
        #[cfg(windows)]
        let _job = win_job::KillOnCloseJob::attach(&child);
        let (Some(mut input), Some(output)) = (child.stdin.take(), child.stdout.take()) else {
            let _ = child.kill();
            let _ = child.wait();
            return Err(LOST);
        };
        let (sender, receiver): (_, Receiver<WorkerJob>) = mpsc::channel();
        let reader = thread::spawn(move || {
            let mut output = BufReader::new(output);
            for job in receiver {
                match job {
                    WorkerJob::Single { request, reply } => {
                        let mut line = String::new();
                        let ok = input
                            .write_all(request.as_bytes())
                            .and_then(|()| input.flush())
                            .is_ok()
                            && (&mut output).take(65536).read_line(&mut line).is_ok()
                            && line.ends_with('\n');
                        let _ = reply.send(ok.then_some(line));
                        if !ok {
                            break;
                        }
                    }
                    WorkerJob::Stream { request, events } => {
                        if input
                            .write_all(request.as_bytes())
                            .and_then(|()| input.flush())
                            .is_err()
                        {
                            let _ = events.send(StreamEvent::Error(LOST));
                            break;
                        }
                        loop {
                            let mut line = String::new();
                            let ok = (&mut output).take(65536).read_line(&mut line).is_ok()
                                && line.ends_with('\n');
                            if !ok {
                                let _ = events.send(StreamEvent::Error(LOST));
                                return;
                            }
                            let trimmed = line.trim_end_matches(['\r', '\n']);
                            if let Some(tok_str) = trimmed.strip_prefix("tok\t") {
                                if let Ok(id) = tok_str.parse::<u32>() {
                                    let _ = events.send(StreamEvent::Token(id));
                                } else {
                                    let _ = events.send(StreamEvent::Error((
                                        "502 Bad Gateway",
                                        "invalid streamed token ID",
                                    )));
                                    break;
                                }
                            } else if let Some(fin) = trimmed.strip_prefix("done\t") {
                                let reason = if fin == "length" { "length" } else { "stop" };
                                let _ = events.send(StreamEvent::Done(reason));
                                break;
                            } else if trimmed == "error\t2" {
                                let _ = events.send(StreamEvent::Error((
                                    "503 Service Unavailable",
                                    "model load failed; check available system memory and GPU memory",
                                )));
                                break;
                            } else if trimmed == "error\t3" {
                                let _ = events.send(StreamEvent::Error((
                                    "503 Service Unavailable",
                                    "CUDA inference failed during decoding",
                                )));
                                break;
                            } else {
                                let _ = events.send(StreamEvent::Error((
                                    "502 Bad Gateway",
                                    "unexpected streaming protocol response",
                                )));
                                break;
                            }
                        }
                    }
                }
            }
        });
        Ok(Self {
            model: model.into(),
            capacity,
            child,
            #[cfg(windows)]
            _job,
            requests: Some(sender),
            reader: Some(reader),
        })
    }

    pub fn live(&mut self) -> bool {
        matches!(self.child.try_wait(), Ok(None))
    }

    pub fn pid(&self) -> u32 {
        self.child.id()
    }

    pub fn exchange(&self, request: String, timeout: Duration) -> Result<String, InferenceError> {
        let (tx, rx) = mpsc::channel();
        self.requests
            .as_ref()
            .ok_or(LOST)?
            .send(WorkerJob::Single { request, reply: tx })
            .map_err(|_| LOST)?;
        let line = rx
            .recv_timeout(timeout)
            .map_err(|e| match e {
                mpsc::RecvTimeoutError::Timeout => {
                    ("504 Gateway Timeout", "resident engine timed out")
                }
                mpsc::RecvTimeoutError::Disconnected => LOST,
            })?
            .ok_or(LOST)?;
        match line.trim_end() {
            "error\t2" => Err((
                "503 Service Unavailable",
                "model load failed; check available system memory and GPU memory",
            )),
            "error\t3" => Err((
                "503 Service Unavailable",
                "CUDA inference failed during decoding",
            )),
            _ => Ok(line),
        }
    }

    /// Execute a live GPU Dynamic LoRA adapter command on the resident CUDA worker.
    // Public API kept for callers outside this binary; the HTTP bridge does not
    // route adapter control through it yet.
    #[allow(dead_code)]
    pub fn adapter_command(&self, subcmd: &str) -> Result<String, InferenceError> {
        let req = format!("adapter\t{subcmd}\n");
        self.exchange(req, Duration::from_secs(15))
    }

    /// True token-by-token streaming exchange: invokes `on_token(id)` immediately as each
    /// token is decoded on the GPU, returning `(finish_reason, total_tokens)`.
    #[allow(dead_code)]
    pub fn exchange_stream<F>(
        &self,
        request: String,
        timeout: Duration,
        mut on_token: F,
    ) -> Result<(&'static str, Vec<u32>), InferenceError>
    where
        F: FnMut(u32),
    {
        let (tx, rx) = mpsc::channel();
        let stream_req = if request.starts_with("stream\t") {
            request
        } else {
            format!("stream\t{request}")
        };
        self.requests
            .as_ref()
            .ok_or(LOST)?
            .send(WorkerJob::Stream {
                request: stream_req,
                events: tx,
            })
            .map_err(|_| LOST)?;

        let mut tokens = Vec::new();
        loop {
            match rx.recv_timeout(timeout) {
                Ok(StreamEvent::Token(id)) => {
                    tokens.push(id);
                    on_token(id);
                }
                Ok(StreamEvent::Done(reason)) => return Ok((reason, tokens)),
                Ok(StreamEvent::Error(err)) => return Err(err),
                Err(mpsc::RecvTimeoutError::Timeout) => {
                    return Err(("504 Gateway Timeout", "resident engine stream timed out"));
                }
                Err(mpsc::RecvTimeoutError::Disconnected) => return Err(LOST),
            }
        }
    }
}

impl Drop for ResidentEngine {
    fn drop(&mut self) {
        // Ask the CUDA worker to run Inkling2Engine::unload() + cudaDeviceReset() gracefully
        // before falling back to TerminateProcess/SIGKILL, preventing WDDM VRAM retention.
        if self.live() {
            let _ = self.exchange("quit\n".to_owned(), Duration::from_secs(3));
        }
        self.requests.take();
        let deadline = std::time::Instant::now() + Duration::from_secs(2);
        loop {
            match self.child.try_wait() {
                Ok(Some(_)) => break,
                Ok(None) if std::time::Instant::now() < deadline => {
                    thread::sleep(Duration::from_millis(50));
                }
                _ => {
                    let _ = self.child.kill();
                    let _ = self.child.wait();
                    break;
                }
            }
        }
        if let Some(reader) = self.reader.take() {
            let _ = reader.join();
        }
    }
}
