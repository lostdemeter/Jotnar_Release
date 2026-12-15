//! Serve-mode sessions for compiled listings with `CONFIG serve_inputs`.
//!
//! The compiled host keeps its weight bindings and device buffers alive across
//! frames; the runner writes one raw frame per request and reads the declared
//! serve outputs. Weights are passed to the process as paths at start, so a
//! multi-GB checkpoint is never copied through a job payload.

use std::io::{Read, Write};
use std::path::PathBuf;
use std::process::{Child, ChildStderr, ChildStdin, ChildStdout, Command, Stdio};
use std::sync::Mutex;
use std::time::{Duration, Instant};

pub struct ServeSpec {
    pub exe: PathBuf,
    /// One path per artifact input, in listing order.
    pub argv: Vec<PathBuf>,
    pub frame_bytes: usize,
    pub out_bytes: usize,
}

/// A live session plus its immutable weight-arena estimate, so admission and
/// health can read the budget without waiting for a frame in flight.
pub struct SessionSlot {
    pub session: Mutex<ServeSession>,
    pub arena_bytes: u64,
}

pub struct ServeSession {
    child: Child,
    stdin: Option<ChildStdin>,
    stdout: ChildStdout,
    stderr: ChildStderr,
    _dir: tempfile::TempDir,
    spec: ServeSpec,
    pub last_used: Instant,
}

impl ServeSession {
    pub fn start(spec: ServeSpec, dir: tempfile::TempDir) -> Result<Self, String> {
        let mut child = Command::new(&spec.exe)
            .arg("--serve")
            .args(&spec.argv)
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .spawn()
            .map_err(|e| format!("spawn serve worker {}: {e}", spec.exe.display()))?;
        let stdin = child.stdin.take().ok_or("serve worker has no stdin")?;
        let stdout = child.stdout.take().ok_or("serve worker has no stdout")?;
        let stderr = child.stderr.take().ok_or("serve worker has no stderr")?;
        Ok(Self {
            child,
            stdin: Some(stdin),
            stdout,
            stderr,
            _dir: dir,
            spec,
            last_used: Instant::now(),
        })
    }

    pub fn frame_bytes(&self) -> usize {
        self.spec.frame_bytes
    }

    pub fn out_bytes(&self) -> usize {
        self.spec.out_bytes
    }

    /// Exchange one frame. The session stays alive on success; on failure the
    /// child is killed and the caller should drop the session.
    pub fn frame(&mut self, input: &[u8]) -> Result<(Vec<u8>, u128), String> {
        if input.len() != self.spec.frame_bytes {
            return Err(format!(
                "session frame is {} bytes, expected {}",
                input.len(),
                self.spec.frame_bytes
            ));
        }
        let t0 = Instant::now();
        let stdin = self.stdin.as_mut().ok_or("session is closed")?;
        stdin
            .write_all(input)
            .map_err(|e| format!("serve frame write: {e}"))?;
        stdin
            .flush()
            .map_err(|e| format!("serve frame flush: {e}"))?;
        let mut out = vec![0u8; self.spec.out_bytes];
        match self.stdout.read_exact(&mut out) {
            Ok(()) => Ok((out, t0.elapsed().as_millis())),
            Err(e) => {
                let _ = self.child.kill();
                let mut err = String::new();
                let _ = self.stderr.read_to_string(&mut err);
                Err(format!("serve frame read: {e}: {}", err.trim()))
            }
        }
    }

    /// Close stdin (the serve loop exits on EOF), then reap with a short grace.
    pub fn close(&mut self) -> u128 {
        self.stdin.take();
        let t0 = Instant::now();
        loop {
            match self.child.try_wait() {
                Ok(Some(_)) => break,
                Ok(None) if t0.elapsed() < Duration::from_secs(2) => {
                    std::thread::sleep(Duration::from_millis(20));
                }
                Ok(None) | Err(_) => {
                    let _ = self.child.kill();
                    let _ = self.child.wait();
                    break;
                }
            }
        }
        t0.elapsed().as_millis()
    }
}

impl Drop for ServeSession {
    fn drop(&mut self) {
        let _ = self.close();
    }
}
