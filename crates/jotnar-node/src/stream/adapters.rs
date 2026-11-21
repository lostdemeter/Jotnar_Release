//! Frame envelope, source adapters, and sink adapters.

use std::fs;
use std::io::{Read, Write};
use std::net::{TcpListener, TcpStream};
use std::path::{Path, PathBuf};
use std::process::{Child, ChildStdout, Command, Stdio};
use std::time::Duration;

use serde::Serialize;
use serde_json::{json, Value as Json};

use crate::hud::{render_wall, WallHudInfo, WallTileInfo, HUD_BOTTOM, HUD_TOP};

use super::*;
pub struct Frame {
    pub index: u64,
    pub ts_ms: u64,
    pub width: usize,
    pub height: usize,
    pub channels: usize,
    pub data: Vec<u8>,
}

impl Frame {
    pub fn rgb(index: u64, width: usize, height: usize, data: Vec<u8>) -> Result<Self, String> {
        let expected = width
            .checked_mul(height)
            .and_then(|n| n.checked_mul(3))
            .ok_or("frame size overflows")?;
        if data.len() != expected {
            return Err(format!(
                "frame is {} bytes, expected {expected} for {width}x{height} RGB",
                data.len()
            ));
        }
        Ok(Self {
            index,
            ts_ms: now_ms(),
            width,
            height,
            channels: 3,
            data,
        })
    }

    pub fn sha256(&self) -> String {
        sha256_hex(&self.data)
    }
}

pub trait FrameSource {
    fn next_frame(&mut self, index: u64) -> Result<Option<Frame>, String>;
    fn describe(&self) -> Json;
}

/// Per-frame controller metadata handed to a sink.
///
/// This is reporting, not planning: it says what the controller measured, where
/// each tile ran, and why. A sink may render it (a HUD) or ignore it. The
/// default [`FrameSink::write_meta`] falls back to [`FrameSink::write`], so
/// frames-only and null sinks keep their byte-identical behavior.
#[derive(Clone, Debug, Serialize)]
pub struct FrameMeta {
    pub index: u64,
    pub work_ms: u64,
    pub budget_ms: u64,
    pub deadline_ok: bool,
    pub mode: String,
    pub p50_ms: u64,
    pub p95_ms: u64,
    pub p99_ms: u64,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub split: Option<SplitMeta>,
    pub failovers: u64,
    pub recoveries: u64,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub failed_targets: Vec<String>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub recovered_targets: Vec<String>,
    pub note: String,
    pub tiles: Vec<TileMeta>,
}

#[derive(Clone, Debug, Serialize)]
pub struct SplitMeta {
    pub left_cols: usize,
    pub right_cols: usize,
    pub left_share: f64,
}

impl SplitMeta {
    pub(crate) fn from_split(split: &ColumnSplit) -> Self {
        let total = (split.left_cols + split.right_cols).max(1);
        Self {
            left_cols: split.left_cols,
            right_cols: split.right_cols,
            left_share: split.left_cols as f64 / total as f64,
        }
    }
}

#[derive(Clone, Debug, Serialize)]
pub struct TileMeta {
    pub row: usize,
    pub col: usize,
    pub target: String,
    pub addr: String,
    pub planned_target: String,
    pub cols: usize,
    pub latency_ms: u64,
    pub worker_ms: Option<u64>,
    pub submit_call_ms: u64,
    pub status_ms: u64,
    pub result_ms: u64,
    pub attempts: u32,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub failover_from: Option<String>,
    pub job_id: String,
    pub ok: bool,
}

pub trait FrameSink {
    fn write(&mut self, frame: &Frame) -> Result<(), String>;

    /// Write a frame together with its controller metadata. Sinks that do not
    /// care about the metadata keep the default, which is exactly `write`.
    fn write_meta(&mut self, frame: &Frame, meta: &FrameMeta) -> Result<(), String> {
        let _ = meta;
        self.write(frame)
    }

    fn describe(&self) -> Json;
}

pub struct FrameDirSource {
    files: Vec<PathBuf>,
    width: usize,
    height: usize,
    next: usize,
}

impl FrameDirSource {
    pub fn new(dir: &Path, width: usize, height: usize) -> Result<Self, String> {
        let entries =
            fs::read_dir(dir).map_err(|e| format!("read frame dir {}: {e}", dir.display()))?;
        let mut files = Vec::new();
        for entry in entries {
            let path = entry
                .map_err(|e| format!("read frame dir {}: {e}", dir.display()))?
                .path();
            if path.extension().and_then(|x| x.to_str()) == Some("rgb") {
                files.push(path);
            }
        }
        files.sort();
        if files.is_empty() {
            return Err(format!("frame dir {} has no .rgb frames", dir.display()));
        }
        let expected = width * height * 3;
        for file in &files {
            let len = fs::metadata(file)
                .map_err(|e| format!("stat {}: {e}", file.display()))?
                .len() as usize;
            if len != expected {
                return Err(format!(
                    "frame {} is {len} bytes, expected {expected}",
                    file.display()
                ));
            }
        }
        Ok(Self {
            files,
            width,
            height,
            next: 0,
        })
    }
}

impl FrameSource for FrameDirSource {
    fn next_frame(&mut self, index: u64) -> Result<Option<Frame>, String> {
        let Some(path) = self.files.get(self.next) else {
            return Ok(None);
        };
        self.next += 1;
        let data = fs::read(path).map_err(|e| format!("read {}: {e}", path.display()))?;
        Frame::rgb(index, self.width, self.height, data).map(Some)
    }

    fn describe(&self) -> Json {
        json!({"kind": "frames", "files": self.files.len(), "width": self.width, "height": self.height})
    }
}

pub struct CameraSource {
    child: Child,
    stdout: ChildStdout,
    width: usize,
    height: usize,
    device: String,
}

impl CameraSource {
    pub fn new(
        device: &str,
        width: usize,
        height: usize,
        fps: u32,
        capture_width: usize,
        capture_height: usize,
        capture_fps: u32,
    ) -> Result<Self, String> {
        let filter = format!("fps={fps},scale={width}:{height}");
        let mut child = Command::new("ffmpeg")
            .args([
                "-hide_banner",
                "-loglevel",
                "error",
                "-f",
                "v4l2",
                "-input_format",
                "mjpeg",
                "-video_size",
                &format!("{capture_width}x{capture_height}"),
                "-framerate",
                &capture_fps.to_string(),
                "-i",
                device,
                "-vf",
                &filter,
                "-pix_fmt",
                "rgb24",
                "-f",
                "rawvideo",
                "-",
            ])
            .stdin(Stdio::null())
            .stdout(Stdio::piped())
            .stderr(Stdio::null())
            .spawn()
            .map_err(|e| format!("spawn ffmpeg camera source: {e}"))?;
        let stdout = child.stdout.take().ok_or("camera source has no stdout")?;
        Ok(Self {
            child,
            stdout,
            width,
            height,
            device: device.to_string(),
        })
    }
}

impl FrameSource for CameraSource {
    fn next_frame(&mut self, index: u64) -> Result<Option<Frame>, String> {
        let len = self.width * self.height * 3;
        let mut data = vec![0u8; len];
        match self.stdout.read_exact(&mut data) {
            Ok(()) => Frame::rgb(index, self.width, self.height, data).map(Some),
            Err(e) if e.kind() == std::io::ErrorKind::UnexpectedEof => Ok(None),
            Err(e) => Err(format!("read camera frame: {e}")),
        }
    }

    fn describe(&self) -> Json {
        json!({"kind": "camera", "device": self.device, "width": self.width, "height": self.height})
    }
}

impl Drop for CameraSource {
    fn drop(&mut self) {
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}

pub struct FrameDirSink {
    dir: PathBuf,
    width: usize,
    height: usize,
    index: u64,
    hud: bool,
    fps: u32,
}

impl FrameDirSink {
    pub fn new(dir: &Path, width: usize, height: usize) -> Result<Self, String> {
        fs::create_dir_all(dir).map_err(|e| format!("create {}: {e}", dir.display()))?;
        Ok(Self {
            dir: dir.to_path_buf(),
            width,
            height,
            index: 0,
            hud: false,
            fps: 15,
        })
    }

    /// Render the wall HUD into the written frames. The default frames sink
    /// stays byte-for-byte raw; this is the headless equivalent of the TCP
    /// viewer HUD.
    pub fn with_hud(mut self, fps: u32) -> Self {
        self.hud = true;
        self.fps = fps.max(1);
        self
    }
}

impl FrameSink for FrameDirSink {
    fn write(&mut self, frame: &Frame) -> Result<(), String> {
        if frame.width != self.width || frame.height != self.height {
            return Err(format!(
                "sink is {}x{}, frame is {}x{}",
                self.width, self.height, frame.width, frame.height
            ));
        }
        let path = self.dir.join(format!("frame_{:06}.rgb", self.index));
        self.index += 1;
        fs::write(&path, &frame.data).map_err(|e| format!("write {}: {e}", path.display()))
    }

    fn write_meta(&mut self, frame: &Frame, meta: &FrameMeta) -> Result<(), String> {
        if !self.hud {
            return self.write(frame);
        }
        if frame.width != self.width || frame.height != self.height {
            return Err(format!(
                "sink is {}x{}, frame is {}x{}",
                self.width, self.height, frame.width, frame.height
            ));
        }
        let info = WallHudInfo {
            frame: meta.index,
            fps: self.fps,
            work_ms: meta.work_ms,
            budget_ms: meta.budget_ms,
            p50: meta.p50_ms,
            p95: meta.p95_ms,
            p99: meta.p99_ms,
            tiles: meta
                .tiles
                .iter()
                .map(|tile| WallTileInfo {
                    row: tile.row,
                    col: tile.col,
                    target: tile.target.clone(),
                    cols: tile.cols,
                    ms: tile
                        .worker_ms
                        .filter(|ms| *ms > 0)
                        .unwrap_or(tile.latency_ms),
                    attempts: tile.attempts,
                    failover_from: tile.failover_from.clone(),
                })
                .collect(),
            note: meta.note.clone(),
        };
        let body = render_wall(&frame.data, frame.width, frame.height, &info)?;
        let path = self.dir.join(format!("frame_{:06}.rgb", self.index));
        self.index += 1;
        fs::write(&path, body).map_err(|e| format!("write {}: {e}", path.display()))
    }

    fn describe(&self) -> Json {
        json!({"kind": "frames", "dir": self.dir.display().to_string(), "width": self.width, "height": self.height, "hud": self.hud})
    }
}

pub struct NullSink;

impl FrameSink for NullSink {
    fn write(&mut self, _frame: &Frame) -> Result<(), String> {
        Ok(())
    }

    fn describe(&self) -> Json {
        json!({"kind": "null"})
    }
}

pub struct TcpFrameSink {
    listener: TcpListener,
    stream: Option<TcpStream>,
    width: usize,
    height: usize,
    addr: String,
    hud: bool,
    fps: u32,
}

impl TcpFrameSink {
    pub fn new(
        addr: &str,
        width: usize,
        height: usize,
        hud: bool,
        fps: u32,
    ) -> Result<Self, String> {
        let listener = TcpListener::bind(addr).map_err(|e| format!("bind viewer {addr}: {e}"))?;
        listener
            .set_nonblocking(true)
            .map_err(|e| format!("set viewer nonblocking: {e}"))?;
        Ok(Self {
            listener,
            stream: None,
            width,
            height,
            addr: addr.to_string(),
            hud,
            fps,
        })
    }

    fn send(&mut self, header: &Json, body: &[u8]) -> Result<(), String> {
        if self.stream.is_none() {
            match self.listener.accept() {
                Ok((stream, _)) => {
                    let _ = stream.set_nodelay(true);
                    let _ = stream.set_write_timeout(Some(Duration::from_millis(500)));
                    self.stream = Some(stream);
                }
                Err(e) if e.kind() == std::io::ErrorKind::WouldBlock => return Ok(()),
                Err(e) => return Err(format!("accept viewer: {e}")),
            }
        }
        let header = serde_json::to_vec(header).map_err(|e| e.to_string())?;
        let ok = self
            .stream
            .as_mut()
            .map(|stream| {
                stream
                    .write_all(&(header.len() as u32).to_be_bytes())
                    .is_ok()
                    && stream.write_all(&header).is_ok()
                    && stream.write_all(body).is_ok()
            })
            .unwrap_or(false);
        if !ok {
            self.stream = None;
        }
        Ok(())
    }
}

impl FrameSink for TcpFrameSink {
    fn write(&mut self, frame: &Frame) -> Result<(), String> {
        let header = json!({
            "v": 1,
            "width": self.width,
            "height": self.height,
            "frame": frame.index,
            "total_ms": 0,
            "mode": "wall",
        });
        self.send(&header, &frame.data)
    }

    fn write_meta(&mut self, frame: &Frame, meta: &FrameMeta) -> Result<(), String> {
        if !self.hud {
            return self.write(frame);
        }
        let info = WallHudInfo {
            frame: meta.index,
            fps: self.fps,
            work_ms: meta.work_ms,
            budget_ms: meta.budget_ms,
            p50: meta.p50_ms,
            p95: meta.p95_ms,
            p99: meta.p99_ms,
            tiles: meta
                .tiles
                .iter()
                .map(|tile| WallTileInfo {
                    row: tile.row,
                    col: tile.col,
                    target: tile.target.clone(),
                    cols: tile.cols,
                    ms: tile
                        .worker_ms
                        .filter(|ms| *ms > 0)
                        .unwrap_or(tile.latency_ms),
                    attempts: tile.attempts,
                    failover_from: tile.failover_from.clone(),
                })
                .collect(),
            note: meta.note.clone(),
        };
        let body = render_wall(&frame.data, frame.width, frame.height, &info)?;
        let header = json!({
            "v": 1,
            "width": frame.width,
            "height": frame.height + HUD_TOP + HUD_BOTTOM,
            "frame": frame.index,
            "total_ms": meta.work_ms,
            "mode": meta.mode,
            "split": meta.split,
            "failovers": meta.failovers,
            "recoveries": meta.recoveries,
            "note": meta.note,
        });
        self.send(&header, &body)
    }

    fn describe(&self) -> Json {
        json!({"kind": "tcp", "listen": self.addr, "width": self.width, "height": self.height, "hud": self.hud})
    }
}
