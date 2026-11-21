//! Stream descriptor types, serde defaults, and validation.

use std::collections::BTreeMap;
use std::fs;
use std::path::{Path, PathBuf};
use std::time::{SystemTime, UNIX_EPOCH};

use serde::{Deserialize, Serialize};

use super::geometry::sha256_hex;

pub const STREAM_SCHEMA: &str = "jotnar.stream/1";
pub const STREAM_RECEIPT_SCHEMA: &str = "jotnar.stream.receipt/1";

pub(crate) fn now_ms() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_millis() as u64)
        .unwrap_or(0)
}

fn three() -> usize {
    3
}

fn two() -> usize {
    2
}

fn one() -> usize {
    1
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct StreamClock {
    pub fps: u32,
    pub deadline_ms: u64,
    #[serde(default = "one_u32")]
    pub max_in_flight: u32,
}

fn one_u32() -> u32 {
    1
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct StreamSourceSpec {
    pub kind: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub dir: Option<PathBuf>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub device: Option<String>,
    pub width: usize,
    pub height: usize,
    #[serde(default = "three")]
    pub channels: usize,
    #[serde(default = "rgb24")]
    pub format: String,
    /// Camera capture size before the stream downscale.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub capture_width: Option<usize>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub capture_height: Option<usize>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub capture_fps: Option<u32>,
}

fn rgb24() -> String {
    "rgb24".to_string()
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct StreamStageSpec {
    pub listing: PathBuf,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub descriptor: Option<PathBuf>,
    #[serde(default)]
    pub targets: Vec<String>,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct TileSpec {
    #[serde(default = "two")]
    pub rows: usize,
    #[serde(default = "two")]
    pub cols: usize,
    /// Pixels of overlap on each side of a tile before the 2x upscale.
    #[serde(default = "one")]
    pub halo: usize,
    /// Display/export bezel between tiles. 0 keeps the composite seamless.
    #[serde(default)]
    pub bezel: usize,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct ColumnSplit {
    pub left_cols: usize,
    pub right_cols: usize,
    #[serde(default = "one")]
    pub overlap: usize,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct StreamSinkSpec {
    pub kind: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub dir: Option<PathBuf>,
    /// Address for a TCP frame sink (the existing SDL viewer protocol).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub listen: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub title: Option<String>,
    /// Render the controller metadata as a wall HUD in the TCP viewer frame.
    #[serde(default)]
    pub hud: bool,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct ReceiptSpec {
    #[serde(default = "every_frame")]
    pub kind: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub dir: Option<PathBuf>,
}

fn every_frame() -> String {
    "every-frame".to_string()
}

/// Controller-side split calibration policy for a `merge=columns` stream.
///
/// The controller probes both column sides on the first real source frame,
/// chooses a split from the measured times, warms it, and (optionally) does one
/// rebalance pass. The executor never sees this policy: it only runs the tiles
/// the controller submits.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct CalibrationSpec {
    /// Probe iterations per measurement point.
    #[serde(default = "seven_u32")]
    pub probe_iters: u32,
    /// Smallest number of columns either side may receive.
    #[serde(default = "thirty_two")]
    pub min_cols: usize,
    /// Largest number of columns either side may receive.
    #[serde(default = "two_eighty_eight")]
    pub max_cols: usize,
    /// Measure the chosen split and adjust once if the normalized balance
    /// differs by at least four columns.
    #[serde(default = "default_true")]
    pub rebalance: bool,
}

fn seven_u32() -> u32 {
    7
}

fn thirty_two() -> usize {
    32
}

fn two_eighty_eight() -> usize {
    288
}

fn default_true() -> bool {
    true
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct StreamDescriptor {
    pub schema: String,
    pub name: String,
    pub clock: StreamClock,
    pub source: StreamSourceSpec,
    pub stage: StreamStageSpec,
    /// Tile grid. Omit it to derive rows/cols from the stage `partitionable`
    /// claim and the placement slots.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tiles: Option<TileSpec>,
    /// Optional 1D column split for the DOOM shape. Requires merge="columns".
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub split: Option<ColumnSplit>,
    /// Optional controller-side split calibration. Requires a column split.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub calibration: Option<CalibrationSpec>,
    pub sink: StreamSinkSpec,
    #[serde(default = "tile_grid")]
    pub merge: String,
    /// Optional target weights for tile placement, e.g. {"cuda":1,"hip":3}.
    /// Empty means equal round-robin.
    #[serde(default)]
    pub placement: BTreeMap<String, u32>,
    #[serde(default = "drop_oldest")]
    pub backpressure: String,
    #[serde(default = "exact")]
    pub determinism: String,
    #[serde(default)]
    pub receipt: Option<ReceiptSpec>,
}

fn tile_grid() -> String {
    "tile-grid".to_string()
}

fn drop_oldest() -> String {
    "drop-oldest".to_string()
}

fn exact() -> String {
    "exact".to_string()
}

impl StreamDescriptor {
    pub fn load(path: &Path) -> Result<(Self, String), String> {
        let bytes = fs::read(path)
            .map_err(|e| format!("read stream descriptor {}: {e}", path.display()))?;
        let descriptor: Self = serde_json::from_slice(&bytes)
            .map_err(|e| format!("parse stream descriptor {}: {e}", path.display()))?;
        descriptor.validate()?;
        Ok((descriptor, sha256_hex(&bytes)))
    }

    pub fn validate(&self) -> Result<(), String> {
        if self.schema != STREAM_SCHEMA {
            return Err(format!(
                "stream schema {:?} != {STREAM_SCHEMA:?}",
                self.schema
            ));
        }
        if self.name.trim().is_empty() {
            return Err("stream needs a name".to_string());
        }
        if self.clock.fps == 0 || self.clock.deadline_ms == 0 {
            return Err("stream clock needs fps > 0 and deadline_ms > 0".to_string());
        }
        let expected = self.clock.deadline_ms;
        let derived = (1000 / self.clock.fps) as u64;
        if expected > derived {
            return Err(format!(
                "stream deadline {} ms exceeds one frame at {} fps ({} ms)",
                expected, self.clock.fps, derived
            ));
        }
        if self.source.width == 0 || self.source.height == 0 || self.source.channels != 3 {
            return Err("stream source needs width/height and 3 channels".to_string());
        }
        if self.source.format != "rgb24" {
            return Err(format!(
                "stream source format {:?} is not supported; use rgb24",
                self.source.format
            ));
        }
        match self.source.kind.as_str() {
            "frames" => {
                if self.source.dir.is_none() {
                    return Err("frames source needs dir".to_string());
                }
            }
            "camera" => {
                if self.source.device.is_none() {
                    return Err("camera source needs device".to_string());
                }
            }
            // Supplied by the caller (the DOOM RV32 source adapter); the
            // built-in source builder rejects it.
            "doom" => {}
            other => return Err(format!("unknown source kind {other:?}")),
        }
        match &self.tiles {
            Some(tiles) => {
                if tiles.rows == 0 || tiles.cols == 0 {
                    return Err("tile grid needs rows and cols > 0".to_string());
                }
                if self.source.width % tiles.cols != 0 || self.source.height % tiles.rows != 0 {
                    return Err(format!(
                        "source {}x{} is not divisible into {}x{} tiles",
                        self.source.width, self.source.height, tiles.cols, tiles.rows
                    ));
                }
                if tiles.bezel > 0 && self.merge != "tile-grid" {
                    return Err("bezel is only supported for tile-grid".to_string());
                }
            }
            None => {
                if self.merge != "tile-grid" {
                    return Err(
                        "tiles omitted; only tile-grid can derive a grid from the stage claim"
                            .to_string(),
                    );
                }
                if self.split.is_some() {
                    return Err(
                        "tiles omitted for a column split; declare tiles or use the split path"
                            .to_string(),
                    );
                }
                if self.stage.descriptor.is_none() {
                    return Err(
                        "tiles omitted but the stage has no descriptor claim to derive from"
                            .to_string(),
                    );
                }
            }
        }
        if let Some(split) = &self.split {
            if self.merge != "columns" {
                return Err("a column split requires merge=columns".to_string());
            }
            if split.overlap != 1 {
                return Err("column split overlap must be 1 in this slice".to_string());
            }
            if split.left_cols == 0 || split.right_cols == 0 {
                return Err("column split needs positive left/right widths".to_string());
            }
            if split.left_cols + split.right_cols != self.source.width {
                return Err(format!(
                    "column split {} + {} != source width {}",
                    split.left_cols, split.right_cols, self.source.width
                ));
            }
        }
        if let Some(calibration) = &self.calibration {
            if self.split.is_none() || self.merge != "columns" {
                return Err("calibration requires a column split with merge=columns".to_string());
            }
            if calibration.probe_iters == 0 {
                return Err("calibration probe_iters must be > 0".to_string());
            }
            if calibration.min_cols == 0
                || calibration.max_cols < calibration.min_cols
                || calibration.max_cols >= self.source.width
            {
                return Err(format!(
                    "calibration bounds {}..={} are invalid for source width {}",
                    calibration.min_cols, calibration.max_cols, self.source.width
                ));
            }
        }
        if self.stage.targets.is_empty() {
            return Err("stream stage needs at least one target".to_string());
        }
        for (target, weight) in &self.placement {
            if !self.stage.targets.iter().any(|t| t == target) {
                return Err(format!(
                    "placement names target {target:?}, which is not in the stage targets"
                ));
            }
            if *weight == 0 {
                return Err(format!("placement weight for {target:?} must be > 0"));
            }
        }
        match self.sink.kind.as_str() {
            "frames" => {
                if self.sink.dir.is_none() {
                    return Err("frames sink needs dir".to_string());
                }
            }
            "tcp" => {
                if self.sink.listen.is_none() {
                    return Err("tcp sink needs listen".to_string());
                }
            }
            "null" => {}
            other => return Err(format!("unknown sink kind {other:?}")),
        }
        Ok(())
    }

    pub fn frame_budget_ms(&self) -> u64 {
        self.clock.deadline_ms
    }
}
