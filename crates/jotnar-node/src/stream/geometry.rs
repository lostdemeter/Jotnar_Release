//! Tiles, column splits, composite, partition claims, and grid derivation.

use std::fs;
use std::path::Path;

use serde_json::{json, Value as Json};
use sha2::{Digest, Sha256};

use super::run::TileResult;

use super::*;
pub fn sha256_hex(bytes: &[u8]) -> String {
    let mut hash = Sha256::new();
    hash.update(bytes);
    format!("{:x}", hash.finalize())
}

#[derive(Clone, Debug)]
pub struct TileInput {
    pub row: usize,
    pub col: usize,
    /// Padded input dimensions, including halo on both sides.
    pub width: usize,
    pub height: usize,
    pub data: Vec<u8>,
}

impl TileInput {
    pub fn output_width(&self) -> usize {
        self.width * 2
    }

    pub fn output_height(&self) -> usize {
        self.height * 2
    }
}

pub fn tile_frame(frame: &Frame, spec: &TileSpec) -> Result<Vec<TileInput>, String> {
    if frame.width % spec.cols != 0 || frame.height % spec.rows != 0 {
        return Err(format!(
            "frame {}x{} is not divisible into {}x{} tiles",
            frame.width, frame.height, spec.cols, spec.rows
        ));
    }
    let base_w = frame.width / spec.cols;
    let base_h = frame.height / spec.rows;
    let halo = spec.halo;
    let tile_w = base_w + halo * 2;
    let tile_h = base_h + halo * 2;
    let mut tiles = Vec::with_capacity(spec.rows * spec.cols);
    for row in 0..spec.rows {
        for col in 0..spec.cols {
            let mut data = Vec::with_capacity(tile_w * tile_h * 3);
            let x0 = (col * base_w) as isize;
            let y0 = (row * base_h) as isize;
            for y in 0..tile_h {
                let sy =
                    (y0 + y as isize - halo as isize).clamp(0, frame.height as isize - 1) as usize;
                for x in 0..tile_w {
                    let sx = (x0 + x as isize - halo as isize).clamp(0, frame.width as isize - 1)
                        as usize;
                    let base = (sy * frame.width + sx) * 3;
                    data.extend_from_slice(&frame.data[base..base + 3]);
                }
            }
            tiles.push(TileInput {
                row,
                col,
                width: tile_w,
                height: tile_h,
                data,
            });
        }
    }
    Ok(tiles)
}

pub fn column_tiles(frame: &Frame, split: &ColumnSplit) -> Result<Vec<TileInput>, String> {
    let left_w = split.left_cols + split.overlap;
    let right_w = split.right_cols + split.overlap;
    if left_w > frame.width || right_w > frame.width {
        return Err("column windows exceed frame width".to_string());
    }
    let mut tiles = Vec::with_capacity(2);
    for (col, x0, w) in [
        (0usize, 0usize, left_w),
        (1usize, frame.width - right_w, right_w),
    ] {
        let mut data = Vec::with_capacity(w * frame.height * 3);
        for y in 0..frame.height {
            let start = (y * frame.width + x0) * 3;
            data.extend_from_slice(&frame.data[start..start + w * 3]);
        }
        tiles.push(TileInput {
            row: 0,
            col,
            width: w,
            height: frame.height,
            data,
        });
    }
    Ok(tiles)
}

pub(crate) fn stitch_columns(
    split: &ColumnSplit,
    results: &[TileResult],
) -> Result<Vec<u8>, String> {
    let left = results
        .iter()
        .find(|r| r.col == 0)
        .ok_or("column stream has no left tile")?;
    let right = results
        .iter()
        .find(|r| r.col == 1)
        .ok_or("column stream has no right tile")?;
    let split = crate::doom_pipeline::Split::new(split.left_cols, split.right_cols)?;
    split.stitch(&left.data, &right.data)
}

pub(crate) fn composite(
    frame_width: usize,
    frame_height: usize,
    spec: &TileSpec,
    results: &[TileResult],
) -> Result<Vec<u8>, String> {
    let base_w = frame_width / spec.cols;
    let base_h = frame_height / spec.rows;
    let out_w = base_w * 2;
    let out_h = base_h * 2;
    let halo_out = spec.halo * 2;
    let tile_w = out_w + halo_out * 2;
    let mut canvas = vec![0u8; out_w * spec.cols * out_h * spec.rows * 3];
    for result in results {
        let expected = tile_w * (out_h + halo_out * 2) * 3;
        if result.data.len() != expected {
            return Err(format!(
                "tile body is {} bytes, expected {expected}",
                result.data.len()
            ));
        }
        for y in 0..out_h {
            for x in 0..out_w {
                for c in 0..3 {
                    let src = ((y + halo_out) * tile_w + (x + halo_out)) * 3 + c;
                    let dst_x = result.col * out_w + x;
                    let dst_y = result.row * out_h + y;
                    canvas[(dst_y * out_w * spec.cols + dst_x) * 3 + c] = result.data[src];
                }
            }
        }
    }
    Ok(canvas)
}

pub struct StreamSummary {
    pub frames: u64,
    pub budget_ms: u64,
    pub p50: u64,
    pub p95: u64,
    pub p99: u64,
    pub max: u64,
    pub over_budget: u64,
    pub matches: Option<u64>,
    pub mismatches: Option<u64>,
}

#[derive(Clone, Copy, Debug)]
struct AxisClaim {
    min: usize,
    max: usize,
    overlap: usize,
}

fn axis_claim(claim: &Json, name: &str) -> Result<Option<AxisClaim>, String> {
    let Some(axes) = claim.get("axes").and_then(|x| x.as_array()) else {
        return Ok(None);
    };
    for axis in axes {
        if axis.get("axis").and_then(|x| x.as_str()) != Some(name) {
            continue;
        }
        let min = axis
            .get("min")
            .and_then(|x| x.as_u64())
            .ok_or_else(|| format!("partition axis {name} needs min"))? as usize;
        let max = axis
            .get("max")
            .and_then(|x| x.as_u64())
            .ok_or_else(|| format!("partition axis {name} needs max"))? as usize;
        let overlap = axis.get("overlap").and_then(|x| x.as_u64()).unwrap_or(0) as usize;
        if min == 0 || max < min {
            return Err(format!(
                "partition axis {name} has invalid bounds {min}..={max}"
            ));
        }
        return Ok(Some(AxisClaim { min, max, overlap }));
    }
    Ok(None)
}

/// A grid derived from the compiler's partition claim and the controller's
/// placement slots.
pub(crate) struct DerivedGrid {
    pub(crate) tiles: TileSpec,
    pub(crate) slots: usize,
    pub(crate) reason: String,
}

/// Derive rows/cols from the claim and the number of placement slots.
///
/// The claim bounds which tile sizes are legal; it does not say how many tiles
/// to use. The controller's placement slots decide the count. A factorization
/// is legal only when it divides the source and both tile dimensions fit the
/// claim. The tile aspect ratio closest to the source wins (ties: wider tiles).
pub(crate) fn derive_tile_grid(
    partitionable: &Json,
    source_w: usize,
    source_h: usize,
    slots: usize,
) -> Result<DerivedGrid, String> {
    if slots == 0 {
        return Err("cannot derive a grid: no placement slots".to_string());
    }
    if partitionable.is_null() {
        return Err(
            "cannot derive a grid: the stage descriptor has no partitionable claim".to_string(),
        );
    }
    let rows_claim = axis_claim(partitionable, "rows")?;
    let cols_claim = axis_claim(partitionable, "columns")?;
    if rows_claim.is_none() && cols_claim.is_none() {
        return Err("cannot derive a grid: the claim has no rows or columns axis".to_string());
    }
    let source_aspect = source_w as f64 / source_h as f64;
    let mut best: Option<(f64, usize, usize, usize, usize)> = None;
    for rows in 1..=slots {
        if slots % rows != 0 {
            continue;
        }
        let cols = slots / rows;
        if source_h % rows != 0 || source_w % cols != 0 {
            continue;
        }
        let tile_h = source_h / rows;
        let tile_w = source_w / cols;
        if let Some(claim) = rows_claim {
            if tile_h < claim.min || tile_h > claim.max {
                continue;
            }
        } else if rows != 1 {
            continue;
        }
        if let Some(claim) = cols_claim {
            if tile_w < claim.min || tile_w > claim.max {
                continue;
            }
        } else if cols != 1 {
            continue;
        }
        let aspect = tile_w as f64 / tile_h as f64;
        let score = (aspect.ln() - source_aspect.ln()).abs();
        let better = match best {
            None => true,
            Some((best_score, _, best_cols, _, _)) => {
                score < best_score - 1e-9
                    || ((score - best_score).abs() <= 1e-9 && cols > best_cols)
            }
        };
        if better {
            best = Some((score, rows, cols, tile_h, tile_w));
        }
    }
    let Some((_, rows, cols, tile_h, tile_w)) = best else {
        let describe = |claim: Option<AxisClaim>| match claim {
            Some(claim) => format!("{}..={} overlap {}", claim.min, claim.max, claim.overlap),
            None => "absent".to_string(),
        };
        return Err(format!(
            "cannot derive a grid: {slots} placement slot(s), source {source_w}x{source_h}, \
             rows {}, columns {}; no rows*cols={slots} factorization both divides the source \
             and fits the claim",
            describe(rows_claim),
            describe(cols_claim)
        ));
    };
    let halo = rows_claim
        .map(|claim| claim.overlap)
        .unwrap_or(0)
        .max(cols_claim.map(|claim| claim.overlap).unwrap_or(0));
    let aspect = tile_w as f64 / tile_h as f64;
    Ok(DerivedGrid {
        tiles: TileSpec {
            rows,
            cols,
            halo,
            bezel: 0,
        },
        slots,
        reason: format!(
            "{slots} placement slot(s); chose {rows}x{cols} tiles of {tile_w}x{tile_h} \
             (aspect {aspect:.3} vs source {source_aspect:.3}); halo {halo} from claim overlap"
        ),
    })
}

pub(crate) fn validate_partition_claim(
    claim: &Json,
    descriptor: &StreamDescriptor,
    tiles: &TileSpec,
) -> Result<(), String> {
    if claim.is_null() {
        return Ok(());
    }
    let axes = claim
        .get("axes")
        .and_then(|x| x.as_array())
        .ok_or("stage descriptor partitionable needs axes[]")?;
    if let Some(split) = &descriptor.split {
        for axis in axes {
            let name = axis
                .get("axis")
                .and_then(|x| x.as_str())
                .ok_or("partition axis needs a name")?;
            let min = axis
                .get("min")
                .and_then(|x| x.as_u64())
                .ok_or("partition axis needs min")?;
            let max = axis
                .get("max")
                .and_then(|x| x.as_u64())
                .ok_or("partition axis needs max")?;
            let overlap = axis.get("overlap").and_then(|x| x.as_u64()).unwrap_or(0);
            let values: &[usize] = match name {
                "rows" => &[descriptor.source.height],
                "columns" => &[split.left_cols, split.right_cols],
                _ => continue,
            };
            for value in values {
                if (*value as u64) < min || (*value as u64) > max {
                    return Err(format!(
                        "partition {name} size {value} is outside the compiler claim {min}..={max}"
                    ));
                }
            }
            if (split.overlap as u64) < overlap {
                return Err(format!(
                    "partition {name} needs overlap {overlap}, but the split overlap is {}",
                    split.overlap
                ));
            }
        }
        return Ok(());
    }
    for axis in axes {
        let name = axis
            .get("axis")
            .and_then(|x| x.as_str())
            .ok_or("partition axis needs a name")?;
        let min = axis
            .get("min")
            .and_then(|x| x.as_u64())
            .ok_or("partition axis needs min")?;
        let max = axis
            .get("max")
            .and_then(|x| x.as_u64())
            .ok_or("partition axis needs max")?;
        let overlap = axis.get("overlap").and_then(|x| x.as_u64()).unwrap_or(0);
        let base = match name {
            "rows" => descriptor.source.height / tiles.rows,
            "columns" => descriptor.source.width / tiles.cols,
            _ => continue,
        } as u64;
        if base < min || base > max {
            return Err(format!(
                "partition {name} size {base} is outside the compiler claim {min}..={max}"
            ));
        }
        if (tiles.halo as u64) < overlap {
            return Err(format!(
                "partition {name} needs overlap {overlap}, but the tile halo is {}",
                tiles.halo
            ));
        }
    }
    Ok(())
}

pub(crate) struct StageClaim {
    pub(crate) summary: Json,
    pub(crate) partitionable: Json,
}

pub(crate) fn load_stage_claim(
    path: &Path,
    listing_sha256: &str,
    descriptor: &StreamDescriptor,
) -> Result<StageClaim, String> {
    let bytes =
        fs::read(path).map_err(|e| format!("read stage descriptor {}: {e}", path.display()))?;
    let value: Json = serde_json::from_slice(&bytes)
        .map_err(|e| format!("parse stage descriptor {}: {e}", path.display()))?;
    if value.get("schema").and_then(|x| x.as_str()) != Some("jotnar.stage/1") {
        return Err(format!(
            "stage descriptor {} is not jotnar.stage/1",
            path.display()
        ));
    }
    let declared = value
        .get("listing_sha256")
        .and_then(|x| x.as_str())
        .unwrap_or("");
    if declared != listing_sha256 {
        return Err(format!(
            "stage descriptor was compiled from listing {declared}, stream uses {listing_sha256}"
        ));
    }
    let targets = value
        .get("targets")
        .and_then(|x| x.as_array())
        .map(|a| {
            a.iter()
                .filter_map(|t| t.as_str().map(str::to_string))
                .collect::<Vec<_>>()
        })
        .unwrap_or_default();
    if !targets.is_empty()
        && !targets
            .iter()
            .all(|t| descriptor.stage.targets.iter().any(|s| s == t))
    {
        return Err(format!(
            "stage descriptor targets {targets:?} are not a subset of the stream targets {:?}",
            descriptor.stage.targets
        ));
    }
    let partitionable = value.get("partitionable").cloned().unwrap_or(Json::Null);
    Ok(StageClaim {
        summary: json!({
            "path": path.display().to_string(),
            "sha256": sha256_hex(&bytes),
            "targets": targets,
            "partitionable": partitionable,
        }),
        partitionable,
    })
}
