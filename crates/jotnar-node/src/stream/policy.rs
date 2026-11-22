//! Column-split calibration policy.

use std::sync::Arc;
use std::thread;
use std::time::{Duration, Instant};

use serde_json::{json, Value as Json};

use crate::doom_pipeline::{choose_columns, percentile};
use crate::executor::RemoteExecutor;

use super::*;
pub(crate) struct SplitPolicy {
    probe_iters: u32,
    min_cols: usize,
    max_cols: usize,
    rebalance: bool,
}

pub(crate) struct CalibrationOutcome {
    pub(crate) split: ColumnSplit,
    pub(crate) report: Json,
    pub(crate) ok: bool,
}

impl SplitPolicy {
    pub(crate) fn new(spec: &CalibrationSpec) -> Self {
        Self {
            probe_iters: spec.probe_iters.max(1),
            min_cols: spec.min_cols.max(1),
            max_cols: spec.max_cols.max(1),
            rebalance: spec.rebalance,
        }
    }

    /// One probe iteration: run both column sides concurrently and return
    /// `(left_elapsed_ms, right_elapsed_ms, left_worker_ms, right_worker_ms)`.
    fn probe_once(
        &self,
        frame: &Frame,
        split: &ColumnSplit,
        planned_targets: &[usize],
        pools: &[Vec<Arc<RemoteExecutor>>],
        endpoints: &[GpuEndpoint],
        listing: &str,
        timeout_ms: u64,
        request_timeout: Duration,
    ) -> Result<(u64, u64, Option<u64>, Option<u64>), String> {
        let tiles = column_tiles(frame, split)?;
        if tiles.len() != 2 {
            return Err("column calibration needs exactly two tiles".to_string());
        }
        let mut used = vec![0usize; endpoints.len()];
        let mut sides = Vec::with_capacity(2);
        for (i, tile) in tiles.into_iter().enumerate() {
            let planned = *planned_targets
                .get(i)
                .ok_or_else(|| format!("calibration side {i} has no planned target"))?;
            let slot = used[planned];
            used[planned] += 1;
            let executor = pools
                .get(planned)
                .and_then(|pool| pool.get(slot))
                .cloned()
                .ok_or_else(|| {
                    format!("calibration has no executor slot {slot} for target {planned}")
                })?;
            let endpoint = endpoints
                .get(planned)
                .ok_or_else(|| format!("calibration target {planned} has no endpoint"))?;
            sides.push((
                executor,
                endpoint.target.clone(),
                endpoint.addr.clone(),
                tile,
            ));
        }
        let run =
            |(executor, target, addr, tile): (Arc<RemoteExecutor>, String, String, TileInput)| {
                let started = Instant::now();
                run_tile_default(
                    executor,
                    target,
                    addr,
                    listing.to_string(),
                    tile,
                    timeout_ms,
                    request_timeout,
                )
                .map(|result| (started.elapsed().as_millis() as u64, result.worker_ms))
            };
        let left_side = sides.remove(0);
        let right_side = sides.pop().expect("two sides");
        let (left, right) = thread::scope(|scope| {
            let left = scope.spawn(|| run(left_side));
            let right = scope.spawn(|| run(right_side));
            (left.join(), right.join())
        });
        let left = left.map_err(|_| "calibration left probe panicked".to_string())??;
        let right = right.map_err(|_| "calibration right probe panicked".to_string())??;
        Ok((left.0, right.0, left.1, right.1))
    }

    fn probe_n(
        &self,
        frame: &Frame,
        split: &ColumnSplit,
        planned_targets: &[usize],
        pools: &[Vec<Arc<RemoteExecutor>>],
        endpoints: &[GpuEndpoint],
        listing: &str,
        timeout_ms: u64,
        request_timeout: Duration,
    ) -> Result<(Vec<u64>, Vec<u64>), String> {
        let mut left = Vec::with_capacity(self.probe_iters as usize);
        let mut right = Vec::with_capacity(self.probe_iters as usize);
        for _ in 0..self.probe_iters {
            let (l, r, _, _) = self.probe_once(
                frame,
                split,
                planned_targets,
                pools,
                endpoints,
                listing,
                timeout_ms,
                request_timeout,
            )?;
            left.push(l);
            right.push(r);
        }
        Ok((left, right))
    }

    fn warm_once(
        &self,
        frame: &Frame,
        split: &ColumnSplit,
        planned_targets: &[usize],
        pools: &[Vec<Arc<RemoteExecutor>>],
        endpoints: &[GpuEndpoint],
        listing: &str,
        timeout_ms: u64,
        request_timeout: Duration,
    ) -> Result<Json, String> {
        let (l, r, lw, rw) = self.probe_once(
            frame,
            split,
            planned_targets,
            pools,
            endpoints,
            listing,
            timeout_ms,
            request_timeout,
        )?;
        Ok(json!({
            "left_ms": l,
            "right_ms": r,
            "left_worker_ms": lw,
            "right_worker_ms": rw,
        }))
    }

    /// Calibrate on `frame`. A probe failure aborts calibration and keeps the
    /// declared split; per-frame failover still runs.
    pub(crate) fn calibrate(
        &self,
        frame: &Frame,
        declared: &ColumnSplit,
        planned_targets: &[usize],
        pools: &[Vec<Arc<RemoteExecutor>>],
        endpoints: &[GpuEndpoint],
        listing: &str,
        timeout_ms: u64,
        request_timeout_ms: u64,
    ) -> CalibrationOutcome {
        let request_timeout = Duration::from_millis(request_timeout_ms.max(1));
        let width = frame.width;
        let overlap = declared.overlap;
        let even = ColumnSplit {
            left_cols: width / 2,
            right_cols: width - width / 2,
            overlap,
        };
        let targets: Vec<String> = planned_targets
            .iter()
            .filter_map(|idx| endpoints.get(*idx).map(|e| e.target.clone()))
            .collect();
        let mut report = json!({
            "ok": false,
            "policy": {
                "probe_iters": self.probe_iters,
                "min_cols": self.min_cols,
                "max_cols": self.max_cols,
                "rebalance": self.rebalance,
            },
            "declared": SplitMeta::from_split(declared),
            "source_width": width,
            "targets": targets,
        });
        let abort = |report: &mut Json, stage: &str, error: String| CalibrationOutcome {
            split: declared.clone(),
            report: {
                report["stage"] = json!(stage);
                report["error"] = json!(error);
                report["ok"] = json!(false);
                report.clone()
            },
            ok: false,
        };

        if let Err(e) = self.warm_once(
            frame,
            &even,
            planned_targets,
            pools,
            endpoints,
            listing,
            timeout_ms,
            request_timeout,
        ) {
            return abort(&mut report, "warm-even", e);
        }

        let (left_samples, right_samples) = match self.probe_n(
            frame,
            &even,
            planned_targets,
            pools,
            endpoints,
            listing,
            timeout_ms,
            request_timeout,
        ) {
            Ok(samples) => samples,
            Err(e) => return abort(&mut report, "probe", e),
        };
        let left_p50 = percentile(&left_samples, 50);
        let right_p50 = percentile(&right_samples, 50);
        let (left_cols, right_cols) =
            choose_columns(width, left_p50, right_p50, self.min_cols, self.max_cols);
        let mut split = ColumnSplit {
            left_cols,
            right_cols,
            overlap,
        };
        report["probe"] = json!({
            "split": SplitMeta::from_split(&even),
            "samples": {"left": left_samples, "right": right_samples},
            "p50_ms": {"left": left_p50, "right": right_p50},
        });

        let split_warmup = match self.warm_once(
            frame,
            &split,
            planned_targets,
            pools,
            endpoints,
            listing,
            timeout_ms,
            request_timeout,
        ) {
            Ok(warm) => warm,
            Err(e) => return abort(&mut report, "warm-chosen", e),
        };
        report["split_warmup"] = split_warmup;

        let mut rebalance = Json::Null;
        if self.rebalance {
            match self.probe_n(
                frame,
                &split,
                planned_targets,
                pools,
                endpoints,
                listing,
                timeout_ms,
                request_timeout,
            ) {
                Ok((left_samples, right_samples)) => {
                    let left_p50 = percentile(&left_samples, 50);
                    let right_p50 = percentile(&right_samples, 50);
                    let half = (width / 2) as u64;
                    let left_norm = left_p50 * half / split.left_cols.max(1) as u64;
                    let right_norm = right_p50 * half / split.right_cols.max(1) as u64;
                    let (next_left, next_right) =
                        choose_columns(width, left_norm, right_norm, self.min_cols, self.max_cols);
                    let before = SplitMeta::from_split(&split);
                    let mut changed = next_left.abs_diff(split.left_cols) >= 4;
                    let mut warmup = Json::Null;
                    if changed {
                        let next = ColumnSplit {
                            left_cols: next_left,
                            right_cols: next_right,
                            overlap,
                        };
                        match self.warm_once(
                            frame,
                            &next,
                            planned_targets,
                            pools,
                            endpoints,
                            listing,
                            timeout_ms,
                            request_timeout,
                        ) {
                            Ok(warm) => {
                                warmup = warm;
                                split = next;
                            }
                            Err(e) => {
                                changed = false;
                                warmup = json!({"error": e});
                            }
                        }
                    }
                    rebalance = json!({
                        "before": before,
                        "after": SplitMeta::from_split(&split),
                        "samples": {"left": left_samples, "right": right_samples},
                        "p50_ms": {"left": left_p50, "right": right_p50},
                        "normalized_ms": {"left": left_norm, "right": right_norm},
                        "changed": changed,
                        "warmup": warmup,
                    });
                }
                Err(e) => {
                    rebalance = json!({"error": e});
                }
            }
        }
        report["rebalance"] = rebalance;
        report["chosen"] = json!(SplitMeta::from_split(&split));
        report["ok"] = json!(true);
        CalibrationOutcome {
            split,
            report: report.clone(),
            ok: true,
        }
    }
}
