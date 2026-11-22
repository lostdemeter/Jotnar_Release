//! General streaming layer above the executor contract.
//!
//! This is the extraction of the DOOM-specific coordinator: a stream has a
//! clock, a source adapter, a tile/partition plan, one or more typed stages, a
//! fan-in/composite, and a sink adapter. The controller owns the frame clock,
//! splitting, deadlines, leases, and receipts. The executor still runs one
//! listing plus one payload per job; it never learns about streams.
//!
//! The first customer is the live camera wall. The second is DOOM, which will
//! keep only its RV32IM source and display/HUD sink once the port is complete.

mod adapters;
mod descriptor;
mod geometry;
mod policy;
mod run;

pub use adapters::*;
pub use descriptor::*;
pub use geometry::*;
pub use policy::*;
pub use run::*;

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::BTreeMap;
    use std::fs;
    use std::path::PathBuf;

    use serde_json::{json, Value as Json};

    use crate::hud::{HUD_BOTTOM, HUD_TOP};

    fn frame() -> Frame {
        let data = (0..4 * 4 * 3).map(|i| (i % 251) as u8).collect();
        Frame::rgb(0, 4, 4, data).unwrap()
    }

    #[test]
    fn tiling_pads_halo_and_replicates_edges() {
        let tiles = tile_frame(
            &frame(),
            &TileSpec {
                rows: 2,
                cols: 2,
                halo: 1,
                bezel: 0,
            },
        )
        .unwrap();
        assert_eq!(tiles.len(), 4);
        for tile in &tiles {
            assert_eq!(tile.width, 4);
            assert_eq!(tile.height, 4);
            assert_eq!(tile.output_width(), 8);
            assert_eq!(tile.output_height(), 8);
        }
        // Top-left tile's top-left pixel is the replicated source corner.
        assert_eq!(&tiles[0].data[0..3], &frame().data[0..3]);
    }

    #[test]
    fn composite_crops_the_halo() {
        let spec = TileSpec {
            rows: 1,
            cols: 1,
            halo: 1,
            bezel: 0,
        };
        let tile_w = 8;
        let tile_h = 8;
        let data = vec![7u8; tile_w * tile_h * 3];
        let result = TileResult {
            row: 0,
            col: 0,
            target: "cuda".to_string(),
            addr: "x".to_string(),
            job_id: "j".to_string(),
            submit_ms: 0,
            submit_call_ms: 0,
            status_ms: 0,
            result_ms: 0,
            worker_ms: None,
            done_ms: 0,
            deadline_ms: None,
            late_ms: None,
            sha256: String::new(),
            bytes: data.len(),
            data,
        };
        let out = composite(2, 2, &spec, &[result]).unwrap();
        assert_eq!(out.len(), 4 * 4 * 3);
        assert!(out.iter().all(|v| *v == 7));
    }

    fn meta() -> FrameMeta {
        FrameMeta {
            index: 0,
            work_ms: 1,
            budget_ms: 66,
            deadline_ok: true,
            mode: "columns".to_string(),
            p50_ms: 1,
            p95_ms: 1,
            p99_ms: 1,
            split: None,
            failovers: 0,
            recoveries: 0,
            failed_targets: Vec::new(),
            recovered_targets: Vec::new(),
            note: "ok".to_string(),
            tiles: Vec::new(),
        }
    }

    #[test]
    fn default_write_meta_delegates_to_write() {
        struct Recorder {
            writes: u32,
        }
        impl FrameSink for Recorder {
            fn write(&mut self, _frame: &Frame) -> Result<(), String> {
                self.writes += 1;
                Ok(())
            }
            fn describe(&self) -> Json {
                json!({"kind": "recorder"})
            }
        }
        let mut sink = Recorder { writes: 0 };
        sink.write_meta(&frame(), &meta()).unwrap();
        assert_eq!(sink.writes, 1);
    }

    #[test]
    fn frames_sink_hud_draws_bands_and_keeps_the_wall() {
        let dir = std::env::temp_dir().join(format!(
            "jotnar-wall-hud-test-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .map(|d| d.as_nanos())
                .unwrap_or(0)
        ));
        let width = 8;
        let height = 4;
        let raw = Frame::rgb(0, width, height, vec![5; width * height * 3]).unwrap();
        {
            let mut sink = FrameDirSink::new(&dir, width, height).unwrap().with_hud(15);
            sink.write_meta(&raw, &meta()).unwrap();
        }
        let out = fs::read(dir.join("frame_000000.rgb")).unwrap();
        assert_eq!(out.len(), width * (height + HUD_TOP + HUD_BOTTOM) * 3);
        assert_eq!(
            &out[HUD_TOP * width * 3..(HUD_TOP + height) * width * 3],
            &raw.data[..]
        );
        assert!(out[..HUD_TOP * width * 3].iter().any(|value| *value > 20));
        let _ = fs::remove_dir_all(&dir);
    }

    fn descriptor() -> StreamDescriptor {
        StreamDescriptor {
            schema: STREAM_SCHEMA.to_string(),
            name: "test".to_string(),
            clock: StreamClock {
                fps: 15,
                deadline_ms: 66,
                max_in_flight: 1,
            },
            source: StreamSourceSpec {
                kind: "frames".to_string(),
                dir: Some(PathBuf::from("/tmp")),
                device: None,
                width: 640,
                height: 360,
                channels: 3,
                format: "rgb24".to_string(),
                capture_width: None,
                capture_height: None,
                capture_fps: None,
            },
            stage: StreamStageSpec {
                listing: PathBuf::from("x.asm"),
                descriptor: None,
                targets: vec!["cuda".to_string()],
            },
            tiles: Some(TileSpec {
                rows: 2,
                cols: 2,
                halo: 1,
                bezel: 0,
            }),
            split: None,
            calibration: None,
            sink: StreamSinkSpec {
                kind: "null".to_string(),
                dir: None,
                listen: None,
                title: None,
                hud: false,
            },
            merge: "tile-grid".to_string(),
            placement: BTreeMap::new(),
            backpressure: "drop-oldest".to_string(),
            determinism: "exact".to_string(),
            receipt: None,
        }
    }

    #[test]
    fn descriptor_rejects_bad_geometry() {
        let mut descriptor = descriptor();
        descriptor.tiles.as_mut().unwrap().rows = 7;
        assert!(descriptor.validate().is_err());
    }

    #[test]
    fn calibration_requires_a_column_split_and_sane_bounds() {
        let mut descriptor = descriptor();
        descriptor.calibration = Some(CalibrationSpec {
            probe_iters: 7,
            min_cols: 32,
            max_cols: 288,
            rebalance: true,
        });
        // No split: calibration has nothing to balance.
        assert!(descriptor.validate().is_err());

        descriptor.merge = "columns".to_string();
        descriptor.split = Some(ColumnSplit {
            left_cols: 320,
            right_cols: 320,
            overlap: 1,
        });
        assert!(descriptor.validate().is_ok());

        // Bounds must stay inside the source width.
        descriptor.calibration = Some(CalibrationSpec {
            probe_iters: 7,
            min_cols: 32,
            max_cols: 640,
            rebalance: true,
        });
        assert!(descriptor.validate().is_err());
        descriptor.calibration = Some(CalibrationSpec {
            probe_iters: 0,
            min_cols: 32,
            max_cols: 288,
            rebalance: true,
        });
        assert!(descriptor.validate().is_err());
    }

    fn claim(rows: (usize, usize, usize), cols: (usize, usize, usize)) -> Json {
        json!({
            "axes": [
                {"axis": "rows", "index": 0, "min": rows.0, "max": rows.1, "overlap": rows.2},
                {"axis": "columns", "index": 1, "min": cols.0, "max": cols.1, "overlap": cols.2},
            ]
        })
    }

    #[test]
    fn derives_the_wall_grid_from_the_claim_and_slots() {
        let derived = derive_tile_grid(&claim((16, 360, 1), (16, 640, 1)), 640, 360, 4).unwrap();
        assert_eq!(derived.tiles.rows, 2);
        assert_eq!(derived.tiles.cols, 2);
        assert_eq!(derived.tiles.halo, 1);
        assert_eq!(derived.tiles.bezel, 0);
        assert_eq!(derived.slots, 4);
        assert!(derived.reason.contains("320x180"));
    }

    #[test]
    fn derivation_prefers_the_source_aspect_then_wider_tiles() {
        // 2 slots on a 16:9 source: 1x2 and 2x1 tie on log-distance; prefer
        // wider tiles (more columns).
        let derived = derive_tile_grid(&claim((16, 360, 1), (16, 640, 1)), 640, 360, 2).unwrap();
        assert_eq!((derived.tiles.rows, derived.tiles.cols), (1, 2));

        // 4 slots where 2x2 is too tall: 4x1 is the only legal shape.
        let derived = derive_tile_grid(&claim((16, 100, 1), (16, 640, 1)), 640, 360, 4).unwrap();
        assert_eq!((derived.tiles.rows, derived.tiles.cols), (4, 1));

        // 6 slots: (2,3) does not divide 640; (3,2) does.
        let derived = derive_tile_grid(&claim((16, 360, 1), (16, 640, 1)), 640, 360, 6).unwrap();
        assert_eq!((derived.tiles.rows, derived.tiles.cols), (3, 2));
    }

    #[test]
    fn derivation_honors_a_single_claimed_axis_and_zero_overlap() {
        let rows_only = json!({
            "axes": [{"axis": "rows", "index": 0, "min": 16, "max": 360, "overlap": 1}]
        });
        let derived = derive_tile_grid(&rows_only, 640, 360, 4).unwrap();
        assert_eq!((derived.tiles.rows, derived.tiles.cols), (4, 1));
        assert_eq!(derived.tiles.halo, 1);

        let elementwise = claim((16, 360, 0), (16, 640, 0));
        let derived = derive_tile_grid(&elementwise, 640, 360, 4).unwrap();
        assert_eq!(derived.tiles.halo, 0);
    }

    #[test]
    fn derivation_fails_closed_when_no_factor_fits() {
        // 7 is prime and divides neither 640 nor 360.
        let err = derive_tile_grid(&claim((16, 360, 1), (16, 640, 1)), 640, 360, 7)
            .err()
            .unwrap();
        assert!(err.contains("no rows*cols=7"), "{err}");
        // Claim bounds exclude every legal shape.
        let err = derive_tile_grid(&claim((16, 50, 1), (16, 640, 1)), 640, 360, 4)
            .err()
            .unwrap();
        assert!(err.contains("cannot derive a grid"), "{err}");
    }

    #[test]
    fn descriptor_can_omit_tiles_only_for_a_claimed_tile_grid() {
        let mut descriptor = descriptor();
        descriptor.tiles = None;
        descriptor.stage.descriptor = Some(PathBuf::from("claim.json"));
        assert!(descriptor.validate().is_ok());

        descriptor.stage.descriptor = None;
        assert!(descriptor.validate().is_err());

        descriptor.stage.descriptor = Some(PathBuf::from("claim.json"));
        descriptor.split = Some(ColumnSplit {
            left_cols: 320,
            right_cols: 320,
            overlap: 1,
        });
        descriptor.merge = "columns".to_string();
        assert!(descriptor.validate().is_err());
    }
}
