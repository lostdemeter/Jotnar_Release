# Video wall

> **Status: experimental.** The wall gates last passed on the live fleet on
> 2026-11-22 and were not re-run when this branch was integrated. Treat the SLO
> and exactness numbers below as historical evidence, not a per-host claim.

The first streaming vertical: a 640x360 source is split into four 320x180
quadrants with a one-pixel halo, each quadrant is upscaled 2x on the GPU fleet,
and the four 640x360 results are composited into a 1280x720 wall at 15 fps.

```text
source 640x360 RGB24
  -> 2x2 tiles, 1px halo
  -> INTERP 2x  (1 CUDA tile + 3 HIP tiles)
  -> crop halo, composite 1280x720
  -> SDL viewer or raw frames
```

The source can be the local camera (`/dev/video0`, MJPEG 1280x720 @ 30 fps,
captured at 30 fps and consumed by the 15 fps stream clock) or a directory of
`frame_%06d.rgb` files. The gate uses a recorded clip so its reference is
deterministic.

## Stated SLO

```text
live camera, 2x2 tiles, 1 CUDA + 3 HIP, 15 fps
p99 <= 40 ms, max <= 66 ms, 0 frames over the 66 ms clock
30/30 exact on the deterministic clip and on a captured live source
```

The 40 ms SLO leaves headroom over the measured 29–32 ms and stays under the
66 ms clock. The first frame after a cold worker/artifact start pays process and
GPU-context startup (hundreds of ms on CUDA); the SLO is a **warm-worker** SLO.
The gate warms three frames, excludes them, and records `first_measured_ms`. A
cold live start is reported, not hidden.

## One command

```sh
cd /path/to/Jotnar_Release   # this checkout
./scripts/video_wall_demo.sh
```

The script checks the camera, `DISPLAY`, both GPU runners, and the token before
building, then starts `jotnar-stream` and the SDL viewer with the wall HUD.
Useful overrides:

```sh
NO_VIEWER=1 ./scripts/video_wall_demo.sh           # frames only
DURATION=30 RECORD=/tmp/opencode/wall-clip \
  ./scripts/video_wall_demo.sh                     # timed, record captured source
NO_BUILD=1 ./scripts/video_wall_demo.sh            # use release binaries
```

Without the wrapper, two terminals work too. The stream is the frame server; it
does not create a window by itself.

```sh
# terminal 1
./target/release/jotnar-stream --descriptor demos/video-wall/camera-wall.json \
  --cuda 192.168.1.116:9997 --hip 192.168.1.195:9997 --token test
# terminal 2
./target/release/jotnar-doom-view --addr 127.0.0.1:9990
```

The viewer retries the connection for 15 seconds, so either order works. The
stream keeps running if the viewer disconnects. The viewer must run in the
desktop session that owns the camera/display (`DISPLAY=:0` here).

## Recorded clip

```sh
./target/release/jotnar-stream --descriptor demos/video-wall/frames-wall.json \
  --cuda 192.168.1.116:9997 --hip 192.168.1.195:9997 --token test \
  --clip /tmp/opencode/wall-clip --frames 120
```

`--record-source DIR` writes every source frame the controller consumed, so a
live run can be replayed later as a deterministic reference.

## Gates

Deterministic clip, SLO, HUD, and failover:

```sh
python3 scripts/video_wall_gate.py --no-build --frames 30 \
  --out /tmp/opencode/wall-gate
```

The gate warms the tile workers, runs the same tiled plan on one CUDA node as a
reference, then runs 1 CUDA + 3 HIP tiles and compares every 1280x720 frame
byte-for-byte. It requires p99 ≤ 40 ms, max ≤ 66 ms, zero over-budget frames,
four tiles per frame, both targets, job ids in the receipt, a headless HUD whose
wall region is unchanged, and a 2-frame HIP-dead failover leg.

Live camera, captured-source exactness, HUD, and failover:

```sh
python3 scripts/wall_live_gate.py --no-build --seconds 30 \
  --out /tmp/opencode/wall-live-gate
```

The live leg records the source frames it actually consumed, replays that exact
source on one CUDA node, compares 30/30 (or N/N) wall frames byte-for-byte, runs
the headless HUD, and repeats the failover leg. This is the product gate.

Read a receipt:

```sh
python3 scripts/wall_receipt.py --summary /tmp/opencode/wall-gate/wall-gate.json
python3 scripts/wall_receipt.py --summary /tmp/opencode/wall-live-receipt/summary.json
```

The 1:3 placement is measured, not fixed: the CUDA half is the slow side on
this fleet, and three HIP tiles finish before one CUDA tile in this workload.
