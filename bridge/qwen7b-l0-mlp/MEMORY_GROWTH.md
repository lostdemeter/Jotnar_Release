# Pruning and memory growth

Status: 2026-12-04. Two things: archive-and-drop covered records so the active
memory file stays bounded, and measure how fast the context actually grows.

## Pruning / archiving

`MemoryStore.prune(archive=True)`:

- drops records covered by an epoch summary;
- appends them to `<memory>.archive` first (cold log);
- rewrites the active JSONL atomically;
- allocates new IDs above both the active and archive maxima, so pruning cannot
  cause ID reuse;
- `recall` searches the active file **and** the archive.

Runner flags:

| flag | default | meaning |
|---|---:|---|
| `--prune` | off | archive covered records after compaction |
| `--prune-every` | 24 | active records before pruning |
| `--archive` | `<memory>.archive` | cold archive path |
| `--no-archive` | off | drop covered records instead of archiving |
| `--metrics` | off | append per-cycle memory metrics (JSONL) |

The brief is built from active records only; the archive is a cold store.

## Real instrumented run (8 cycles)

One scene per cycle, `--compact-every 3 --compact-batch 2 --prune-every 6`:

| cycle | brief chars | history chars | planner prompt | active recs | archive recs | active KB | archive KB | levels |
|---:|---:|---:|---:|---:|---:|---:|---:|---|
| 1 | 0 | 375 | 1893 | 1 | 0 | 0.7 | 0.0 | L0 |
| 2 | 145 | 490 | 1903 | 2 | 0 | 1.6 | 0.0 | L0 |
| 3 | 269 | 273 | 2089 | 4 | 0 | 3.0 | 0.0 | L0+L1 |
| 4 | 231 | 396 | 2138 | 5 | 0 | 3.8 | 0.0 | L0+L1 |
| 5 | 345 | 259 | 2227 | 3 | 4 | 2.2 | 3.4 | L0+L1 |
| 6 | 364 | 319 | 2404 | 4 | 4 | 3.1 | 3.4 | L0+L1 |
| 7 | 456 | 319 | 2605 | 3 | 8 | 2.2 | 6.7 | L0+L1+L2 |
| 8 | 336 | 441 | 2326 | 4 | 8 | 2.9 | 6.7 | L0+L1+L2 |

- Brief: **0–456 chars**, mean 268 (~67 tokens).
- Per-cycle history: 259–490 chars (~65–123 tokens).
- Full planner prompt: **1893–2605 chars** (~475–651 tokens).
- Pruning fired at cycles 5 and 7: 4 covered records archived, 3 active kept.
- L2 reached at cycle 7; the cycle-8 brief is `L2 + L1 + recent L0`.

## Synthetic growth (defaults 6/4)

`memory_growth_bench.py`, synthetic 140-char cycle summaries:

| cycles | policy | brief | visible chars | active recs | active KB | archive recs | archive KB | levels |
|---:|---|---:|---:|---:|---:|---:|---:|---|
| 100 | raw | 1499 | 16,100 | 100 | 29.8 | 0 | 0 | L0:100 |
| 500 | raw | 1499 | 80,500 | 500 | 149.3 | 0 | 0 | L0:500 |
| 1000 | raw | 1499 | 161,000 | 1000 | 298.7 | 0 | 0 | L0:1000 |
| 100 | compact | 1500 | 2,074 | 129 | 40.0 | 0 | 0 | L0:100 L1:24 L2:5 |
| 500 | compact | 1500 | 2,920 | 662 | 207.1 | 0 | 0 | L0:500 L1:124 L2:30 L3:8 |
| 1000 | compact | 1500 | 2,920 | 1327 | 416.1 | 0 | 0 | L0:1000 L1:249 L2:61 L3:17 |
| 100 | compact+prune | 1500 | 2,074 | **21** | **6.8** | 108 | 38.4 | L0:12 L1:4 L2:5 |
| 500 | compact+prune | 1500 | 2,920 | **22** | **7.2** | 640 | 230.6 | L0:12 L1:4 L2:2 L3:4 |
| 1000 | compact+prune | 1500 | 2,920 | **23** | **7.8** | 1304 | 470.9 | L0:8 L1:5 L2:5 L3:5 |

Faster compaction (`3/2`) at 1000 cycles: compact-only 1994 recs / 646 KB;
compact+prune **14 recs / 4.7 KB**, archive 1980 recs / 736 KB, 994 compactions,
top level **L3:4**. More aggressive compaction buys a smaller raw tail but a
larger summary/archive tail.

## Root consolidation

At `--max-level` the compaction target is the **same** level: the oldest
top-level summaries are folded into a new top-level summary. This keeps the
uncovered top of the hierarchy bounded instead of letting it accumulate.

| setting | 1000-cycle active | top level |
|---|---:|---:|
| 6/4 before root consolidation | 28 recs / 9.4 KB | L3:14 |
| **6/4 after** | **23 recs / 7.8 KB** | **L3:5** |
| 3/2 before | 128 recs / 42 KB | L3:124 |
| **3/2 after** | **14 recs / 4.7 KB** | **L3:4** |

Without pruning, covered same-level summaries remain in the file
(compact-only 3/2: 1994 recs / 646 KB), but the brief stays bounded.

## Archive rotation

`--archive-max-mb` (default 8) rotates the current archive to `<archive>.1`,
`<archive>.2`, ... when it exceeds the cap. `load_archive` and `recall` search
the rotations. The benches top out at 736 KB, so rotation was not triggered.

## Reading

- **The brief is bounded by `--memory-chars`** (1500 ≈ 375 tokens). In the real
  run it stayed under 460 chars (~115 tokens). The full planner prompt is
  dominated by the fixed JSON schema/tools (~1.9k chars) and grew only to
  ~2.6k chars (~651 tokens) over 8 cycles.
- **The per-cycle transcript** is separate and bounded by `--history-chars`.
  Total memory+history context grows to a plateau, not linearly.
- **Without pruning**, the file grows ~1.3 records/cycle (0.41 KB/cycle at 6/4);
  the brief truncates but the file does not. At 1000 cycles: 1324 records /
  409 KB.
- **With pruning**, the active file stays ~3–28 records (6–9 KB) at 6/4; the
  archive grows ~0.46 KB/cycle. At 1000 cycles: 28 active records / 9.4 KB,
  archive 1296 records / 462 KB.
- **`recall` still finds archived records**, so pruning does not lose
  retrievability, only the active working set.
- **Top-level accumulation:** root consolidation keeps the **uncovered** top
  bounded (L3:5 at 1000 for 6/4; L3:4 for 3/2). Without pruning, covered
  same-level summaries still sit in the file; the brief cap protects the
  context, and `--prune` bounds the active file.

## Caveats

- Synthetic summary text; real model summaries vary in length.
- The brief prioritizes high-level summaries + recent raw; if the brief is over
  budget, recent raw can be truncated.
- The archive is append-only and grows. Rotation/compression is a later step.
- Metrics are from one 8-cycle story; the growth table is synthetic but uses
  the real store, compaction, and prune logic.

## Artifacts

- `memory_growth_bench.py` — synthetic growth under raw / compact / prune.
- `agent_protocol.py` — `prune`, archive-aware IDs, archive search, stats.
- `prompt_loop.py` — `--prune*`, `--archive`, `--metrics`.
- `/tmp/opencode/jobs/memory/growth_6_4.json`, `growth_3_2.json`,
  `story_metrics.jsonl`.
