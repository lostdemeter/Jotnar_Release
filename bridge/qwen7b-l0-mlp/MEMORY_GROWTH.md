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
| 100 | compact | 1500 | 1,913 | 129 | 39.5 | 0 | 0 | L1:24 L2:5 |
| 500 | compact | 1500 | 2,477 | 661 | 203.8 | 0 | 0 | L1:124 L2:30 L3:7 |
| 1000 | compact | 1500 | 4,028 | 1324 | 409.0 | 0 | 0 | L1:249 L2:61 L3:14 |
| 100 | compact+prune | 1500 | 1,913 | **21** | **6.6** | 108 | 38.1 | L1:4 L2:5 |
| 500 | compact+prune | 1500 | 2,477 | **17** | **5.6** | 644 | 229.0 | L1:4 L2:2 L3:7 |
| 1000 | compact+prune | 1500 | 4,028 | **28** | **9.4** | 1296 | 461.8 | L1:5 L2:5 L3:14 |

Faster compaction (`3/2`) at 1000 cycles: compact-only 1872 recs / 587 KB;
compact+prune **128 recs / 42 KB**, archive 1744 recs / 629 KB, 872 compactions.
More aggressive compaction buys a smaller raw tail but a larger summary/archive
tail.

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
- **Top-level accumulation:** with a fixed `--max-level`, the highest-level
  summaries still accumulate slowly (L3:14 at 1000 for 6/4; 124 for 3/2).
  Raising `--max-level` or adding same-level root consolidation would give a
  strict bound. The brief cap already protects the context.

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
