#!/usr/bin/env python3
"""Measure how the memory context grows under compaction/pruning policies.

Policies:
  raw          -- append cycle summaries only
  compact      -- hierarchical compaction, keep all records
  compact+prune-- compaction plus archive-and-drop of covered records

The simulation uses the real MemoryStore logic; only the summary text is
synthetic. It measures the brief the planner would see, the unbounded visible
text, the active file, and the archive.
"""
import argparse
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from agent_protocol import MemoryStore  # noqa

CYCLE_TEXT = ("cycle summary: " + "the fox moved through the forest and "
              "learned one concrete fact about the lantern. " * 2)[:140]
EPOCH_TEXT = ("epoch summary: " + "a compact account of the earlier scenes "
              "and decisions. " * 2)[:120]


def visible_chars(store):
    return sum(
        len(f"- [L{r.get('level', 0)}:{r.get('kind', '?')}] "
            f"{r.get('text', '')}")
        for r in store.visible())


def simulate(n, policy, compact_every, compact_batch, max_level, prune_every):
    path = f"/tmp/opencode/jobs/memory/bench_{policy}_{n}.jsonl"
    for suffix in ("", ".archive"):
        if os.path.exists(path + suffix):
            os.remove(path + suffix)
    st = MemoryStore(path, goal="growth-bench")
    compactions = 0
    max_active = max_visible = max_brief = 0
    for _ in range(n):
        st.append("cycle_summary", CYCLE_TEXT)
        if policy != "raw":
            while True:
                item = st.next_compaction(compact_every, compact_batch,
                                          max_level)
                if item is None:
                    break
                source, target, batch = item
                st.append("epoch_summary", EPOCH_TEXT,
                          data={"source_level": source,
                                "target_level": target,
                                "covers": [r["id"] for r in batch],
                                "count": len(batch)},
                          level=target)
                compactions += 1
            if policy == "compact+prune" and len(st.load()) >= prune_every:
                st.prune(archive=True)
        max_active = max(max_active, len(st.load()))
        max_visible = max(max_visible, visible_chars(st))
        max_brief = max(max_brief, len(st.brief(1500)))
    s = st.stats()
    return dict(n=n, policy=policy,
                brief_chars=len(st.brief(1500)),
                max_brief_chars=max_brief,
                visible_chars=visible_chars(st),
                max_visible_chars=max_visible,
                max_active_records=max_active,
                compactions=compactions,
                **s)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cycles", default="10,25,50,100,250,500,1000")
    ap.add_argument("--compact-every", type=int, default=6)
    ap.add_argument("--compact-batch", type=int, default=4)
    ap.add_argument("--max-level", type=int, default=3)
    ap.add_argument("--prune-every", type=int, default=24)
    ap.add_argument("--out", default="/tmp/opencode/jobs/memory/growth.json")
    a = ap.parse_args()
    cycles = [int(x) for x in a.cycles.split(",") if x]
    rows = []
    for policy in ("raw", "compact", "compact+prune"):
        for n in cycles:
            rows.append(simulate(n, policy, a.compact_every, a.compact_batch,
                                 a.max_level, a.prune_every))
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    json.dump(dict(config=vars(a), rows=rows), open(a.out, "w"), indent=1)

    print(f"compact_every={a.compact_every} compact_batch={a.compact_batch} "
          f"max_level={a.max_level} prune_every={a.prune_every}")
    print()
    print("| cycles | policy | brief chars | max visible chars | "
          "active recs | active KB | archive recs | archive KB | "
          "levels | compactions |")
    print("|---:|---|---:|---:|---:|---:|---:|---:|---|---:|")
    for r in rows:
        levels = ",".join(f"L{k}:{v}" for k, v in sorted(
            r["levels"].items(), key=lambda kv: int(kv[0])))
        print(f"| {r['n']} | {r['policy']} | {r['brief_chars']} | "
              f"{r['max_visible_chars']} | {r['records']} | "
              f"{r['active_bytes']/1024:.1f} | {r['archive_records']} | "
              f"{r['archive_bytes']/1024:.1f} | {levels} | "
              f"{r['compactions']} |")
    print("\nwrote", a.out)


if __name__ == "__main__":
    main()
