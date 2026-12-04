#!/usr/bin/env python3
"""Generate small free-form code tasks with reference solutions and checkers.

Each task has a natural-language spec, input files, a reference program (stdlib
only), and a checker over the output files. Seeds are used to make disjoint
train/eval sets.
"""
import csv
import io
import json
import os
import random
import re


def _csv_text(rows):
    buf = io.StringIO()
    w = csv.writer(buf)
    w.writerows(rows)
    return buf.getvalue()


def _read(ws, name):
    p = os.path.join(ws, name)
    return open(p, errors="replace").read() if os.path.exists(p) else ""


def _num_re(text, label):
    m = re.search(rf"{label}\s*[:=]\s*(-?\d+(?:\.\d+)?)", text)
    return float(m.group(1)) if m else None


def _csv_mean(rng, tag):
    vals = [rng.randint(0, 40) for _ in range(5)]
    rows = [["x", "y"]] + [[i, v] for i, v in enumerate(vals)]
    exp = sum(vals) / len(vals)
    ref = f"""import csv
with open('data.csv', newline='') as f:
    rows = list(csv.DictReader(f))
vals = [float(r['y']) for r in rows]
mean = sum(vals) / len(vals)
with open('summary.txt', 'w') as f:
    f.write('mean: %.6g\\n' % mean)
"""
    def check(ws):
        return _num_re(_read(ws, "summary.txt"), "mean") == float(f"{exp:.6g}")
    return dict(name=f"csv_mean_{tag}",
                prompt="Read data.csv (header x,y) and compute the mean of "
                       "column y. Write summary.txt containing exactly "
                       "'mean: <value>'.",
                files={"data.csv": _csv_text(rows)}, check=check, reference=ref)


def _csv_filter(rng, tag):
    vals = [rng.randint(0, 100) for _ in range(6)]
    rows = [["x", "y"]] + [[i, v] for i, v in enumerate(vals)]
    thr = rng.choice([20, 30, 40, 50, 60])
    kept = [v for v in vals if v > thr]
    ref = f"""import csv
with open('data.csv', newline='') as f:
    rows = list(csv.DictReader(f))
kept = [r for r in rows if float(r['y']) > {thr}]
with open('filtered.csv', 'w', newline='') as f:
    w = csv.DictWriter(f, fieldnames=['x', 'y'])
    w.writeheader()
    w.writerows(kept)
"""
    def check(ws):
        try:
            r = list(csv.DictReader(open(os.path.join(ws, "filtered.csv"))))
            return sorted(int(x["y"]) for x in r) == sorted(kept)
        except Exception:
            return False
    return dict(name=f"csv_filter_{tag}",
                prompt=f"Read data.csv (header x,y). Write filtered.csv with "
                       f"the same header and only rows where y > {thr}.",
                files={"data.csv": _csv_text(rows)}, check=check, reference=ref)


def _csv_group(rng, tag):
    cats = ["a", "b", "c"][:rng.randint(2, 3)]
    vals = {c: [rng.randint(1, 20) for _ in range(2)] for c in cats}
    rows = [["category", "value"]]
    for c in cats:
        for v in vals[c]:
            rows.append([c, v])
    exp = {c: sum(vs) / len(vs) for c, vs in vals.items()}
    ref = """import csv
from collections import defaultdict
with open('data.csv', newline='') as f:
    rows = list(csv.DictReader(f))
acc = defaultdict(list)
for r in rows:
    acc[r['category']].append(float(r['value']))
with open('group.txt', 'w') as f:
    for k in sorted(acc):
        f.write('%s: %.6g\\n' % (k, sum(acc[k]) / len(acc[k])))
"""
    def check(ws):
        text = _read(ws, "group.txt")
        for c, m in exp.items():
            if not re.search(rf"{c}\s*[:=]\s*{m:.6g}", text):
                return False
        return True
    return dict(name=f"csv_group_{tag}",
                prompt="Read data.csv (header category,value). Write group.txt "
                       "with one line per category, '<category>: <mean value>'.",
                files={"data.csv": _csv_text(rows)}, check=check, reference=ref)


def _json_count(rng, tag):
    data = [rng.randint(0, 50) for _ in range(rng.randint(3, 7))]
    ref = """import json
data = json.load(open('data.json'))
with open('count.txt', 'w') as f:
    f.write('count: %d\\n' % len(data))
"""
    def check(ws):
        return _num_re(_read(ws, "count.txt"), "count") == len(data)
    return dict(name=f"json_count_{tag}",
                prompt="Read data.json (a JSON list). Write count.txt "
                       "containing 'count: <number of items>'.",
                files={"data.json": json.dumps(data)}, check=check, reference=ref)


def _json_sum(rng, tag):
    data = [rng.randint(0, 30) for _ in range(rng.randint(3, 6))]
    ref = """import json
data = json.load(open('data.json'))
with open('sum.txt', 'w') as f:
    f.write('sum: %d\\n' % sum(data))
"""
    def check(ws):
        return _num_re(_read(ws, "sum.txt"), "sum") == sum(data)
    return dict(name=f"json_sum_{tag}",
                prompt="Read data.json (a JSON list of numbers). Write sum.txt "
                       "containing 'sum: <total>'.",
                files={"data.json": json.dumps(data)}, check=check, reference=ref)


def _text_upper(rng, tag):
    words = ["alpha", "beta", "gamma", "delta", "epsilon", "zeta"]
    text = " ".join(rng.choice(words) for _ in range(4)) + "\n"
    ref = """text = open('input.txt').read()
open('output.txt', 'w').write(text.upper())
"""
    def check(ws):
        return _read(ws, "output.txt") == text.upper()
    return dict(name=f"text_upper_{tag}",
                prompt="Read input.txt and write output.txt with the text "
                       "uppercased.",
                files={"input.txt": text}, check=check, reference=ref)


def _numbers_sum(rng, tag):
    nums = [rng.randint(0, 20) for _ in range(5)]
    ref = """vals = [int(x) for x in open('numbers.txt').read().split()]
with open('sum.txt', 'w') as f:
    f.write('sum: %d\\n' % sum(vals))
"""
    def check(ws):
        return _num_re(_read(ws, "sum.txt"), "sum") == sum(nums)
    return dict(name=f"numbers_sum_{tag}",
                prompt="Read numbers.txt (one integer per line). Write sum.txt "
                       "containing 'sum: <total>'.",
                files={"numbers.txt": "\n".join(map(str, nums)) + "\n"},
                check=check, reference=ref)


def _word_count(rng, tag):
    words = [rng.choice(["red", "green", "blue", "gold", "silver"])
             for _ in range(rng.randint(3, 7))]
    text = " ".join(words) + "\n"
    ref = """text = open('input.txt').read()
with open('words.txt', 'w') as f:
    f.write('words: %d\\n' % len(text.split()))
"""
    def check(ws):
        return _num_re(_read(ws, "words.txt"), "words") == len(words)
    return dict(name=f"word_count_{tag}",
                prompt="Read input.txt and write words.txt containing "
                       "'words: <word count>'.",
                files={"input.txt": text}, check=check, reference=ref)


FAMILIES = [_csv_mean, _csv_filter, _csv_group, _json_count, _json_sum,
            _text_upper, _numbers_sum, _word_count]


def make_tasks(seed=42, variants=3):
    rng = random.Random(seed)
    tasks = []
    for i in range(variants):
        for fam in FAMILIES:
            tasks.append(fam(rng, f"{seed}_{i}"))
    return tasks


if __name__ == "__main__":
    import sys
    tasks = make_tasks(seed=42, variants=2)
    print(len(tasks), "tasks")
    for t in tasks:
        print(t["name"], t["files"])
