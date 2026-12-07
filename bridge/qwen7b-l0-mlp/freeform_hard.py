#!/usr/bin/env python3
"""A preflight-hard free-form suite.

Every candidate here is stdlib-only and parses as Python, and every *wrong*
candidate runs without raising. The only difference between correct and wrong
is semantics, so the existing AST/stdlib preflight cannot separate them.

Each task carries:
  reference  the correct program
  wrong      runnable programs that fail the checker

Use `--verify` to execute every candidate in the sandbox and assert:
  correct -> runs and passes;  wrong -> runs (preflight) and fails.
"""
import csv
import io
import json
import os
import random
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))


def _csv(rows):
    buf = io.StringIO()
    csv.writer(buf).writerows(rows)
    return buf.getvalue()


def _read(ws, name):
    p = os.path.join(ws, name)
    return open(p, errors="replace").read() if os.path.exists(p) else ""


def _num(text, label):
    m = re.search(rf"{label}\s*[:=]\s*(-?\d+(?:\.\d+)?)", text)
    return float(m.group(1)) if m else None


def _mean(seed, tag):
    rng = random.Random(seed)
    vals = [rng.randint(0, 40) for _ in range(5)]
    rows = [["x", "y"]] + [[i, v] for i, v in enumerate(vals)]
    exp = sum(vals) / len(vals)
    ref = """import csv
with open('data.csv', newline='') as f:
    rows = list(csv.DictReader(f))
vals = [float(r['y']) for r in rows]
with open('summary.txt', 'w') as f:
    f.write('mean: %.6g\\n' % (sum(vals) / len(vals)))
"""
    wrong = [
        ref.replace("r['y']", "r['x']"),
        ref.replace("sum(vals) / len(vals)", "sum(vals)"),
        ref.replace("summary.txt", "mean.txt"),
        ref.replace("sum(vals) / len(vals)", "sum(vals) / (len(vals) + 1)"),
    ]

    def check(ws):
        return _num(_read(ws, "summary.txt"), "mean") == float(f"{exp:.6g}")

    return dict(name=f"h_mean_{tag}", family="mean",
                prompt="Read data.csv (header x,y) and compute the mean of column y. "
                       "Write summary.txt containing exactly 'mean: <value>'.",
                files={"data.csv": _csv(rows)}, check=check,
                reference=ref, wrong=wrong)


def _filter(seed, tag):
    rng = random.Random(seed)
    thr = rng.choice([20, 30, 40, 50, 60])
    above = [v for v in (thr + rng.randint(1, 30) for _ in range(2))]
    below = [v for v in (rng.randint(0, thr - 1) for _ in range(3))]
    vals = [thr] + above + below
    rng.shuffle(vals)
    rows = [["x", "y"]] + [[i, v] for i, v in enumerate(vals)]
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
    wrong = [
        ref.replace(f"float(r['y']) > {thr}", f"float(r['y']) >= {thr}"),
        ref.replace(f"float(r['y']) > {thr}", f"float(r['y']) < {thr}"),
        ref.replace(f"float(r['y']) > {thr}", f"float(r['x']) > {thr}"),
        ref.replace(f"kept = [r for r in rows if float(r['y']) > {thr}]",
                    "kept = rows"),
    ]

    def check(ws):
        try:
            r = list(csv.DictReader(open(os.path.join(ws, "filtered.csv"))))
            return sorted(int(x["y"]) for x in r) == sorted(kept)
        except Exception:
            return False

    return dict(name=f"h_filter_{tag}", family="filter",
                prompt=f"Read data.csv (header x,y). Write filtered.csv with the "
                       f"same header and only rows where y > {thr}.",
                files={"data.csv": _csv(rows)}, check=check,
                reference=ref, wrong=wrong)


def _group(seed, tag):
    rng = random.Random(seed)
    a = [rng.randint(2, 6), rng.randint(8, 12)]
    b = [rng.randint(20, 26), rng.randint(30, 36)]
    rows = [["category", "value"]]
    rows += [["a", v] for v in a] + [["b", v] for v in b]
    exp = {"a": sum(a) / 2, "b": sum(b) / 2}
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
    wrong = [
        ref.replace("sum(acc[k]) / len(acc[k])", "sum(acc[k])"),
        ref.replace("sum(acc[k]) / len(acc[k])", "len(acc[k])"),
        ref.replace("sum(acc[k]) / len(acc[k])",
                    "sum(sum(v) for v in acc.values()) / "
                    "sum(len(v) for v in acc.values())"),
    ]

    def check(ws):
        text = _read(ws, "group.txt")
        return all(re.search(rf"{k}\s*[:=]\s*{v:.6g}", text)
                   for k, v in exp.items())

    return dict(name=f"h_group_{tag}", family="group",
                prompt="Read data.csv (header category,value). Write group.txt "
                       "with one line per category, '<category>: <mean value>'.",
                files={"data.csv": _csv(rows)}, check=check,
                reference=ref, wrong=wrong)


def _count(seed, tag):
    rng = random.Random(seed)
    data = [rng.randint(2, 50) for _ in range(rng.randint(3, 7))]
    ref = """import json
data = json.load(open('data.json'))
with open('count.txt', 'w') as f:
    f.write('count: %d\\n' % len(data))
"""
    wrong = [
        ref.replace("% len(data))", "% (len(data) - 1))"),
        ref.replace("len(data))", "sum(data))"),
        ref.replace("count.txt", "count2.txt"),
    ]

    def check(ws):
        return _num(_read(ws, "count.txt"), "count") == len(data)

    return dict(name=f"h_count_{tag}", family="count",
                prompt="Read data.json (a JSON list). Write count.txt containing "
                       "'count: <number of items>'.",
                files={"data.json": json.dumps(data)}, check=check,
                reference=ref, wrong=wrong)


def _upper(seed, tag):
    rng = random.Random(seed)
    words = ["alpha", "beta", "gamma", "delta", "epsilon", "zeta", "eta"]
    text = " ".join(rng.choice(words) for _ in range(4)) + "\n"
    ref = """text = open('input.txt').read()
open('output.txt', 'w').write(text.upper())
"""
    wrong = [
        ref.replace("text.upper()", "text.lower()"),
        ref.replace("text.upper()", "text.title()"),
        ref.replace("text.upper()", "text[::-1]"),
    ]

    def check(ws):
        return _read(ws, "output.txt") == text.upper()

    return dict(name=f"h_upper_{tag}", family="upper",
                prompt="Read input.txt and write output.txt with the text "
                       "uppercased.",
                files={"input.txt": text}, check=check,
                reference=ref, wrong=wrong)


def _words(seed, tag):
    rng = random.Random(seed)
    pool = ["red", "green", "blue", "gold", "silver"]
    seq = [rng.choice(pool) for _ in range(3)] + \
          [pool[rng.randrange(len(pool))] for _ in range(3)]
    text = " ".join(seq) + "\n"
    n = len(seq)
    ref = """text = open('input.txt').read()
open('words.txt', 'w').write('words: %d\\n' % len(text.split()))
"""
    wrong = [
        ref.replace("% len(text.split())", "% len(set(text.split()))"),
        ref.replace("% len(text.split())", "% len(text)"),
        ref.replace("% len(text.split())", "% (len(text.split()) - 1)"),
    ]

    def check(ws):
        return _num(_read(ws, "words.txt"), "words") == n

    return dict(name=f"h_words_{tag}", family="words",
                prompt="Read input.txt and write words.txt containing "
                       "'words: <word count>'.",
                files={"input.txt": text}, check=check,
                reference=ref, wrong=wrong)


FAMILIES = [_mean, _filter, _group, _count, _upper, _words]


def make_hard_tasks(seed=7, variants=3):
    rng = random.Random(seed)
    tasks = []
    for i in range(variants):
        for fam in FAMILIES:
            tasks.append(fam(rng.randint(0, 10 ** 9), f"{seed}_{i}"))
    return tasks


def verify(task):
    """Return (ok, detail) after running every candidate in the sandbox."""
    sys.path.insert(0, HERE)
    from agent_protocol import call_tool  # noqa
    import shutil
    import tempfile

    def run(code):
        ws = tempfile.mkdtemp(dir="/tmp/opencode/jobs/geo_gate")
        for name, content in task["files"].items():
            open(os.path.join(ws, name), "w").write(content)
        os.environ["QWEN_WORKSPACE"] = ws
        os.environ["QWEN_PLOT_DIR"] = os.path.join(ws, "plots")
        os.environ["QWEN_SANDBOX"] = "bwrap"
        r = call_tool("workspace_run", {"code_lines": code.splitlines()})
        ok = bool(r.get("ok")) and not r.get("syntax_error")
        passed = False
        try:
            passed = bool(task["check"](ws))
        except Exception:
            pass
        shutil.rmtree(ws, ignore_errors=True)
        return ok, passed, r.get("error") or r.get("hint") or ""

    ok, passed, err = run(task["reference"])
    if not (ok and passed):
        return False, f"{task['name']}: reference ok={ok} pass={passed} {err}"
    for i, code in enumerate(task["wrong"]):
        ok, passed, err = run(code)
        if not ok:
            return False, f"{task['name']}: wrong[{i}] does not run: {err}"
        if passed:
            return False, f"{task['name']}: wrong[{i}] accidentally passes"
    return True, "ok"


if __name__ == "__main__":
    tasks = make_hard_tasks(seed=7, variants=3)
    if "--verify" in sys.argv:
        os.makedirs("/tmp/opencode/jobs/geo_gate", exist_ok=True)
        bad = 0
        for t in tasks:
            good, detail = verify(t)
            if not good:
                bad += 1
                print("FAIL", detail)
        print(f"\n{len(tasks) - bad}/{len(tasks)} tasks verified")
        sys.exit(1 if bad else 0)
    else:
        print(f"{len(tasks)} tasks, "
              f"{len(tasks) * (1 + len(tasks[0]['wrong']))} candidates")
        for t in tasks[:3]:
            print(t["name"], t["family"], len(t["wrong"]), "wrong")
