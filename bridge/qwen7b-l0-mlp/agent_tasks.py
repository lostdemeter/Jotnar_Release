#!/usr/bin/env python3
"""Run a small agent task suite end-to-end, with artifact and output checks.

Each task gets a fresh memory file and plot directory. The suite verifies:
  - the process exits cleanly and reports no protocol error,
  - the expected number of PNG artifacts exists,
  - the expected keyword appears in the transcript,
  - a remembered fact is in the memory file (when specified).
"""
import glob
import json
import os
import re
import shutil
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
SCRIPT = os.path.join(HERE, "prompt_loop.py")
ROOT = "/tmp/opencode/jobs/task_suite"

TASKS = [
    dict(name="plot_explain",
         goal="Use the plot tool to create a line plot of y = x**2 for x "
              "from 0 to 10 with 11 points. Then explain what the plot shows "
              "in one sentence.",
         tools="plot,calc", rounds=3, png=1,
         keywords=["parab", "quadratic", "x**2", "x^2"]),
    dict(name="plot_edges",
         goal="Use the plot tool to create a line plot of y = x**2 for x "
              "from 0 to 10 with 11 points. Then use the image tool to apply "
              "an edge filter to that plot. Then explain what the edge image "
              "shows in one sentence.",
         tools="plot,image,calc", rounds=4, png=2,
         keywords=["edge", "boundar", "outline"]),
    dict(name="plot_gray_info",
         goal="Use the plot tool to plot y = sin(x) for x from 0 to 6.28 "
              "with 100 points. Then use the image tool to convert it to "
              "grayscale. Then report the image width and height.",
         tools="plot,image", rounds=4, png=2,
         keywords=["840", "540", "width", "height"]),
    dict(name="calc_explain",
         goal="Use the calc tool to compute (17*3+5)**2. Then explain the "
              "result in one sentence.",
         tools="calc", rounds=3, png=0, keywords=["3136"]),
    dict(name="remember_recall",
         goal="Use remember to store the fact 'The sky is blue'. Then use "
              "recall to retrieve it and state the fact.",
         tools="remember,recall", rounds=3, png=0,
         keywords=["sky is blue"], memory_contains="sky is blue"),
]


def run_task(task):
    task_dir = os.path.join(ROOT, task["name"])
    if os.path.exists(task_dir):
        shutil.rmtree(task_dir)
    plot_dir = os.path.join(task_dir, "plots")
    os.makedirs(plot_dir, exist_ok=True)
    memory = os.path.join(task_dir, "memory.jsonl")
    env = os.environ.copy()
    env["QWEN_PLOT_DIR"] = plot_dir
    cmd = [sys.executable, SCRIPT, "--goal", task["goal"],
           "--mode", "agent", "--rounds", str(task["rounds"]),
           "--agent-cycles", "1", "--n", "64",
           "--planner-tokens", "256", "--summary-tokens", "192",
           "--tools", task["tools"], "--max-tool-calls", "5",
           "--max-total-tokens", "3500", "--max-seconds", "300",
           "--memory", memory]
    t0 = time.time()
    p = subprocess.run(cmd, cwd=HERE, env=env, capture_output=True, text=True)
    sec = time.time() - t0
    out = p.stdout + p.stderr
    low = out.lower()
    pngs = sorted(glob.glob(os.path.join(plot_dir, "*.png")))
    checks = {
        "exit": p.returncode == 0,
        "no_protocol_error": "protocol error" not in low,
        "png_count": len(pngs) >= task.get("png", 0),
    }
    kws = task.get("keywords", [])
    if kws:
        checks["keyword"] = any(k.lower() in low for k in kws)
    if task.get("memory_contains"):
        mem_text = ""
        if os.path.exists(memory):
            mem_text = open(memory, errors="replace").read().lower()
        checks["memory"] = task["memory_contains"].lower() in mem_text
    m = re.search(r"(\d+) tokens in ([\d.]+)s", out)
    tokens = int(m.group(1)) if m else None
    gen_s = float(m.group(2)) if m else None
    m = re.search(r"tool calls: (\d+)", out)
    tool_calls = int(m.group(1)) if m else None
    return dict(name=task["name"], passed=all(checks.values()),
                checks=checks, pngs=pngs, tokens=tokens, gen_s=gen_s,
                wall_s=round(sec, 1), tool_calls=tool_calls,
                tail=out[-1200:])


def main():
    os.makedirs(ROOT, exist_ok=True)
    results = [run_task(t) for t in TASKS]
    print(f"| task | pass | pngs | checks | tokens | wall s |")
    print("|---|---|---:|---|---:|---:|")
    for r in results:
        checks = ", ".join(f"{k}={'ok' if v else 'FAIL'}"
                           for k, v in r["checks"].items())
        print(f"| {r['name']} | {'PASS' if r['passed'] else 'FAIL'} | "
              f"{len(r['pngs'])} | {checks} | "
              f"{r['tokens'] if r['tokens'] is not None else '-'} | "
              f"{r['wall_s']} |")
    out_path = os.path.join(ROOT, "results.json")
    json.dump(results, open(out_path, "w"), indent=1)
    print(f"\n{sum(r['passed'] for r in results)}/{len(results)} passed; "
          f"wrote {out_path}")
    for r in results:
        if not r["passed"]:
            print(f"\n--- {r['name']} tail ---\n{r['tail']}")


if __name__ == "__main__":
    main()
