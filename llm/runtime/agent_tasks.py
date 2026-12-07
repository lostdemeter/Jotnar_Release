#!/usr/bin/env python3
"""Run a small agent task suite end-to-end, with artifact and output checks.

Each task gets a fresh memory file and plot directory. The suite verifies:
  - the process exits cleanly and reports no protocol error,
  - the expected number of PNG artifacts exists,
  - the expected keyword appears in the transcript,
  - a remembered fact is in the memory file (when specified).
"""
import argparse
import glob
import select
import json
import os
import re
import shutil
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
SCRIPT = os.path.join(HERE, "prompt_loop.py")
SERVICE = os.path.join(HERE, "jotnar_agent_service.py")
ROOT = os.environ.get("JOTNAR_TASK_ROOT", "/tmp/opencode/jobs/task_suite")
SOCKET = os.environ.get("JOTNAR_SOCKET", "/tmp/opencode/jobs/jotnar_agent.sock")
STATS = os.environ.get("JOTNAR_STATS", "/tmp/opencode/jobs/jotnar_agent_stats.json")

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
    dict(name="plot_verify",
         goal="Use the plot tool to create a line plot of y = x**2 for x "
              "from 0 to 10 with 11 points. Then use the verify tool to "
              "check that the plot image is 840 pixels wide and 540 pixels "
              "high.",
         tools="plot,verify", rounds=3, png=1, verify_kind="image",
         keywords=["840", "540", "verify"]),
    dict(name="calc_explain",
         goal="Use the calc tool to compute (17*3+5)**2. Then explain the "
              "result in one sentence.",
         tools="calc", rounds=3, png=0, keywords=["3136"]),
    dict(name="remember_recall",
         goal="Use remember to store the fact 'The sky is blue'. Then use "
              "recall to retrieve it and state the fact.",
         tools="remember,recall", rounds=3, png=0,
         keywords=["sky is blue"], memory_contains="sky is blue"),
    dict(name="workspace_notes",
         goal="Use workspace_write with path notes.txt and lines "
              "['alpha','beta','gamma']. Then use workspace_read with path "
              "notes.txt. Then verify notes.txt contains 'beta'.",
         tools="workspace_write,workspace_read,verify", rounds=4, png=0,
         files=["notes.txt"], verify_kind="text",
         keywords=["beta", "ok"]),
    dict(name="workspace_python",
         goal="Use workspace_write with path hello.py and lines "
              "['print(2 + 2)']. Then use workspace_run with file hello.py. "
              "Then state the output in one sentence.",
         tools="workspace_write,workspace_run", rounds=3, png=0,
         files=["hello.py"], keywords=["4"]),
    dict(name="workspace_script",
         goal="""Use workspace_write with path data.csv and lines
              ["x,y","0,0","1,1","2,4","3,9","4,16"]. Then use
              workspace_write with path script.py and lines
              ["import csv","rows=list(csv.DictReader(open('data.csv')))",
              "mean=sum(float(r['y']) for r in rows)/len(rows)",
              "open('summary.txt','w').write(f'mean: {mean}')",
              "print(f'mean: {mean}')"]. Then use workspace_run with file
              script.py. Then verify summary.txt contains 'mean: 6'.""",
         tools="workspace_write,workspace_run,verify", rounds=5, png=0,
         files=["data.csv", "script.py", "summary.txt"], verify_kind="text",
         planner_tokens=768, max_tokens=6000,
         keywords=["mean: 6", "ok"]),
    dict(name="csv_stats",
         goal="Use workspace_write with path data.csv and lines "
              "['x,y','0,0','1,1','2,4','3,9','4,16']. Then use csv_stats "
              "with path data.csv, column y, out summary.txt. Then verify "
              "summary.txt contains 'mean: 6'.",
         tools="workspace_write,csv_stats,verify", rounds=4, png=0,
         files=["data.csv", "summary.txt"], verify_kind="text",
         keywords=["mean: 6", "ok"]),
    dict(name="template_csv_mean",
         goal="Use workspace_write with path data.csv and lines "
              "['x,y','0,0','1,1','2,4','3,9','4,16']. Then use template_run "
              "with name csv_mean and args "
              '{"path":"data.csv","column":"y","out":"summary.txt"}. '
              "Then verify summary.txt contains 'mean: 6'.",
         tools="workspace_write,template_run,verify", rounds=4, png=0,
         files=["data.csv", "summary.txt"], verify_kind="text",
         keywords=["mean: 6", "ok"]),
    dict(name="template_csv_plot",
         goal="Use workspace_write with path data.csv and lines "
              "['x,y','0,0','1,1','2,4','3,9','4,16']. Then use template_run "
              "with name csv_plot and args "
              '{"path":"data.csv","x":"x","y":"y","out":"plots/csv_plot.png",'
              '"title":"y vs x"}. Then verify plots/csv_plot.png is 840 '
              "pixels wide and 540 pixels high.",
         tools="workspace_write,template_run,verify", rounds=4, png=1,
         files=["data.csv", "plots/csv_plot.png"], verify_kind="image",
         keywords=["840", "540", "ok"]),
    dict(name="template_csv_filter",
         goal="""Use workspace_write with path data.csv and lines
              ["x,y","0,0","1,1","2,4","3,9","4,16"]. Then use template_run
              with name csv_filter and args
              {"path":"data.csv","column":"y","op":">","value":4,
              "out":"filtered.csv"}. Then verify filtered.csv contains '4,16'.""",
         tools="workspace_write,template_run,verify", rounds=4, png=0,
         files=["data.csv", "filtered.csv"], verify_kind="text",
         keywords=["4,16", "ok"]),
    dict(name="template_json_count",
         goal="""Use workspace_write with path data.json and text
              "[10, 20, 30]". Then use template_run with name json_summary and
              args {"path":"data.json","out":"count.txt"}. Then verify
              count.txt contains 'count: 3'.""",
         tools="workspace_write,template_run,verify", rounds=4, png=0,
         files=["data.json", "count.txt"], verify_kind="text",
         keywords=["count: 3", "ok"]),
    dict(name="template_text_upper",
         goal="""Use workspace_write with path input.txt and text
              "hello world". Then use template_run with name text_upper and
              args {"path":"input.txt","out":"output.txt"}. Then verify
              output.txt contains 'HELLO WORLD'.""",
         tools="workspace_write,template_run,verify", rounds=4, png=0,
         files=["input.txt", "output.txt"], verify_kind="text",
         keywords=["HELLO WORLD", "ok"]),
    dict(name="template_sum_numbers",
         goal="""Use workspace_write with path numbers.txt and lines
              ["1","2","3","4","5"]. Then use template_run with name
              sum_numbers and args {"path":"numbers.txt","out":"sum.txt"}.
              Then verify sum.txt contains 'sum: 15'.""",
         tools="workspace_write,template_run,verify", rounds=4, png=0,
         files=["numbers.txt", "sum.txt"], verify_kind="text",
         keywords=["sum: 15", "ok"]),
]


def run_task(task):
    task_dir = os.path.join(ROOT, task["name"])
    if os.path.exists(task_dir):
        shutil.rmtree(task_dir)
    workspace = os.path.join(task_dir, "workspace")
    plot_dir = os.path.join(workspace, "plots")
    os.makedirs(plot_dir, exist_ok=True)
    memory = os.path.join(task_dir, "memory.jsonl")
    env = os.environ.copy()
    env["QWEN_WORKSPACE"] = workspace
    env["QWEN_PLOT_DIR"] = plot_dir
    env["QWEN_SANDBOX"] = "bwrap"
    cmd = [sys.executable, SCRIPT, "--goal", task["goal"],
           "--mode", "agent", "--rounds", str(task["rounds"]),
           "--agent-cycles", "1", "--n", "64",
           "--planner-tokens", str(task.get("planner_tokens", 256)),
           "--summary-tokens", "192",
           "--tools", task["tools"], "--max-tool-calls", "6",
           "--max-total-tokens", str(task.get("max_tokens", 4000)),
           "--max-seconds", "300",
           "--memory", memory]
    t0 = time.time()
    p = subprocess.run(cmd, cwd=HERE, env=env, capture_output=True, text=True)
    sec = time.time() - t0
    out = p.stdout + p.stderr
    open(os.path.join(task_dir, "out.txt"), "w").write(out)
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
    for f in task.get("files", []):
        checks[f"file:{f}"] = os.path.exists(os.path.join(workspace, f))
    if task.get("verify_kind"):
        checks["verify_used"] = bool(re.search(
            r'"check"\s*:\s*"' + task["verify_kind"] + r'"', out))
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
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", default="",
                    help="comma-separated task names (default: all)")
    ap.add_argument("--out", default="", help="results.json path")
    a = ap.parse_args()
    os.makedirs(ROOT, exist_ok=True)
    names = [x.strip() for x in a.only.split(",") if x.strip()]
    tasks = [t for t in TASKS if not names or t["name"] in names]
    service = None
    if (os.environ.get("QWEN_BACKEND", "").lower() == "jotnar"
            and not os.environ.get("JOTNAR_SOCKET")):
        os.makedirs(os.path.dirname(SOCKET), exist_ok=True)
        try:
            os.unlink(SOCKET)
        except FileNotFoundError:
            pass
        log = open("/tmp/opencode/jobs/jotnar_service.log", "w")
        svc = [sys.executable, SERVICE, "--socket", SOCKET, "--stats", STATS]
        run_root = os.environ.get(
            "JOTNAR_RUN_ROOT",
            os.path.join(os.environ.get("JOTNAR_LLM_WORK", os.getcwd()), "runs"))
        p1024 = os.path.join(run_root, "agent-prefill-1024")
        p2048 = os.path.join(run_root, "agent-prefill")
        if os.path.exists(os.path.join(p1024, "model")):
            svc += ["--prefill-1024", p1024]
        if os.path.exists(os.path.join(p2048, "model")):
            svc += ["--prefill-2048", p2048]
        service = subprocess.Popen(
            svc, cwd=HERE, stdout=subprocess.PIPE, stderr=log, text=True)
        ready = False
        deadline = time.time() + 180
        while time.time() < deadline:
            r, _, _ = select.select([service.stdout], [], [], 1)
            if r:
                line = service.stdout.readline().strip()
                if line:
                    print(line, flush=True)
                if line.startswith("READY"):
                    ready = True
                    break
            if service.poll() is not None:
                break
        if not ready:
            service.terminate()
            raise SystemExit("jotnar service failed; see "
                             "/tmp/opencode/jobs/jotnar_service.log")
        os.environ["JOTNAR_SOCKET"] = SOCKET
    try:
        results = [run_task(t) for t in tasks]
    finally:
        if service is not None:
            service.terminate()
            try:
                service.wait(timeout=20)
            except subprocess.TimeoutExpired:
                service.kill()
            if os.path.exists(STATS):
                print("service stats", open(STATS).read())
    print(f"| task | pass | pngs | checks | tokens | wall s |")
    print("|---|---|---:|---|---:|---:|")
    for r in results:
        checks = ", ".join(f"{k}={'ok' if v else 'FAIL'}"
                           for k, v in r["checks"].items())
        print(f"| {r['name']} | {'PASS' if r['passed'] else 'FAIL'} | "
              f"{len(r['pngs'])} | {checks} | "
              f"{r['tokens'] if r['tokens'] is not None else '-'} | "
              f"{r['wall_s']} |")
    out_path = a.out or os.path.join(ROOT, "results.json")
    json.dump(results, open(out_path, "w"), indent=1)
    print(f"\n{sum(r['passed'] for r in results)}/{len(results)} passed; "
          f"wrote {out_path}")
    for r in results:
        if not r["passed"]:
            print(f"\n--- {r['name']} tail ---\n{r['tail']}")


if __name__ == "__main__":
    main()
