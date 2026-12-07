#!/usr/bin/env python3
"""Fixed-format planner protocol, durable cycle memory, and MCP-shaped tools.

Planner calls:
  1. plan:     {"todo": ["subgoal 1", "subgoal 2", ...]}
  2. execute:  {"action": "next" | "tool" | "done", ...}
  3. reflect:  {"summary": "...", "completed": [...], "learned": [...],
                "open": [...], "next": "..."}   (end of cycle)

The loop owns the todo stack: it pops one subgoal per completed action, so the
planner cannot repeat the same instruction forever. The reflect record is
appended to durable memory and becomes the compact brief for the next cycle.

Tools are MCP-shaped: name, description, input_schema.
"""
import ast
import json
import math
import operator
import os
import shutil
import subprocess
import sys
from datetime import datetime, timezone

_BIN = {
    ast.Add: operator.add, ast.Sub: operator.sub,
    ast.Mult: operator.mul, ast.Div: operator.truediv,
    ast.FloorDiv: operator.floordiv, ast.Mod: operator.mod,
    ast.Pow: operator.pow,
}
_UN = {ast.UAdd: operator.pos, ast.USub: operator.neg}

_LAST_ARTIFACT = None


def set_last_artifact(path):
    global _LAST_ARTIFACT
    _LAST_ARTIFACT = path


def get_last_artifact():
    return _LAST_ARTIFACT


def _eval(node):
    if isinstance(node, ast.Expression):
        return _eval(node.body)
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
        return node.value
    if isinstance(node, ast.BinOp) and type(node.op) in _BIN:
        left, right = _eval(node.left), _eval(node.right)
        if isinstance(node.op, ast.Pow) and (abs(right) > 64 or abs(left) > 1e6):
            raise ValueError("exponent/operand too large")
        return _BIN[type(node.op)](left, right)
    if isinstance(node, ast.UnaryOp) and type(node.op) in _UN:
        return _UN[type(node.op)](_eval(node.operand))
    raise ValueError("unsupported expression")


def _calc(args):
    expr = str(args.get("expression", "")).strip()
    if not expr:
        raise ValueError("missing expression")
    tree = ast.parse(expr, mode="eval")
    return {"expression": expr, "result": _eval(tree)}


def _now(args):
    return {"utc": datetime.now(timezone.utc).isoformat()}


def _echo(args):
    return {"text": str(args.get("text", ""))}


_MATH = {"sin": math.sin, "cos": math.cos, "tan": math.tan,
         "exp": math.exp, "log": math.log, "sqrt": math.sqrt,
         "abs": abs, "pi": math.pi, "e": math.e}


def _eval_x(node, x):
    if isinstance(node, ast.Expression):
        return _eval_x(node.body, x)
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
        return node.value
    if isinstance(node, ast.Name) and node.id == "x":
        return x
    if isinstance(node, ast.Name) and node.id in _MATH:
        return _MATH[node.id]
    if isinstance(node, ast.BinOp) and type(node.op) in _BIN:
        left = _eval_x(node.left, x)
        right = _eval_x(node.right, x)
        if isinstance(node.op, ast.Pow) and (abs(right) > 64 or abs(left) > 1e6):
            raise ValueError("exponent/operand too large")
        return _BIN[type(node.op)](left, right)
    if isinstance(node, ast.UnaryOp) and type(node.op) in _UN:
        return _UN[type(node.op)](_eval_x(node.operand, x))
    if (isinstance(node, ast.Call) and isinstance(node.func, ast.Name)
            and node.func.id in _MATH and len(node.args) == 1):
        return _MATH[node.func.id](_eval_x(node.args[0], x))
    raise ValueError("unsupported plot expression")


def _plot(args):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    kind = str(args.get("kind", "line")).lower()
    if kind not in ("line", "bar", "scatter"):
        raise ValueError("kind must be line, bar, or scatter")
    if args.get("expr"):
        expr = str(args["expr"])
        xmin = float(args.get("x_min", 0.0))
        xmax = float(args.get("x_max", 10.0))
        steps = int(args.get("steps", 100))
        if not 1 <= steps <= 10000:
            raise ValueError("steps must be 1..10000")
        if xmax <= xmin:
            raise ValueError("x_max must exceed x_min")
        xs = [xmin + (xmax - xmin) * i / (steps - 1)
              for i in range(steps)] if steps > 1 else [xmin]
        tree = ast.parse(expr, mode="eval")
        ys = [_eval_x(tree, x) for x in xs]
    else:
        xs, ys = args.get("x"), args.get("y")
        if (not isinstance(xs, list) or not isinstance(ys, list)
                or len(xs) != len(ys) or not xs):
            raise ValueError("provide expr or equal-length x and y arrays")
        if len(xs) > 10000:
            raise ValueError("too many points")
        xs = [float(v) for v in xs]
        ys = [float(v) for v in ys]

    name = "".join(c for c in str(args.get("name", "plot"))
                   if c.isalnum() or c in "_-")[:60] or "plot"
    plot_dir = os.environ.get("QWEN_PLOT_DIR",
                              "/tmp/opencode/jobs/agent_plots")
    os.makedirs(plot_dir, exist_ok=True)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S")
    path = os.path.join(plot_dir, f"{stamp}_{name}.png")
    fig, ax = plt.subplots(figsize=(7, 4.5))
    if kind == "bar":
        ax.bar(xs, ys)
    elif kind == "scatter":
        ax.scatter(xs, ys)
    else:
        ax.plot(xs, ys)
    ax.set_title(str(args.get("title", name)))
    ax.set_xlabel(str(args.get("xlabel", "x")))
    ax.set_ylabel(str(args.get("ylabel", "y")))
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)
    set_last_artifact(path)
    return {"ok": True, "path": path, "kind": kind, "points": len(xs),
            "x_range": [min(xs), max(xs)],
            "y_range": [min(ys), max(ys)]}


class MemoryStore:
    """Append-only JSONL memory with hierarchical (epoch) summaries.

    Records have an id and a level. A level-(L+1) epoch summary covers a
    contiguous range of level-L record ids. The brief prefers the highest-level
    summaries plus the most recent uncovered records, so the context stays
    bounded as the number of cycles grows.
    """

    def __init__(self, path, goal="", run_id=None, archive_path=None):
        self.path = path
        self.goal = goal
        self.run_id = run_id or datetime.now(timezone.utc).strftime(
            "%Y%m%dT%H%M%SZ")
        self.archive_path = archive_path or (path + ".archive")
        if os.path.dirname(path):
            os.makedirs(os.path.dirname(path), exist_ok=True)
        self._next_id = None

    def _ensure_id(self):
        if self._next_id is None:
            ids = [r.get("id", 0) for r in self.load()]
            ids += [r.get("id", 0) for r in self.load_archive()]
            self._next_id = max(ids, default=0) + 1

    def append(self, kind, text, data=None, level=0):
        self._ensure_id()
        rec = {"id": self._next_id,
               "ts": datetime.now(timezone.utc).isoformat(),
               "run": self.run_id, "goal": self.goal,
               "kind": kind, "level": int(level),
               "text": str(text), "data": data or {}}
        self._next_id += 1
        with open(self.path, "a") as f:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
        return rec

    @staticmethod
    def _read(path):
        if not os.path.exists(path):
            return []
        out = []
        with open(path) as f:
            for idx, line in enumerate(f, start=1):
                line = line.strip()
                if not line:
                    continue
                try:
                    rec = json.loads(line)
                except Exception:
                    continue
                rec.setdefault("id", idx)
                rec.setdefault("level", 0)
                rec.setdefault("data", {})
                out.append(rec)
        return out

    def load(self):
        return self._read(self.path)

    def archive_files(self):
        files = []
        if os.path.exists(self.archive_path):
            files.append(self.archive_path)
        k = 1
        while True:
            p = f"{self.archive_path}.{k}"
            if not os.path.exists(p):
                break
            files.append(p)
            k += 1
        return files

    def load_archive(self, include_rotations=True):
        out = []
        files = self.archive_files() if include_rotations else (
            [self.archive_path] if os.path.exists(self.archive_path) else [])
        for p in files:
            out += self._read(p)
        return out

    def rotate_archive(self, max_bytes=8 * 1024 * 1024):
        if not os.path.exists(self.archive_path):
            return None
        if os.path.getsize(self.archive_path) < max_bytes:
            return None
        k = 1
        while os.path.exists(f"{self.archive_path}.{k}"):
            k += 1
        dest = f"{self.archive_path}.{k}"
        os.replace(self.archive_path, dest)
        return dest

    def recent(self, n=10):
        return self.load()[-n:]

    def search(self, query, limit=5, include_archive=True):
        q = query.lower()
        recs = self.load()
        if include_archive:
            recs = recs + self.load_archive()
        hits = []
        for r in recs:
            blob = (r.get("text", "") + " "
                    + json.dumps(r.get("data", {}), ensure_ascii=False)).lower()
            if q in blob:
                hits.append(r)
        hits.sort(key=lambda r: (r.get("ts", ""), r.get("id", 0)))
        return hits[-limit:]

    @staticmethod
    def _covered_ids(records):
        covered = set()
        for r in records:
            if r.get("kind") == "epoch_summary":
                cov = r.get("data", {}).get("covers")
                if isinstance(cov, list):
                    for x in cov:
                        try:
                            covered.add(int(x))
                        except Exception:
                            pass
        return covered

    def visible(self, records=None):
        records = self.load() if records is None else records
        covered = self._covered_ids(records)
        return [r for r in records if r.get("id") not in covered]

    def brief(self, max_chars=1500, n=12):
        vis = self.visible()
        if not vis:
            return ""
        highs = sorted(
            [r for r in vis if r.get("level", 0) >= 1],
            key=lambda r: (r.get("level", 0), r.get("id", 0)),
            reverse=True)[:2]
        seen = {r["id"] for r in highs}
        recent = [r for r in reversed(vis) if r["id"] not in seen][:n]

        def fmt(r):
            return (f"- [L{r.get('level', 0)}:{r.get('kind', '?')}] "
                    f"{str(r.get('text', ''))[:400]}")

        high_text = "\n".join(fmt(r) for r in highs)
        budget = max(0, max_chars - len(high_text) - 1)
        recent_text = "\n".join(fmt(r) for r in recent)
        if len(recent_text) > budget:
            recent_text = recent_text[-budget:] if budget else ""
        return (high_text + "\n" + recent_text).strip()[:max_chars]

    def prune(self, archive=True):
        """Drop records covered by an epoch summary.

        With archive=True, append them to the archive file first. The active
        file is rewritten atomically; ids stay stable and new ids continue
        above both the active and archive maxima.
        """
        records = self.load()
        covered = self._covered_ids(records)
        keep = [r for r in records if r.get("id") not in covered]
        drop = [r for r in records if r.get("id") in covered]
        if not drop:
            return 0, len(keep)
        if archive:
            if os.path.dirname(self.archive_path):
                os.makedirs(os.path.dirname(self.archive_path), exist_ok=True)
            now = datetime.now(timezone.utc).isoformat()
            with open(self.archive_path, "a") as f:
                for r in drop:
                    r2 = dict(r)
                    r2["pruned_at"] = now
                    f.write(json.dumps(r2, ensure_ascii=False) + "\n")
        tmp = self.path + ".tmp"
        with open(tmp, "w") as f:
            for r in keep:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        os.replace(tmp, self.path)
        maxima = [max((r.get("id", 0) for r in keep), default=0),
                  max((r.get("id", 0) for r in self.load_archive()), default=0)]
        self._next_id = max([self._next_id or 0] + maxima) + 1
        return len(drop), len(keep)

    def stats(self):
        records = self.load()
        levels = {}
        for r in records:
            levels[str(r.get("level", 0))] = levels.get(
                str(r.get("level", 0)), 0) + 1
        afiles = self.archive_files()
        return dict(
            records=len(records),
            levels=levels,
            epoch_summaries=sum(1 for r in records
                                if r.get("kind") == "epoch_summary"),
            active_bytes=(os.path.getsize(self.path)
                          if os.path.exists(self.path) else 0),
            archive_records=len(self.load_archive()),
            archive_bytes=sum(os.path.getsize(p) for p in afiles),
            archive_rotations=max(0, len(afiles) - 1),
        )

    def next_compaction(self, compact_every=6, compact_batch=4, max_level=3):
        """Return (source_level, target_level, batch) or None.

        At max_level, the target is the same level: root consolidation keeps
        the top of the hierarchy bounded instead of letting it accumulate.
        """
        records = self.load()
        for level in range(0, max_level + 1):
            sources = [r for r in records if r.get("level", 0) == level]
            if len(sources) < compact_every:
                continue
            covered = set()
            for r in records:
                if (r.get("kind") == "epoch_summary"
                        and r.get("data", {}).get("source_level") == level):
                    cov = r.get("data", {}).get("covers")
                    if isinstance(cov, list):
                        for x in cov:
                            try:
                                covered.add(int(x))
                            except Exception:
                                pass
            uncovered = [r for r in sources if r.get("id") not in covered]
            if len(uncovered) >= compact_every:
                target = level + 1 if level < max_level else level
                return level, target, uncovered[:compact_batch]
        return None


def _image(args):
    from PIL import Image, ImageFilter, ImageStat

    op = str(args.get("op", "info")).lower()
    root = os.environ.get("QWEN_PLOT_DIR",
                          "/tmp/opencode/jobs/agent_plots")
    os.makedirs(root, exist_ok=True)
    inp = args.get("input_path") or get_last_artifact()
    if inp in (None, "", "last"):
        inp = get_last_artifact()
    if not inp:
        raise ValueError("no input image; create a plot first or pass input_path")
    if not os.path.isabs(inp):
        inp = os.path.join(root, inp)
    inp = os.path.abspath(inp)
    root_abs = os.path.abspath(root)
    if not inp.startswith(root_abs + os.sep):
        raise ValueError("image path must be under the plot directory")
    if not os.path.exists(inp):
        raise ValueError(f"image not found: {inp}")
    with Image.open(inp) as im0:
        im = im0.copy()
        if op == "info":
            out_path = inp
        else:
            if op == "grayscale":
                im = im.convert("L")
            elif op == "edges":
                im = im.convert("L").filter(ImageFilter.FIND_EDGES)
            elif op == "blur":
                im = im.filter(ImageFilter.GaussianBlur(
                    float(args.get("radius", 2))))
            elif op == "resize":
                w = int(args.get("width", max(1, im.width // 2)))
                h = int(args.get("height", max(1, im.height // 2)))
                if not (1 <= w <= 4096 and 1 <= h <= 4096):
                    raise ValueError("resize bounds 1..4096")
                im = im.resize((w, h), Image.LANCZOS)
            elif op == "crop":
                box = args.get("box")
                if not (isinstance(box, list) and len(box) == 4):
                    raise ValueError("crop needs box [left, top, right, bottom]")
                im = im.crop(tuple(int(v) for v in box))
            elif op == "rotate":
                im = im.rotate(float(args.get("degrees", 90)), expand=True)
            elif op == "threshold":
                t = int(args.get("threshold", 128))
                im = im.convert("L").point(lambda p: 255 if p >= t else 0)
            else:
                raise ValueError(f"unknown image op {op!r}")
            name = "".join(c for c in str(args.get("name", "image"))
                           if c.isalnum() or c in "_-")[:60] or "image"
            stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S")
            out_path = os.path.join(root, f"{stamp}_{name}_{op}.png")
            im.save(out_path)
    stats = ImageStat.Stat(im.convert("L"))
    set_last_artifact(out_path)
    return {"ok": True, "op": op, "path": out_path,
            "width": im.width, "height": im.height, "mode": im.mode,
            "mean": round(float(stats.mean[0]), 2)}


def _workspace_root():
    root = os.environ.get("QWEN_WORKSPACE",
                          "/tmp/opencode/jobs/workspace")
    os.makedirs(root, exist_ok=True)
    return os.path.abspath(root)


def _plot_root():
    root = os.environ.get("QWEN_PLOT_DIR",
                          "/tmp/opencode/jobs/agent_plots")
    os.makedirs(root, exist_ok=True)
    return os.path.abspath(root)


def _allowed_roots():
    roots = [_workspace_root(), _plot_root()]
    return list(dict.fromkeys(roots))


def _resolve_existing(path, roots=None):
    if not path:
        raise ValueError("missing path")
    if not os.path.isabs(path):
        path = os.path.join(_workspace_root(), path)
    path = os.path.abspath(path)
    for root in (roots or _allowed_roots()):
        if path == root or path.startswith(root + os.sep):
            return path
    raise ValueError("path is outside the workspace and plot roots")


def _resolve_write(path):
    root = _workspace_root()
    if not os.path.isabs(path):
        path = os.path.join(root, path)
    path = os.path.abspath(path)
    if not (path == root or path.startswith(root + os.sep)):
        raise ValueError("write path is outside the workspace")
    return path


def _workspace_list(args):
    root = _workspace_root()
    base = _resolve_existing(args.get("path", "."), [root])
    if not os.path.isdir(base):
        raise ValueError("not a directory")
    entries = []
    if args.get("recursive"):
        for dirpath, _, files in os.walk(base):
            for fn in sorted(files):
                full = os.path.join(dirpath, fn)
                entries.append({"path": os.path.relpath(full, root),
                                "bytes": os.path.getsize(full)})
    else:
        for fn in sorted(os.listdir(base)):
            full = os.path.join(base, fn)
            entries.append({"path": os.path.relpath(full, root),
                            "bytes": (os.path.getsize(full)
                                      if os.path.isfile(full) else None)})
    limit = int(args.get("limit", 200))
    return {"root": root, "entries": entries[:limit],
            "count": len(entries)}


def _workspace_read(args):
    p = _resolve_existing(args.get("path"))
    raw = open(p, "rb").read()
    text = raw.decode("utf-8", "replace")
    max_chars = int(args.get("max_chars", 20000))
    return {"path": p, "bytes": len(raw), "chars": len(text),
            "text": text[:max_chars], "truncated": len(text) > max_chars}


def _workspace_write(args):
    p = _resolve_write(args.get("path"))
    if isinstance(args.get("lines"), list):
        text = "\n".join(str(x) for x in args["lines"])
        if args.get("trailing_newline", True):
            text += "\n"
    else:
        text = str(args.get("text", ""))
    if os.path.dirname(p):
        os.makedirs(os.path.dirname(p), exist_ok=True)
    mode = "a" if args.get("append") else "w"
    with open(p, mode) as f:
        f.write(text)
    return {"ok": True, "path": p, "bytes": len(text.encode("utf-8")),
            "append": bool(args.get("append"))}


def _bwrap_cmd(root, inside_cwd, argv):
    import shutil
    import sys

    bwrap = shutil.which("bwrap") or "bwrap"
    cmd = [bwrap, "--die-with-parent", "--new-session", "--unshare-all",
           "--clearenv", "--cap-drop", "ALL"]
    for p in ("/usr", "/lib", "/lib64", "/bin", "/sbin"):
        if os.path.exists(p):
            cmd += ["--ro-bind", p, p]
    home_local = os.path.expanduser("~/.local")
    if os.path.exists(home_local):
        cmd += ["--ro-bind", home_local, home_local]
    for p in ("/etc/ld.so.cache", "/etc/fonts", "/etc/alternatives",
              "/etc/matplotlibrc"):
        if os.path.exists(p):
            cmd += ["--ro-bind", p, p]
    cmd += ["--tmpfs", "/tmp", "--proc", "/proc", "--dev", "/dev"]
    cmd += ["--bind", root, "/workspace", "--chdir", inside_cwd]
    cmd += ["--setenv", "HOME", "/workspace",
            "--setenv", "PATH", "/usr/bin:/bin",
            "--setenv", "PYTHONIOENCODING", "utf-8",
            "--setenv", "LANG", "C.UTF-8",
            "--setenv", "MPLCONFIGDIR", "/workspace/.mplconfig",
            "--setenv", "XDG_CACHE_HOME", "/workspace/.cache"]
    pypath = os.path.join(
        home_local, "lib",
        f"python{sys.version_info.major}.{sys.version_info.minor}",
        "site-packages")
    if os.path.exists(pypath):
        cmd += ["--setenv", "PYTHONPATH", pypath]
    cmd += ["--"] + argv
    return cmd


def _rlimits(timeout):
    import resource

    def apply():
        resource.setrlimit(resource.RLIMIT_CPU,
                           (int(timeout) + 1, int(timeout) + 2))
        resource.setrlimit(resource.RLIMIT_AS,
                           (2 * 1024 ** 3, 2 * 1024 ** 3))
        resource.setrlimit(resource.RLIMIT_FSIZE,
                           (64 * 1024 ** 2, 64 * 1024 ** 2))
        resource.setrlimit(resource.RLIMIT_NOFILE, (256, 256))

    return apply


def _bad_imports(tree, root):
    allowed = getattr(sys, "stdlib_module_names", set())
    bad = []
    for node in ast.walk(tree):
        names = []
        if isinstance(node, ast.Import):
            names = [a.name for a in node.names]
        elif isinstance(node, ast.ImportFrom):
            if node.level and node.level > 0:
                continue
            if node.module:
                names = [node.module]
        for name in names:
            top = name.split(".")[0]
            if top in allowed or top == "__future__":
                continue
            if os.path.exists(os.path.join(root, top + ".py")):
                continue
            if os.path.isdir(os.path.join(root, top)):
                continue
            if top not in bad:
                bad.append(top)
    return bad


def _workspace_run(args, trusted=False):
    import shutil
    import subprocess
    import sys
    import time as _time

    root = _workspace_root()
    mode = os.environ.get("QWEN_SANDBOX", "bwrap").lower()
    if mode not in ("bwrap", "auto", "off"):
        raise ValueError("QWEN_SANDBOX must be bwrap, auto, or off")
    use_bwrap = (mode == "bwrap"
                 or (mode == "auto" and shutil.which("bwrap") is not None))
    if mode == "bwrap" and shutil.which("bwrap") is None:
        return {"ok": False, "sandbox": "none",
                "error": "bwrap not found; set QWEN_SANDBOX=off"}

    file_path = args.get("file")
    if file_path:
        script = _resolve_existing(file_path, [root])
        if not os.path.isfile(script):
            raise ValueError(f"script not found: {script}")
        py = "/usr/bin/python3" if use_bwrap else sys.executable
        try:
            tree = ast.parse(open(script, errors="replace").read())
        except SyntaxError as e:
            return {"ok": False, "sandbox": "bwrap" if use_bwrap else "off",
                    "syntax_error": True,
                    "error": f"SyntaxError: {e.msg} (line {e.lineno})",
                    "hint": "Use a script with one statement per line; do not "
                            "put with/for/if after ';'."}
        if not trusted:
            bad = _bad_imports(tree, root)
            if bad:
                return {"ok": False,
                        "sandbox": "bwrap" if use_bwrap else "off",
                        "import_error": True,
                        "error": "non-stdlib import(s): " + ", ".join(bad),
                        "hint": "Use only the Python standard library "
                                "(csv, json, pathlib, ...). Third-party "
                                "packages are not available to the agent."}
        if use_bwrap:
            rel = os.path.relpath(script, root)
            argv = [py, "-s", "/workspace/" + rel]
        else:
            argv = [py, "-I", script]
    else:
        code = args.get("code")
        if isinstance(args.get("code_lines"), list):
            code = "\n".join(str(x) for x in args["code_lines"])
        if not code:
            raise ValueError("missing code, code_lines, or file")
        if len(str(code)) > 20000:
            raise ValueError("code too long")
        try:
            tree = ast.parse(str(code))
        except SyntaxError as e:
            return {"ok": False, "sandbox": "bwrap" if use_bwrap else "off",
                    "syntax_error": True,
                    "error": f"SyntaxError: {e.msg} (line {e.lineno})",
                    "hint": "Use code_lines with one statement per line; do "
                            "not put with/for/if after ';'."}
        if not trusted:
            bad = _bad_imports(tree, root)
            if bad:
                return {"ok": False,
                        "sandbox": "bwrap" if use_bwrap else "off",
                        "import_error": True,
                        "error": "non-stdlib import(s): " + ", ".join(bad),
                        "hint": "Use only the Python standard library "
                                "(csv, json, pathlib, ...). Third-party "
                                "packages are not available to the agent."}
        py = "/usr/bin/python3" if use_bwrap else sys.executable
        argv = [py, "-s" if use_bwrap else "-I", "-c", str(code)]

    cwd = _resolve_existing(args.get("cwd", "."), [root])
    if not os.path.isdir(cwd):
        raise ValueError("cwd is not a directory")
    cwd_rel = os.path.relpath(cwd, root)
    inside_cwd = ("/workspace" if cwd_rel in (".", "")
                  else "/workspace/" + cwd_rel)
    timeout = float(args.get("timeout_s", 10))
    if not 0 < timeout <= 60:
        raise ValueError("timeout_s must be 0..60")
    t0 = _time.time()
    try:
        if use_bwrap:
            cmd = _bwrap_cmd(root, inside_cwd, argv)
            run_env = {"PATH": os.environ.get("PATH", "/usr/bin:/bin")}
            p = subprocess.run(cmd, env=run_env, capture_output=True,
                               text=True, timeout=timeout,
                               preexec_fn=_rlimits(timeout))
            sandbox = "bwrap"
        else:
            env = {"PATH": os.environ.get("PATH", "/usr/bin:/bin"),
                   "HOME": root, "TMPDIR": root,
                   "PYTHONIOENCODING": "utf-8", "LANG": "C.UTF-8"}
            p = subprocess.run(argv, cwd=cwd, env=env, capture_output=True,
                               text=True, timeout=timeout,
                               preexec_fn=_rlimits(timeout))
            sandbox = "off"
        return {"ok": p.returncode == 0, "returncode": p.returncode,
                "stdout": p.stdout[-20000:], "stderr": p.stderr[-20000:],
                "seconds": round(_time.time() - t0, 2), "sandbox": sandbox}
    except subprocess.TimeoutExpired:
        return {"ok": False, "error": f"timeout after {timeout}s",
                "seconds": round(_time.time() - t0, 2), "sandbox": sandbox}


def _verify(args):
    kind = args.get("check") or args.get("kind")
    if kind == "all":
        checks = args.get("checks")
        if not isinstance(checks, list) or not checks:
            raise ValueError("all needs a non-empty checks list")
        results = [_verify(c) for c in checks]
        failed = [r for r in results if not r.get("ok")]
        return {"ok": not failed, "check": "all", "results": results,
                "detail": f"{len(failed)} of {len(results)} checks failed"}
    if kind == "file":
        p = _resolve_existing(args.get("path"))
        if not os.path.isfile(p):
            return {"ok": False, "check": "file", "path": p, "exists": False,
                    "detail": "missing", "hint": "create the file"}
        size = os.path.getsize(p)
        minb = int(args.get("min_bytes", 0))
        ok = size >= minb
        return {"ok": ok, "check": "file", "path": p, "exists": True,
                "bytes": size, "min_bytes": minb,
                "detail": f"{size} bytes (min {minb})",
                "hint": ("" if ok else
                         f"file is {size} bytes, need at least {minb}")}
    if kind == "image":
        from PIL import Image
        p = _resolve_existing(args.get("path"))
        try:
            with Image.open(p) as im:
                w, h, mode = im.width, im.height, im.mode
        except Exception as e:
            return {"ok": False, "check": "image", "path": p,
                    "detail": f"cannot open image: {e}",
                    "hint": "create a valid image file"}
        expected = {"width": args.get("width"), "height": args.get("height"),
                    "mode": args.get("mode")}
        actual = {"width": w, "height": h, "mode": mode}
        ok, details = True, []
        for key, val in (("width", w), ("height", h), ("mode", mode)):
            if args.get(key) is not None and args[key] != val:
                ok = False
                details.append(f"{key}: expected {args[key]} got {val}")
        return {"ok": ok, "check": "image", "path": p,
                "expected": expected, "actual": actual,
                "width": w, "height": h, "mode": mode,
                "detail": "; ".join(details) or "ok",
                "hint": ("" if ok else
                         "image dimensions/mode do not match")}
    if kind == "json":
        p = _resolve_existing(args.get("path"))
        try:
            data = json.load(open(p))
        except Exception as e:
            return {"ok": False, "check": "json", "path": p,
                    "detail": f"invalid JSON: {e}",
                    "hint": "write valid JSON"}
        keys = args.get("keys") or []
        missing = [k for k in keys
                   if not (isinstance(data, dict) and k in data)]
        return {"ok": not missing, "check": "json", "path": p,
                "keys": list(data.keys()) if isinstance(data, dict) else None,
                "missing": missing,
                "detail": f"missing keys: {missing}" if missing else "ok",
                "hint": ("" if not missing else
                         f"add missing keys: {missing}")}
    if kind == "text":
        p = _resolve_existing(args.get("path"))
        try:
            text = open(p, errors="replace").read()
        except Exception as e:
            return {"ok": False, "check": "text", "path": p,
                    "detail": f"cannot read file: {e}",
                    "hint": "create the file"}
        ok, details = True, []
        found = None
        if args.get("contains") is not None:
            found = str(args["contains"]) in text
            if not found:
                ok = False
                details.append(f"contains {args['contains']!r} not found")
        regex_ok = None
        if args.get("regex") is not None:
            import re as _re
            regex_ok = bool(_re.search(str(args["regex"]), text))
            if not regex_ok:
                ok = False
                details.append(f"regex {args['regex']!r} did not match")
        sample = text[:200]
        detail = "; ".join(details) or "ok"
        if not ok:
            detail += f"; file starts with: {sample!r}"
        return {"ok": ok, "check": "text", "path": p,
                "contains": args.get("contains"), "found": found,
                "regex": args.get("regex"), "regex_ok": regex_ok,
                "chars": len(text), "sample": sample,
                "detail": detail,
                "hint": ("" if ok else "check the file contents/format")}
    if kind == "value":
        val, exp = args.get("value"), args.get("expected")
        tol = float(args.get("tol", 0))
        delta = None
        try:
            delta = abs(float(val) - float(exp))
            ok = delta <= tol
        except Exception:
            ok = val == exp
        return {"ok": ok, "check": "value", "value": val,
                "expected": exp, "tol": tol, "delta": delta,
                "detail": (f"value {val} vs expected {exp} "
                           f"(tol {tol}, delta {delta})")}
    if kind == "audio":
        p = _resolve_existing(args.get("path"))
        try:
            import wave
            with wave.open(p, "rb") as w:
                frames, rate = w.getnframes(), w.getframerate()
                channels, width = w.getnchannels(), w.getsampwidth()
        except Exception as e:
            return {"ok": False, "check": "audio", "path": p,
                    "detail": f"cannot read wav: {e}",
                    "hint": "create a valid PCM WAV"}
        seconds = frames / rate if rate else 0.0
        ok, details = True, []
        if args.get("min_seconds") is not None:
            if seconds < float(args["min_seconds"]):
                ok = False
                details.append(f"seconds: {seconds:.3f} < "
                               f"{args['min_seconds']}")
        if args.get("max_seconds") is not None:
            if seconds > float(args["max_seconds"]):
                ok = False
                details.append(f"seconds: {seconds:.3f} > "
                               f"{args['max_seconds']}")
        for key, val in (("sample_rate", rate), ("channels", channels)):
            if args.get(key) is not None and int(args[key]) != int(val):
                ok = False
                details.append(f"{key}: expected {args[key]} got {val}")
        return {"ok": ok, "check": "audio", "path": p,
                "seconds": round(seconds, 3), "frames": frames,
                "sample_rate": rate, "channels": channels,
                "sample_width": width, "bytes": os.path.getsize(p),
                "detail": "; ".join(details) or "ok",
                "hint": "" if ok else "audio metadata does not match"}
    if kind == "python":
        code = str(args.get("code", ""))
        if not code:
            raise ValueError("missing python code")
        r = _workspace_run({"code": code, "cwd": args.get("cwd", "."),
                            "timeout_s": args.get("timeout_s", 10)})
        ok = bool(r.get("ok"))
        return {"ok": ok, "check": "python",
                "stdout": r.get("stdout", ""), "stderr": r.get("stderr", ""),
                "returncode": r.get("returncode"),
                "detail": (r.get("error")
                           or f"exit {r.get('returncode')}")}
    raise ValueError(f"unknown check {kind!r}")


def _csv_stats(args):
    import csv
    p = _resolve_existing(args.get("path"))
    col = str(args.get("column", "")).strip()
    if not col:
        raise ValueError("missing column")
    with open(p, newline="") as f:
        rows = list(csv.DictReader(f))
    if not rows:
        raise ValueError("empty CSV")
    if col not in rows[0]:
        raise ValueError(f"column {col!r} not found")
    vals = []
    for r in rows:
        v = r.get(col)
        if v is None or str(v).strip() == "":
            continue
        try:
            vals.append(float(v))
        except ValueError:
            pass
    if not vals:
        raise ValueError("no numeric values")
    n = len(vals)
    total = sum(vals)
    mean = total / n
    var = sum((x - mean) ** 2 for x in vals) / n
    groups = None
    group_by = str(args.get("group_by", "")).strip()
    if group_by:
        acc = {}
        for r in rows:
            v = r.get(col)
            if v is None or str(v).strip() == "":
                continue
            try:
                fv = float(v)
            except ValueError:
                continue
            acc.setdefault(r.get(group_by, ""), []).append(fv)
        groups = {g: {"count": len(vs), "mean": sum(vs) / len(vs)}
                  for g, vs in acc.items()}
    out = args.get("out")
    outp = None
    if out:
        outp = _resolve_write(out)
        if os.path.dirname(outp):
            os.makedirs(os.path.dirname(outp), exist_ok=True)
        with open(outp, "w") as f:
            if groups:
                for g, s in groups.items():
                    f.write(f"{g}: mean: {s['mean']:.6g}\n")
            else:
                f.write(f"mean: {mean:.6g}\n")
    return {"ok": True, "path": p, "column": col, "count": n,
            "sum": total, "mean": mean, "min": min(vals), "max": max(vals),
            "stdev": var ** 0.5, "groups": groups, "out": outp}


TEMPLATES = {
    "csv_mean": {
        "description": "Mean of a numeric CSV column; optional summary file.",
        "input_schema": {
            "type": "object",
            "properties": {"path": {"type": "string"},
                           "column": {"type": "string"},
                           "out": {"type": "string"}},
            "required": ["path", "column"],
        },
        "code": r'''import csv, json
a = json.load(open('.template_args.json'))
rows = list(csv.DictReader(open(a['path'])))
vals = [float(r[a['column']]) for r in rows
        if r.get(a['column']) not in (None, '')]
mean = sum(vals) / len(vals)
if a.get('out'):
    open(a['out'], 'w').write(f"mean: {mean:.6g}\n")
print(json.dumps({'count': len(vals), 'mean': mean}))
''',
    },
    "csv_group_mean": {
        "description": "Grouped mean of a numeric CSV column.",
        "input_schema": {
            "type": "object",
            "properties": {"path": {"type": "string"},
                           "group_by": {"type": "string"},
                           "column": {"type": "string"},
                           "out": {"type": "string"}},
            "required": ["path", "group_by", "column"],
        },
        "code": r'''import csv, json
a = json.load(open('.template_args.json'))
rows = list(csv.DictReader(open(a['path'])))
acc = {}
for r in rows:
    v = r.get(a['column'])
    if v in (None, ''):
        continue
    acc.setdefault(r.get(a['group_by'], ''), []).append(float(v))
res = {g: sum(vs) / len(vs) for g, vs in acc.items()}
if a.get('out'):
    open(a['out'], 'w').write('\n'.join(
        f"{g}: mean: {m:.6g}" for g, m in res.items()) + '\n')
print(json.dumps(res))
''',
    },
    "csv_plot": {
        "description": "Plot two numeric CSV columns to a PNG.",
        "input_schema": {
            "type": "object",
            "properties": {"path": {"type": "string"},
                           "x": {"type": "string"},
                           "y": {"type": "string"},
                           "kind": {"type": "string",
                                    "enum": ["line", "bar", "scatter"]},
                           "out": {"type": "string"},
                           "title": {"type": "string"}},
            "required": ["path", "x", "y"],
        },
        "code": r'''import csv, json, os
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
a = json.load(open('.template_args.json'))
rows = list(csv.DictReader(open(a['path'])))
xs = [float(r[a['x']]) for r in rows]
ys = [float(r[a['y']]) for r in rows]
fig, ax = plt.subplots(figsize=(7, 4.5))
kind = a.get('kind', 'line')
if kind == 'bar':
    ax.bar(xs, ys)
elif kind == 'scatter':
    ax.scatter(xs, ys)
else:
    ax.plot(xs, ys)
ax.set_title(a.get('title', 'CSV plot'))
ax.set_xlabel(a['x']); ax.set_ylabel(a['y']); ax.grid(True, alpha=0.3)
out = a.get('out') or 'plot.png'
os.makedirs(os.path.dirname(out) or '.', exist_ok=True)
fig.tight_layout(); fig.savefig(out, dpi=120)
print(json.dumps({'points': len(xs), 'out': out}))
''',
    },
    "text_wordcount": {
        "description": "Count lines, words, and characters in a text file.",
        "input_schema": {
            "type": "object",
            "properties": {"path": {"type": "string"},
                           "out": {"type": "string"}},
            "required": ["path"],
        },
        "code": r'''import json
a = json.load(open('.template_args.json'))
text = open(a['path'], errors='replace').read()
res = {'lines': len(text.splitlines()),
       'words': len(text.split()),
       'chars': len(text)}
if a.get('out'):
    open(a['out'], 'w').write(
        f"lines: {res['lines']}\nwords: {res['words']}\n")
print(json.dumps(res))
''',
    },
    "csv_filter": {
        "description": "Filter CSV rows by a column predicate and write a CSV.",
        "input_schema": {
            "type": "object",
            "properties": {
                "path": {"type": "string"},
                "column": {"type": "string"},
                "op": {"type": "string",
                       "enum": [">", ">=", "<", "<=", "==", "!=", "contains"]},
                "value": {},
                "out": {"type": "string"},
            },
            "required": ["path", "column", "op", "value"],
        },
        "code": r'''import csv, json
a = json.load(open('.template_args.json'))
rows = list(csv.DictReader(open(a['path'])))
col = a['column']; op = a['op']; val = a['value']
def keep(r):
    v = r.get(col)
    if v is None:
        return False
    try:
        fv = float(v)
    except ValueError:
        fv = None
    if op == '>':
        return fv is not None and fv > float(val)
    if op == '>=':
        return fv is not None and fv >= float(val)
    if op == '<':
        return fv is not None and fv < float(val)
    if op == '<=':
        return fv is not None and fv <= float(val)
    if op == '==':
        return str(v) == str(val)
    if op == '!=':
        return str(v) != str(val)
    if op == 'contains':
        return str(val) in str(v)
    return False
kept = [r for r in rows if keep(r)]
out = a.get('out') or 'filtered.csv'
with open(out, 'w', newline='') as f:
    fields = list(rows[0].keys()) if rows else []
    w = csv.DictWriter(f, fieldnames=fields)
    w.writeheader()
    w.writerows(kept)
print(json.dumps({'count': len(kept), 'out': out}))
''',
    },
    "json_summary": {
        "description": "Summarize a JSON value: type, count/length, keys.",
        "input_schema": {
            "type": "object",
            "properties": {"path": {"type": "string"},
                           "out": {"type": "string"}},
            "required": ["path"],
        },
        "code": r'''import json
a = json.load(open('.template_args.json'))
data = json.load(open(a['path']))
res = {'type': type(data).__name__}
if isinstance(data, (list, dict)):
    res['count'] = len(data)
if isinstance(data, dict):
    res['keys'] = list(data.keys())
if a.get('out'):
    open(a['out'], 'w').write(f"count: {res.get('count', 0)}\n")
print(json.dumps(res))
''',
    },
    "text_upper": {
        "description": "Uppercase a text file and write the result.",
        "input_schema": {
            "type": "object",
            "properties": {"path": {"type": "string"},
                           "out": {"type": "string"}},
            "required": ["path"],
        },
        "code": r'''import json
a = json.load(open('.template_args.json'))
text = open(a['path'], errors='replace').read()
out = a.get('out') or 'output.txt'
open(out, 'w').write(text.upper())
print(json.dumps({'out': out, 'chars': len(text)}))
''',
    },
    "sum_numbers": {
        "description": "Sum integers from a text file (whitespace separated).",
        "input_schema": {
            "type": "object",
            "properties": {"path": {"type": "string"},
                           "out": {"type": "string"}},
            "required": ["path"],
        },
        "code": r'''import json
a = json.load(open('.template_args.json'))
vals = [int(x) for x in open(a['path']).read().split() if x.strip()]
total = sum(vals)
out = a.get('out') or 'sum.txt'
open(out, 'w').write(f"sum: {total}\n")
print(json.dumps({'count': len(vals), 'sum': total, 'out': out}))
''',
    },
}


def _template_list(args):
    return {"templates": [
        {"name": n, "description": t["description"],
         "input_schema": t["input_schema"]}
        for n, t in TEMPLATES.items()]}


def _template_run(args):
    name = str(args.get("name", ""))
    if name not in TEMPLATES:
        raise ValueError(f"unknown template {name!r}")
    targs = args.get("args") or {}
    if not isinstance(targs, dict):
        raise ValueError("args must be an object")
    root = _workspace_root()
    tdir = os.path.join(root, ".templates")
    os.makedirs(tdir, exist_ok=True)
    script = os.path.join(tdir, f"{name}.py")
    with open(script, "w") as f:
        f.write(TEMPLATES[name]["code"])
    safe = dict(targs)
    if "path" in safe:
        p = _resolve_existing(safe["path"], [root])
        safe["path"] = os.path.relpath(p, root)
    if safe.get("out"):
        op = _resolve_write(safe["out"])
        safe["out"] = os.path.relpath(op, root)
    with open(os.path.join(root, ".template_args.json"), "w") as f:
        json.dump(safe, f)
    r = _workspace_run({"file": os.path.relpath(script, root), "cwd": ".",
                        "timeout_s": args.get("timeout_s", 20)},
                       trusted=True)
    r["template"] = name
    return r


_MEMORY = None


def set_memory(store):
    global _MEMORY
    _MEMORY = store


def _remember(args):
    if _MEMORY is None:
        raise ValueError("memory not configured")
    text = str(args.get("text", "")).strip()
    if not text:
        raise ValueError("missing text")
    tags = args.get("tags", [])
    if not isinstance(tags, list):
        tags = [str(tags)]
    _MEMORY.append("note", text, {"tags": tags})
    return {"ok": True, "stored": text}


def _recall(args):
    if _MEMORY is None:
        raise ValueError("memory not configured")
    query = str(args.get("query", "")).strip()
    limit = int(args.get("limit", 5))
    recs = _MEMORY.search(query, limit) if query else _MEMORY.recent(limit)
    return {"memories": [{"ts": r.get("ts"), "kind": r.get("kind"),
                          "text": r.get("text")} for r in recs]}


def _tts_paths():
    """Locate the Piper binary and default voice (env overrides first)."""
    base = os.path.expanduser("~/.local/share/jotnar-tts")
    piper = os.environ.get("QWEN_TTS_PIPER") or os.path.join(
        base, "venv", "bin", "piper")
    if not os.path.isfile(piper):
        piper = shutil.which("piper") or ""
    voice = os.environ.get("QWEN_TTS_VOICE") or os.path.join(
        base, "voices", "en_US-lessac-medium.onnx")
    return piper, voice


def _safe_token(s, extra=""):
    return bool(s) and all(c.isalnum() or c in "_.@-" + extra for c in s)


def _shq(s):
    return "'" + str(s).replace("'", "'\\''") + "'"


def _play_audio(path, host="", sink="", rate=22050, channels=1):
    """Play a WAV locally or on a remote PulseAudio host.

    Remote path: stream raw s16le over SSH into `pacat`; fall back to a temp
    file + `paplay` if that fails. Returns (played, error).
    """
    if host:
        if not _safe_token(host):
            return False, "invalid host"
        if sink and not _safe_token(sink, ":"):
            return False, "invalid sink"
        dev = [f"--device={sink}"] if sink else []

        ff = shutil.which("ffmpeg")
        if ff:
            cmd = ["ssh", "-o", "BatchMode=yes", host, "pacat", "--playback",
                   "--format=s16le", f"--rate={rate}",
                   f"--channels={channels}"] + dev
            try:
                p1 = subprocess.Popen(
                    [ff, "-loglevel", "error", "-i", path, "-f", "s16le",
                     "-acodec", "pcm_s16le", "-ar", str(rate),
                     "-ac", str(channels), "-"],
                    stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
                p2 = subprocess.run(cmd, stdin=p1.stdout, capture_output=True,
                                    timeout=60)
                p1.stdout.close()
                p1.wait(timeout=10)
                if p2.returncode == 0 and p1.returncode == 0:
                    return True, ""
                err = (p2.stderr or b"").decode("utf-8", "replace")[-300:]
            except Exception as e:
                err = str(e)
        else:
            err = "ffmpeg not found"

        remote = f"/tmp/qwen_tts_{os.getpid()}.wav"
        play = "paplay " + (" ".join(dev) + " " if dev else "") + _shq(remote)
        cmd = ["ssh", "-o", "BatchMode=yes", host,
               f"cat > {_shq(remote)} && {play}; ec=$?; "
               f"rm -f {_shq(remote)}; exit $ec"]
        try:
            with open(path, "rb") as f:
                p = subprocess.run(cmd, stdin=f, capture_output=True, timeout=60)
            if p.returncode == 0:
                return True, ""
            return False, (p.stderr or b"").decode("utf-8", "replace")[-300:]
        except Exception as e:
            return False, str(e) or err

    for player in (
            ["paplay"] + ([f"--device={sink}"] if sink else []) + [path],
            ["aplay", "-q"] + (["-D", sink] if sink else []) + [path]):
        if not shutil.which(player[0]):
            continue
        try:
            p = subprocess.run(player, capture_output=True, timeout=60)
            if p.returncode == 0:
                return True, ""
            err = (p.stderr or b"").decode("utf-8", "replace")[-300:]
        except Exception as e:
            err = str(e)
    return False, err


def _audio_devices(args):
    """List PulseAudio/PipeWire sinks and sources, locally or over SSH."""
    host = str(args.get("host") or os.environ.get("QWEN_TTS_HOST") or "")
    if host and not _safe_token(host):
        raise ValueError("invalid host")

    def run(cmd):
        base = ["ssh", "-o", "BatchMode=yes", host] if host else []
        r = subprocess.run(base + cmd, capture_output=True, text=True,
                           timeout=20)
        return r.stdout.strip() if r.returncode == 0 else ""

    def rows(cmd):
        out = []
        for line in run(cmd).splitlines():
            p = line.split("\t")
            if len(p) >= 5:
                out.append({"id": p[0], "name": p[1], "driver": p[2],
                            "spec": p[3], "state": p[4]})
            elif len(p) >= 3:
                out.append({"id": p[0], "name": p[1], "driver": p[2]})
        return out

    return {"ok": True, "host": host or "local",
            "default_sink": run(["pactl", "get-default-sink"]),
            "default_source": run(["pactl", "get-default-source"]),
            "sinks": rows(["pactl", "list", "short", "sinks"]),
            "sources": rows(["pactl", "list", "short", "sources"]),
            "cards": rows(["pactl", "list", "short", "cards"])}


def _transcribe(args):
    """Transcribe a workspace audio file with faster-whisper.

    Runs locally with `QWEN_STT_PYTHON` (default: this interpreter) or over
    SSH with `host` (default: `QWEN_STT_HOST`). Audio is streamed on stdin.
    """
    path = _resolve_existing(args.get("path"))
    host = str(args.get("host") or os.environ.get("QWEN_STT_HOST") or "")
    if host and not _safe_token(host):
        raise ValueError("invalid host")
    model = str(args.get("model") or os.environ.get("QWEN_STT_MODEL") or "small")
    if not _safe_token(model, "/-."):
        raise ValueError("invalid model")
    language = str(args.get("language") or "")
    if language and not _safe_token(language):
        raise ValueError("invalid language")
    timeout = float(args.get("timeout_s", 600))

    helper_local = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                "stt_transcribe.py")
    if host:
        python = os.environ.get(
            "QWEN_STT_PYTHON_REMOTE", "~/jotnar-venv/bin/python")
        helper = os.environ.get(
            "QWEN_STT_HELPER_REMOTE",
            "~/jotnar/bridge/qwen7b-l0-mlp/stt_transcribe.py")
        cmd = f"{python} {helper} --stdin --model {model}"
        if language:
            cmd += f" --language {language}"
        try:
            with open(path, "rb") as f:
                r = subprocess.run(["ssh", "-o", "BatchMode=yes", host, cmd],
                                   stdin=f, capture_output=True, text=True,
                                   timeout=timeout)
        except subprocess.TimeoutExpired:
            return {"ok": False, "error": "transcription timed out",
                    "path": path, "host": host}
    else:
        python = os.environ.get("QWEN_STT_PYTHON") or sys.executable
        cmd = [python, helper_local, "--path", path, "--model", model]
        if language:
            cmd += ["--language", language]
        try:
            r = subprocess.run(cmd, capture_output=True, text=True,
                               timeout=timeout)
        except subprocess.TimeoutExpired:
            return {"ok": False, "error": "transcription timed out",
                    "path": path, "host": "local"}

    lines = (r.stdout or "").strip().splitlines()
    try:
        data = json.loads(lines[-1]) if lines else {"ok": False,
                                                    "error": "no output"}
    except Exception:
        data = {"ok": False, "error": "bad helper output",
                "stdout": (r.stdout or "")[-300:],
                "stderr": (r.stderr or "")[-300:]}
    data.setdefault("path", path)
    data.setdefault("host", host or "local")
    if not data.get("ok"):
        data.setdefault("hint", "install faster-whisper in QWEN_STT_PYTHON, "
                                "or pass host=mintsession2")
    return data


def _say(args):
    """Synthesize text to a WAV file with Piper; optionally play it.

    On-demand only: the tool never speaks unless called. Set QWEN_TTS=0 to
    disable it. Piper also supports `-f -` (WAV on stdout), which is the hook
    for a future streaming path.
    """
    if os.environ.get("QWEN_TTS", "1").lower() in ("0", "false", "off", "no"):
        return {"ok": False, "disabled": True,
                "hint": "TTS is disabled (QWEN_TTS=0)."}
    text = str(args.get("text", "")).strip()
    if not text:
        raise ValueError("text is required")
    if len(text) > 5000:
        raise ValueError("text is too long (max 5000 chars)")

    piper, default_voice = _tts_paths()
    if not piper or not os.path.isfile(piper):
        return {"ok": False, "error": "no TTS engine",
                "hint": "piper not found; set QWEN_TTS_PIPER or install "
                        "piper-tts in ~/.local/share/jotnar-tts/venv"}

    voice = str(args.get("voice") or default_voice)
    if not voice.endswith(".onnx"):
        voice += ".onnx"
    if not os.path.isabs(voice):
        cand = os.path.join(os.path.dirname(default_voice),
                            os.path.basename(voice))
        voice = cand if os.path.isfile(cand) else voice
    if not os.path.isfile(voice):
        return {"ok": False, "error": f"voice not found: {voice}"}

    out = str(args.get("out") or "speech.wav")
    if not out.lower().endswith(".wav"):
        out += ".wav"
    out = _resolve_write(out)
    os.makedirs(os.path.dirname(out) or ".", exist_ok=True)

    cmd = [piper, "-m", voice, "-f", out]
    if args.get("length_scale") is not None:
        ls = float(args["length_scale"])
        if not 0.25 <= ls <= 4.0:
            raise ValueError("length_scale must be 0.25..4.0")
        cmd += ["--length-scale", f"{ls}"]
    if args.get("sentence_silence") is not None:
        s = float(args["sentence_silence"])
        if not 0.0 <= s <= 2.0:
            raise ValueError("sentence_silence must be 0..2 seconds")
        cmd += ["--sentence-silence", f"{s}"]

    try:
        r = subprocess.run(cmd, input=text + "\n", text=True,
                           capture_output=True,
                           timeout=float(args.get("timeout_s", 120)))
    except subprocess.TimeoutExpired:
        return {"ok": False, "error": "tts timed out"}
    if r.returncode != 0:
        return {"ok": False, "error": "piper failed",
                "returncode": r.returncode,
                "stderr": (r.stderr or "")[-500:]}

    try:
        import wave
        with wave.open(out, "rb") as w:
            frames, rate = w.getnframes(), w.getframerate()
            channels, width = w.getnchannels(), w.getsampwidth()
        seconds = frames / rate if rate else 0.0
    except Exception as e:
        return {"ok": False, "error": f"invalid wav: {e}", "path": out}

    host = str(args.get("host") or os.environ.get("QWEN_TTS_HOST") or "")
    sink = str(args.get("sink") or os.environ.get("QWEN_TTS_SINK") or "")
    played, play_error = False, ""
    if args.get("play"):
        played, play_error = _play_audio(out, host, sink, rate, channels)

    res = {"ok": True, "engine": "piper", "path": out,
           "rel": os.path.relpath(out, _workspace_root()),
           "voice": os.path.basename(voice), "bytes": os.path.getsize(out),
           "seconds": round(seconds, 3), "sample_rate": rate,
           "channels": channels, "sample_width": width, "played": played,
           "play_host": host or "local",
           "play_sink": sink or "default"}
    if play_error:
        res["play_error"] = play_error
    return res


TOOLS = {
    "calc": {
        "description": "Evaluate a safe arithmetic expression "
                       "(numbers, + - * / // % **, parentheses).",
        "input_schema": {
            "type": "object",
            "properties": {"expression": {"type": "string"}},
            "required": ["expression"],
        },
        "fn": _calc,
    },
    "now": {
        "description": "Return the current UTC time.",
        "input_schema": {"type": "object", "properties": {}},
        "fn": _now,
    },
    "echo": {
        "description": "Echo back a string.",
        "input_schema": {
            "type": "object",
            "properties": {"text": {"type": "string"}},
            "required": ["text"],
        },
        "fn": _echo,
    },
    "plot": {
        "description": "Render a line/bar/scatter plot to PNG. Use expr with "
                       "x_min/x_max/steps, or x/y arrays. Returns the path.",
        "input_schema": {
            "type": "object",
            "properties": {
                "kind": {"type": "string",
                         "enum": ["line", "bar", "scatter"]},
                "expr": {"type": "string"},
                "x_min": {"type": "number"},
                "x_max": {"type": "number"},
                "steps": {"type": "integer"},
                "x": {"type": "array", "items": {"type": "number"}},
                "y": {"type": "array", "items": {"type": "number"}},
                "title": {"type": "string"},
                "xlabel": {"type": "string"},
                "ylabel": {"type": "string"},
                "name": {"type": "string"},
            },
        },
        "fn": _plot,
    },
    "image": {
        "description": "Inspect or transform the last plot image: info, "
                       "grayscale, edges, blur, resize, crop, rotate, threshold.",
        "input_schema": {
            "type": "object",
            "properties": {
                "op": {"type": "string",
                       "enum": ["info", "grayscale", "edges", "blur",
                                "resize", "crop", "rotate", "threshold"]},
                "input_path": {"type": "string"},
                "name": {"type": "string"},
                "width": {"type": "integer"},
                "height": {"type": "integer"},
                "radius": {"type": "number"},
                "degrees": {"type": "number"},
                "threshold": {"type": "integer"},
                "box": {"type": "array", "items": {"type": "integer"}},
            },
            "required": ["op"],
        },
        "fn": _image,
    },
    "workspace_list": {
        "description": "List files in the workspace.",
        "input_schema": {
            "type": "object",
            "properties": {"path": {"type": "string"},
                           "recursive": {"type": "boolean"},
                           "limit": {"type": "integer"}},
        },
        "fn": _workspace_list,
    },
    "workspace_read": {
        "description": "Read a text file under the workspace or plot root.",
        "input_schema": {
            "type": "object",
            "properties": {"path": {"type": "string"},
                           "max_chars": {"type": "integer"}},
            "required": ["path"],
        },
        "fn": _workspace_read,
    },
    "workspace_write": {
        "description": "Write or append a text file under the workspace.",
        "input_schema": {
            "type": "object",
            "properties": {"path": {"type": "string"},
                           "text": {"type": "string"},
                           "lines": {"type": "array",
                                     "items": {"type": "string"}},
                           "trailing_newline": {"type": "boolean"},
                           "append": {"type": "boolean"}},
            "required": ["path"],
        },
        "fn": _workspace_write,
    },
    "workspace_run": {
        "description": "Run Python (-I) in the workspace with a timeout; "
                       "returns stdout/stderr.",
        "input_schema": {
            "type": "object",
            "properties": {"code": {"type": "string"},
                           "code_lines": {"type": "array",
                                          "items": {"type": "string"}},
                           "file": {"type": "string"},
                           "cwd": {"type": "string"},
                           "timeout_s": {"type": "number"}},
        },
        "fn": _workspace_run,
    },
    "verify": {
        "description": "Check a file, image, JSON, text, value, or Python "
                       "assertions; returns ok and details.",
        "input_schema": {
            "type": "object",
            "properties": {
                "check": {"type": "string",
                          "enum": ["file", "image", "json", "text", "value",
                                   "python", "all"]},
                "path": {"type": "string"},
                "min_bytes": {"type": "integer"},
                "width": {"type": "integer"},
                "height": {"type": "integer"},
                "mode": {"type": "string"},
                "keys": {"type": "array", "items": {"type": "string"}},
                "contains": {"type": "string"},
                "regex": {"type": "string"},
                "value": {},
                "expected": {},
                "tol": {"type": "number"},
                "code": {"type": "string"},
                "cwd": {"type": "string"},
                "timeout_s": {"type": "number"},
                "checks": {"type": "array", "items": {"type": "object"}},
            },
            "required": ["check"],
        },
        "fn": _verify,
    },
    "csv_stats": {
        "description": "Compute count/sum/mean/min/max/stdev for a numeric "
                       "CSV column; optional grouped means and summary file.",
        "input_schema": {
            "type": "object",
            "properties": {"path": {"type": "string"},
                           "column": {"type": "string"},
                           "group_by": {"type": "string"},
                           "out": {"type": "string"}},
            "required": ["path", "column"],
        },
        "fn": _csv_stats,
    },
    "template_list": {
        "description": "List safe data/script templates and their schemas.",
        "input_schema": {"type": "object", "properties": {}},
        "fn": _template_list,
    },
    "template_run": {
        "description": "Run a safe template (csv_mean, csv_group_mean, "
                       "csv_filter, csv_plot, json_summary, text_upper, "
                       "sum_numbers, text_wordcount) with an args object.",
        "input_schema": {
            "type": "object",
            "properties": {"name": {"type": "string"},
                           "args": {"type": "object"},
                           "timeout_s": {"type": "number"}},
            "required": ["name"],
        },
        "fn": _template_run,
    },
    "remember": {
        "description": "Append a durable note to cycle memory.",
        "input_schema": {
            "type": "object",
            "properties": {
                "text": {"type": "string"},
                "tags": {"type": "array", "items": {"type": "string"}},
            },
            "required": ["text"],
        },
        "fn": _remember,
    },
    "recall": {
        "description": "Search cycle memory, or return recent entries.",
        "input_schema": {
            "type": "object",
            "properties": {
                "query": {"type": "string"},
                "limit": {"type": "integer"},
            },
        },
        "fn": _recall,
    },
    "say": {
        "description": "Synthesize speech from text into a WAV file (Piper). "
                       "On demand only; set play=true to also play it. "
                       "Returns the path, duration, and sample rate.",
        "input_schema": {
            "type": "object",
            "properties": {
                "text": {"type": "string"},
                "out": {"type": "string"},
                "voice": {"type": "string"},
                "length_scale": {"type": "number"},
                "sentence_silence": {"type": "number"},
                "play": {"type": "boolean"},
                "host": {"type": "string"},
                "sink": {"type": "string"},
                "timeout_s": {"type": "number"},
            },
            "required": ["text"],
        },
        "fn": _say,
    },
    "audio_devices": {
        "description": "List PulseAudio/PipeWire sinks, sources, and cards, "
                       "locally or on a remote SSH host.",
        "input_schema": {
            "type": "object",
            "properties": {"host": {"type": "string"}},
        },
        "fn": _audio_devices,
    },
    "transcribe": {
        "description": "Transcribe a WAV/FLAC/MP3 with faster-whisper, "
                       "locally or on an SSH host. Returns text and segments.",
        "input_schema": {
            "type": "object",
            "properties": {
                "path": {"type": "string"},
                "model": {"type": "string"},
                "language": {"type": "string"},
                "host": {"type": "string"},
                "timeout_s": {"type": "number"},
            },
            "required": ["path"],
        },
        "fn": _transcribe,
    },
}


def tool_specs(names):
    """MCP-shaped tool list: name, description, input_schema."""
    return [{"name": n, "description": TOOLS[n]["description"],
             "input_schema": TOOLS[n]["input_schema"]}
            for n in names if n in TOOLS]


def call_tool(name, args):
    if name not in TOOLS:
        raise ValueError(f"unknown tool {name!r}")
    if not isinstance(args, dict):
        raise ValueError("arguments must be an object")
    return TOOLS[name]["fn"](args)


def _extract_json(text):
    """Return the first balanced, valid JSON object in text."""
    s = text.strip()
    depth, start = 0, None
    in_str, esc = False, False
    for i, ch in enumerate(s):
        if in_str:
            if esc:
                esc = False
            elif ch == "\\":
                esc = True
            elif ch == '"':
                in_str = False
            continue
        if ch == '"':
            in_str = True
        elif ch == "{":
            if depth == 0:
                start = i
            depth += 1
        elif ch == "}":
            if depth > 0:
                depth -= 1
                if depth == 0 and start is not None:
                    try:
                        return json.loads(s[start:i + 1])
                    except Exception:
                        start = None
    raise ValueError("no valid JSON object found")


def _memory_block(memory_brief):
    if not memory_brief:
        return "(empty)"
    return memory_brief


def plan_prompt(goal, specs, memory_brief="", cycle=1, cycles=1,
                last_artifact=""):
    return f"""You are the planner in a bounded agent cycle.
GOAL: {goal}

This is cycle {cycle} of {cycles}. Do only this cycle's portion of the goal;
leave later parts for later cycles.

LAST ARTIFACT (use as input_path, or "last"): {last_artifact or "(none)"}

MEMORY FROM EARLIER CYCLES (compact):
{_memory_block(memory_brief)}

Decompose this cycle's portion into 1-5 concrete subgoals, in order. Each
subgoal must be exactly one action: either a single tool call or one short
instruction. Use a tool only if it is in AVAILABLE TOOLS.

Rules:
- Use 1 subgoal for a single action; use more only for distinct parts or a
  "then" clause. Do not duplicate the same action.
- Use `lines` arrays for multi-line tool arguments.
- For code with with/for/if/def/class, plan a `code_lines` call (one
  statement per line), not a single-line `code` string.
- A computation subgoal should name the tool; a reporting subgoal should say
  to explain or present the result.
- The last subgoal should present or explain the final answer.

Example:
GOAL: Explain how a rainbow forms, then summarize it.
{{"todo": ["Explain how a rainbow forms", "Summarize it in one sentence"]}}

AVAILABLE TOOLS:
{json.dumps(specs, ensure_ascii=False, indent=1)}

Reply with EXACTLY ONE JSON object and nothing else:
{{"todo": ["subgoal 1", "subgoal 2"]}}

No prose, no markdown fences. Respond now with the JSON object.
"""


def parse_plan(text):
    obj = _extract_json(text)
    todo = obj.get("todo")
    if not isinstance(todo, list) or not all(isinstance(x, str) for x in todo):
        raise ValueError("plan needs a todo list of strings")
    todo = [x.strip() for x in todo if x.strip()]
    if not todo:
        raise ValueError("empty plan")
    return todo


def planner_prompt(goal, todo, current, history, specs, memory_brief="",
                   last_artifact=""):
    return f"""You are the planner in a bounded agent cycle.
GOAL: {goal}

LAST ARTIFACT (use as input_path, or "last"): {last_artifact or "(none)"}

MEMORY FROM EARLIER CYCLES (compact):
{_memory_block(memory_brief)}

TODO (remaining, in order):
{json.dumps(todo, ensure_ascii=False, indent=1)}

CURRENT SUBGOAL: {current}

TRANSCRIPT:
{history}

AVAILABLE TOOLS:
{json.dumps(specs, ensure_ascii=False, indent=1)}

Choose ONE action for the CURRENT SUBGOAL. Reply with EXACTLY ONE JSON object:
{{
  "action": "next" | "tool" | "verify" | "done",
  "instruction": "required when action=next",
  "tool": {{"name": "...", "arguments": {{...}}}},
  "checks": [{{"check": "file", "path": "...", "min_bytes": 1}}],
  "reason": "short"
}}

Rules:
- action=next: the executor performs the instruction.
- action=tool: run one tool; arguments must match input_schema.
- action=verify: run verification checks (file/image/audio/json/text/value/python).
- action=done: the current subgoal is already satisfied; skip it.
- Do not repeat an instruction that is already in the transcript.
- If the CURRENT SUBGOAL asks to explain, describe, present, or write, use
  action=next, not a tool.
- If the needed tool result is already in the TRANSCRIPT, do not call the tool
  again; use action=next and refer to the result.
- Use remember when a fact or decision must survive into the next cycle.
- Use workspace_run for real computations and verify for checkable artifacts.
- One JSON object only. No prose, no markdown fences.

TOOL TIPS:
- For multi-line files or code, pass `lines` / `code_lines` arrays.
- Write a script with workspace_write, then run it with
  workspace_run {{"file": "script.py"}}.
- If a tool result has ok=false, fix the error; do not repeat the same call.
- Use verify check=text for content, check=image for dimensions, and
  check=file for existence.
- Use `code_lines` for code with with/for/if/def/class; `code` is for a
  single simple statement. Never put with/for/if/def/class after ';'.
- For CSV data, prefer csv_stats or template_run (csv_mean, csv_group_mean,
  csv_plot) over writing Python.

VERIFY EXAMPLE:
If CURRENT SUBGOAL is "verify summary.txt contains 'mean: 6'":
{{"action": "verify", "checks": [{{"check": "text",
  "path": "summary.txt", "contains": "mean: 6"}}]}}

Respond now with the JSON object.
"""


def parse_decision(text, tool_names):
    """Return (decision, error). Strict: malformed output stops the loop."""
    try:
        obj = _extract_json(text)
    except Exception as e:
        return None, f"invalid JSON: {e}"
    if not isinstance(obj, dict):
        return None, "decision is not an object"
    action = obj.get("action")
    reason = obj.get("reason", "")
    if not isinstance(reason, str):
        reason = str(reason)
    if action in tool_names:
        args = obj.get("arguments")
        if args is None and isinstance(obj.get("tool"), dict):
            args = obj["tool"].get("arguments", {})
        if not isinstance(args, dict):
            args = {}
        return dict(action="tool", tool={"name": action, "arguments": args},
                    reason=reason), None
    if action not in ("next", "tool", "verify", "done"):
        return None, f"bad action {action!r}"
    if action == "verify":
        checks = obj.get("checks")
        if (not isinstance(checks, list) or not checks
                or not all(isinstance(c, dict) for c in checks)):
            return None, "action=verify needs a non-empty checks list"
        return dict(action="verify", checks=checks, reason=reason), None
    if action == "next":
        instruction = obj.get("instruction")
        if not isinstance(instruction, str) or not instruction.strip():
            if reason.strip():
                return dict(action="done", reason=reason), None
            return None, "action=next needs a non-empty instruction"
        return dict(action="next", instruction=instruction.strip(),
                    reason=reason), None
    if action == "tool":
        tool = obj.get("tool")
        if not isinstance(tool, dict):
            return None, "action=tool needs a tool object"
        name = tool.get("name")
        args = tool.get("arguments", {})
        if name not in tool_names:
            return None, f"unknown tool {name!r}"
        if not isinstance(args, dict):
            return None, "tool.arguments must be an object"
        return dict(action="tool", tool={"name": name, "arguments": args},
                    reason=reason), None
    return dict(action="done", reason=reason), None


def auto_verify_check(text, last_artifact=None):
    """Parse a plain-language verify subgoal into a verify check."""
    import re

    s = str(text).strip().rstrip(".")

    def path_of(p):
        q = p.strip().strip("`'\"")
        if q.lower() in ("the image", "the plot", "the plot image",
                         "image", "plot"):
            return last_artifact or q
        return q

    m = re.search(r"verify\s+(.+?)\s+contains\s+['\"](.+?)['\"]", s, re.I)
    if m:
        return {"check": "text", "path": path_of(m.group(1)),
                "contains": m.group(2)}
    m = re.search(
        r"verify\s+(.+?)\s+is\s+(\d+)\s*pixels?\s*wide\s+and\s+"
        r"(\d+)\s*pixels?\s*high", s, re.I)
    if m:
        return {"check": "image", "path": path_of(m.group(1)),
                "width": int(m.group(2)), "height": int(m.group(3))}
    m = re.search(r"verify\s+(.+?)\s+is\s+(\d+)\s*x\s*(\d+)", s, re.I)
    if m:
        return {"check": "image", "path": path_of(m.group(1)),
                "width": int(m.group(2)), "height": int(m.group(3))}
    m = re.search(r"verify\s+(.+?)\s+exists", s, re.I)
    if m:
        return {"check": "file", "path": path_of(m.group(1))}
    return None


def actor_prompt(goal, instruction, context=""):
    return f"""You are the executor in a bounded agent cycle.
GOAL: {goal}

CONTEXT (recent actions and tool results):
{context}

INSTRUCTION: {instruction}

Answer directly and concisely. Do not say "Understood" or "I will", do not
repeat the instruction, and do not use chat role labels such as "assistant".
"""


def cycle_prompt(goal, transcript, memory_brief="", cycle=1, cycles=1):
    return f"""You are the reflective memory writer at the end of an agent cycle.
GOAL: {goal}

This is cycle {cycle} of {cycles}.

MEMORY FROM EARLIER CYCLES (compact):
{_memory_block(memory_brief)}

CYCLE TRANSCRIPT:
{transcript}

Write exactly ONE JSON object and nothing else:
{{
  "summary": "one short paragraph on what this cycle did",
  "completed": ["concrete completed items"],
  "learned": ["facts or decisions worth keeping"],
  "open": ["unfinished questions or risks"],
  "next": "one concrete next goal, or an empty string"
}}

If {cycle} < {cycles}, set "next" to the concrete next goal. If the goal is
complete, set "next" to an empty string.

Keep it concrete and short. Do not invent results. No prose, no fences.
Respond now with the JSON object.
"""


def parse_cycle_summary(text):
    obj = _extract_json(text)

    def as_list(x):
        if isinstance(x, list):
            return [str(v).strip() for v in x if str(v).strip()]
        if x:
            return [str(x).strip()]
        return []

    return dict(
        summary=str(obj.get("summary", "")).strip(),
        completed=as_list(obj.get("completed", [])),
        learned=as_list(obj.get("learned", [])),
        open=as_list(obj.get("open", [])),
        next=str(obj.get("next", "")).strip(),
    )


def format_summary(s):
    lines = ["[cycle summary]", f"  summary: {s['summary']}"]
    for key in ("completed", "learned", "open"):
        if s[key]:
            lines.append(f"  {key}:")
            lines += [f"    - {x}" for x in s[key]]
    if s["next"]:
        lines.append(f"  next: {s['next']}")
    return "\n".join(lines)


def compact_prompt(records):
    lines = []
    for r in records:
        lines.append(f"[{r.get('id')}] ({r.get('kind')}) {r.get('text')}")
    joined = "\n".join(lines)
    return f"""You are compacting agent memory.
Summarize the following records into one durable note. Preserve concrete
decisions, facts, open questions, and any next goal. Do not invent results.

RECORDS:
{joined}

Reply with exactly ONE JSON object and nothing else:
{{
  "summary": "compact paragraph",
  "facts": ["durable facts"],
  "open": ["unfinished questions"],
  "next": "one next goal, or an empty string"
}}

Keep it under 120 words. No prose, no markdown fences.
Respond now with the JSON object.
"""


def parse_compact_summary(text):
    obj = _extract_json(text)

    def as_list(x):
        if isinstance(x, list):
            return [str(v).strip() for v in x if str(v).strip()]
        return [str(x).strip()] if x else []

    return dict(
        summary=str(obj.get("summary", "")).strip(),
        facts=as_list(obj.get("facts", [])),
        open=as_list(obj.get("open", [])),
        next=str(obj.get("next", "")).strip(),
    )


if __name__ == "__main__":
    import sys
    names = sys.argv[1].split(",") if len(sys.argv) > 1 else list(TOOLS)
    print(json.dumps(tool_specs(names), indent=1))
