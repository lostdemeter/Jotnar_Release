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
  "action": "next" | "tool" | "done",
  "instruction": "required when action=next",
  "tool": {{"name": "...", "arguments": {{...}}}},
  "reason": "short"
}}

Rules:
- action=next: the executor performs the instruction.
- action=tool: run one tool; arguments must match input_schema.
- action=done: the current subgoal is already satisfied; skip it.
- Do not repeat an instruction that is already in the transcript.
- If the CURRENT SUBGOAL asks to explain, describe, present, or write, use
  action=next, not a tool.
- If the needed tool result is already in the TRANSCRIPT, do not call the tool
  again; use action=next and refer to the result.
- Use remember when a fact or decision must survive into the next cycle.
- One JSON object only. No prose, no markdown fences.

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
    if action not in ("next", "tool", "done"):
        return None, f"bad action {action!r}"
    reason = obj.get("reason", "")
    if not isinstance(reason, str):
        reason = str(reason)
    if action == "next":
        instruction = obj.get("instruction")
        if not isinstance(instruction, str) or not instruction.strip():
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
