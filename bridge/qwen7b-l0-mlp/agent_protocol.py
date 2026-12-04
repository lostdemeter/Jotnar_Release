#!/usr/bin/env python3
"""Fixed-format planner protocol, plan decomposition, and MCP-shaped tools.

Two planner calls:
  1. plan:     {"todo": ["subgoal 1", "subgoal 2", ...]}
  2. execute:  {"action": "next" | "tool" | "done",
                "instruction": "...",              # next
                "tool": {"name": "...", "arguments": {...}},  # tool
                "reason": "short"}

The loop owns the todo stack: it pops one subgoal per completed action, so the
planner cannot repeat the same instruction forever. The tool schema is the MCP
shape: name, description, input_schema.
"""
import ast
import json
import operator
from datetime import datetime, timezone

_BIN = {
    ast.Add: operator.add, ast.Sub: operator.sub,
    ast.Mult: operator.mul, ast.Div: operator.truediv,
    ast.FloorDiv: operator.floordiv, ast.Mod: operator.mod,
    ast.Pow: operator.pow,
}
_UN = {ast.UAdd: operator.pos, ast.USub: operator.neg}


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


def plan_prompt(goal, specs):
    return f"""You are the planner in a bounded agent loop.
GOAL: {goal}

Decompose the goal into 2-5 concrete subgoals, in order. Each subgoal must be
exactly one action: either a single tool call or one short instruction.
Use a tool only if it is in AVAILABLE TOOLS.

Rules:
- Produce at least 2 subgoals. Each "then" / "and then" clause is its own subgoal.
- A computation subgoal should name the tool; a reporting subgoal should say
  to explain or present the result.
- The last subgoal should present or explain the final answer.

Example:
GOAL: Compute (2+3)*4 with calc, then explain the result.
{{"todo": ["Compute (2+3)*4 with the calc tool", "Explain the result in one sentence"]}}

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


def planner_prompt(goal, todo, current, history, specs):
    return f"""You are the planner in a bounded agent loop.
GOAL: {goal}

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
    return f"""You are the executor in a bounded agent loop.
GOAL: {goal}

CONTEXT (recent actions and tool results):
{context}

INSTRUCTION: {instruction}

Answer directly and concisely. Do not say "Understood" or "I will", do not
repeat the instruction, and do not use chat role labels such as "assistant".
"""


if __name__ == "__main__":
    import sys
    names = sys.argv[1].split(",") if len(sys.argv) > 1 else list(TOOLS)
    print(json.dumps(tool_specs(names), indent=1))
