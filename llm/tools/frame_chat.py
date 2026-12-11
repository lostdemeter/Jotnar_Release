#!/usr/bin/env python3
"""Render a prompt through the model's native chat template, when asked.

The navigation/schema tools were written against `sm.make_prompt`, i.e. a raw completion prefix
(`<question>\\nWrite one line of Python: print(`). That is *not* how an instruction-tuned model is
meant to be queried, and different families react differently: Qwen-2.5-Instruct mostly complies,
Mistral-Instruct-v0.2 emits prose or a comprehension. A cross-model comparison that keeps the raw
prefix confounds model with output format.

`--chat` renders the same user content through `tokenizer.apply_chat_template(..., add_generation_prompt=True)`
and asks for one line of Python. It changes the realization (instruction-following, not prefix
completion), so results are labelled `chat` and never pooled with the raw-prefix run.

This is not a grader. Grading stays `fcr.parse_expr` + `fcr.safe_eval`.
"""
from __future__ import annotations


def has_template(tok) -> bool:
    return bool(getattr(tok, "chat_template", None))


def render(tok, user: str, chat: bool) -> str:
    if not chat:
        raise ValueError("render(chat=False) is not used; the caller keeps sm.make_prompt")
    if not has_template(tok):
        raise ValueError("tokenizer has no chat_template")
    return tok.apply_chat_template(
        [{"role": "user", "content": user}], tokenize=False, add_generation_prompt=True)


def direct_user(q: str) -> str:
    return (q + "\nReply with exactly one line of Python of the form print(<expression>), "
            "using only numbers and the operators + - * / // % ( ). "
            "Do not use variables, loops, or comprehensions.")


def pick_user(q: str) -> str:
    return (q + "\nWhich of the three consecutive integers does the question ask for? "
            "Answer with exactly one of: smallest, middle, largest.")


def adjust_user(q: str, w: str) -> str:
    return (q + "\nThe middle of the three consecutive integers is the sum divided by 3. "
            f"To get the {w} from the middle, what integer do you add? "
            "Answer with one integer (for example -1, 0, or 1).")
