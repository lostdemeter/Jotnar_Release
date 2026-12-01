#!/usr/bin/env python3
"""Generated manual artifacts must agree with the register source.

The Rust gate (`tests/registry_docs.rs`) already binds the registry to
`manual/data/ops.tsv` and to the generated HTML/PDF. This checker is the
repo-level, corruption-friendly companion used by `scripts/laws.sh`: it takes
paths, so the law's negative control can point it at a deliberately stale copy.

It is not a second source of truth. The count comes from the TSV; the HTML and
PDF are checked against it.
"""
from __future__ import annotations

import argparse
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path


def tsv_count(path: Path) -> int:
    return sum(1 for line in path.read_text(encoding="utf-8").splitlines() if line.strip())


def html_rows(path: Path) -> int:
    return path.read_text(encoding="utf-8").count('class="op-name"')


def pdf_text(path: Path) -> str:
    out = subprocess.run(
        ["pdftotext", str(path), "-"], capture_output=True, text=True
    )
    if out.returncode != 0:
        raise SystemExit(f"pdftotext failed on {path}: {out.stderr.strip()}")
    return out.stdout


def pdf_pages(path: Path) -> int:
    out = subprocess.run(["pdfinfo", str(path)], capture_output=True, text=True)
    if out.returncode != 0:
        raise SystemExit(f"pdfinfo failed on {path}: {out.stderr.strip()}")
    for line in out.stdout.splitlines():
        if line.startswith("Pages:"):
            return int(line.split()[-1])
    raise SystemExit("pdfinfo produced no Pages line")


def documented_pages(path: Path) -> int:
    m = re.search(r"(\d+)\s+pages", path.read_text(encoding="utf-8"))
    if not m:
        raise SystemExit(f"{path} states no page count")
    return int(m.group(1))


def tsv_names(path: Path) -> set[str]:
    return {
        line.split("\t", 1)[0].strip()
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    }


def html_names(path: Path) -> set[str]:
    text = path.read_text(encoding="utf-8")
    return {
        m.group(1).strip()
        for m in re.finditer(r'class="op-name"[^>]*>([^<]+)<', text)
    }


def check(root: Path, html: Path, tsv: Path, pdf: Path, readme: Path, check_git: bool) -> list[str]:
    errors: list[str] = []
    names = tsv_names(tsv)
    n = len(names)
    if n == 0:
        errors.append(f"{tsv} has no register rows")
    rows = html_rows(html)
    if rows != n:
        errors.append(f"{html} renders {rows} op rows, TSV has {n}")
    rendered = html_names(html)
    if rendered and rendered != names:
        missing = sorted(names - rendered)
        extra = sorted(rendered - names)
        if missing:
            errors.append(f"{html} is missing {len(missing)} register name(s): {missing[:5]}")
        if extra:
            errors.append(f"{html} renders {len(extra)} name(s) not in the TSV: {extra[:5]}")
    text = pdf_text(pdf)
    if f"THE {n}-MNEMONIC REGISTER" not in text:
        errors.append(f"{pdf} cover does not state the {n}-mnemonic register")
    for marker in ("T2CONST", "T2IDX"):
        if marker not in text:
            errors.append(f"{pdf} register does not render {marker}")
    pages = pdf_pages(pdf)
    want_pages = documented_pages(readme)
    if pages != want_pages:
        errors.append(f"{pdf} has {pages} pages, README documents {want_pages}")
    if check_git:
        # Generated output is committed output. A dirty manual/out is either an
        # unregenerated edit or a hand edit; both fail this law.
        out = subprocess.run(
            ["git", "status", "--porcelain", "--", "manual/out"],
            cwd=root, capture_output=True, text=True,
        )
        if out.returncode != 0:
            errors.append(f"git status failed: {out.stderr.strip()}")
        elif out.stdout.strip():
            errors.append(
                "manual/out is dirty; regenerate from the press and commit the result, "
                "or revert the hand edit:\n" + out.stdout.strip()
            )
    return errors


def corrupt_selftest(root: Path, tsv: Path, pdf: Path, readme: Path) -> int:
    """Corrupt an HTML copy and prove the checker rejects it (exit 0 if caught)."""
    src = root / "manual/out/manual.html"
    with tempfile.TemporaryDirectory(prefix="jotnar-law-") as td:
        bad = Path(td) / "manual.html"
        shutil.copyfile(src, bad)
        text = bad.read_text(encoding="utf-8")
        bad.write_text(text.replace('class="op-name"', 'class="op-nam"', 1), encoding="utf-8")
        errors = check(root, bad, tsv, pdf, readme, check_git=False)
        if not errors:
            print("NEGATIVE CONTROL FAILED: a dropped HTML row was accepted", file=sys.stderr)
            return 1
        print("negative control ok: " + errors[0])
    return 0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=None, help="repo root (default: parent of laws/)")
    ap.add_argument("--html", default=None)
    ap.add_argument("--tsv", default=None)
    ap.add_argument("--pdf", default=None)
    ap.add_argument("--readme", default=None)
    ap.add_argument("--no-git", action="store_true")
    ap.add_argument("--corrupt", action="store_true", help="run the negative control")
    args = ap.parse_args()

    root = Path(args.root).resolve() if args.root else Path(__file__).resolve().parents[2]
    tsv = Path(args.tsv) if args.tsv else root / "manual/data/ops.tsv"
    html = Path(args.html) if args.html else root / "manual/out/manual.html"
    pdf = Path(args.pdf) if args.pdf else root / "manual/out/jotnar-field-manual.pdf"
    readme = Path(args.readme) if args.readme else root / "README.md"

    if args.corrupt:
        return corrupt_selftest(root, tsv, pdf, readme)

    errors = check(root, html, tsv, pdf, readme, check_git=not args.no_git)
    if errors:
        for e in errors:
            print(f"FAIL: {e}", file=sys.stderr)
        return 1
    print(f"ok: {tsv_count(tsv)} register rows; HTML/PDF agree")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
