#!/usr/bin/env python3
"""Certify the geometric-downcast composition as a chain of certified children.

The point is the seam: child 0 produces both routes (or the downcast/upcast
pair); child 1 consumes the seam values and forms the residual. The chain
re-runs each child on the chained payload and gates the final claim itself --
a child's verdict is cited, never inherited.
"""
import json
import os
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent


def find_repo() -> Path:
    p = HERE
    for _ in range(8):
        if (p / "src/bin/jotnar.rs").is_file() and (p / "Cargo.toml").is_file():
            return p
        p = p.parent
    raise SystemExit("cannot find the repo root; set JOTNAR_ROOT")


REPO = Path(os.environ.get("JOTNAR_ROOT") or find_repo())
OUT = Path(os.environ.get("JOTNAR_OUT") or REPO / "target" / "geometric-chain")
OUT.mkdir(parents=True, exist_ok=True)
BIN = os.environ.get("JOTNAR_MCP")
if not BIN:
    for c in (REPO / "target/release/jotnar-mcp-v2", REPO / "target/debug/jotnar-mcp-v2"):
        if c.is_file() and os.access(c, os.X_OK):
            BIN = str(c)
            break
if not BIN:
    raise SystemExit("jotnar-mcp-v2 not found: cargo build -p jotnar-mcp --bin jotnar-mcp-v2")


class Mcp:
    def __init__(self) -> None:
        env = dict(os.environ)
        env.update(JOTNAR_ROOT=str(REPO), JOTNAR_OUT=str(OUT), JOTNAR_TARGETS="nonfpu")
        self.p = subprocess.Popen(
            [BIN], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL, env=env, text=True, bufsize=1,
        )
        self.id = 0
        self._rpc("initialize", {"protocolVersion": "2024-11-05"})

    def _rpc(self, method: str, params: dict) -> dict:
        self.id += 1
        req = {"jsonrpc": "2.0", "id": self.id, "method": method, "params": params}
        self.p.stdin.write(json.dumps(req) + "\n")
        self.p.stdin.flush()
        while True:
            line = self.p.stdout.readline()
            if not line:
                raise SystemExit("mcp server closed")
            line = line.strip()
            if not line:
                continue
            v = json.loads(line)
            if v.get("id") == self.id:
                if "error" in v:
                    raise SystemExit(f"{method}: {v['error']}")
                return v

    def tool(self, name: str, args: dict) -> dict:
        v = self._rpc("tools/call", {"name": name, "arguments": args})
        res = v["result"]
        text = res["content"][0]["text"]
        if res.get("isError"):
            raise SystemExit(f"{name}: {text}")
        return json.loads(text)

    def close(self) -> None:
        self.p.stdin.close()
        self.p.wait(timeout=30)


def child(mcp: Mcp, name: str, listing: str, payload: str, outputs: list[str], invariant: str) -> str:
    decl = mcp.tool("declare", {"shape": "map", "invariant": invariant, "claims": []})
    run = mcp.tool("certify", {
        "name": name,
        "listing": (HERE / listing).read_text(),
        "payload": json.loads((HERE / payload).read_text()),
        "outputs": outputs,
        "declaration": decl["declaration"],
        "declaration_sha256": decl["declaration_sha256"],
        "targets": ["nonfpu"],
        "on_collision": "suffix",
    })
    if not run.get("ok"):
        raise SystemExit(f"child {name} did not certify: {json.dumps(run)[:400]}")
    return run["certificate"]


def chain(mcp: Mcp, name: str, first: str, second: str, inputs: dict, claim_id: str) -> dict:
    return mcp.tool("certify_chain", {
        "name": name,
        "on_collision": "suffix",
        "links": [{"certificate": first}, {"certificate": second, "inputs": inputs}],
        "claims": [{"id": claim_id, "left": "link1.R", "right": "link0.Z",
                    "predicate": "assert_zero"}],
    })


def main() -> int:
    mcp = Mcp()
    try:
        fold_ok = child(mcp, "geo-fold-ok", "fold_ab.asm", "fold.payload.json",
                        ["A", "B", "Z"], "phi^5 == phi^2 * phi^3 (both routes emitted)")
        fold_bad = child(mcp, "geo-fold-bad", "fold_bad.asm", "fold_bad.payload.json",
                         ["A", "B", "Z"], "control: phi^5 vs phi^3 (must not be equal)")
        rt = child(mcp, "geo-rt-seam", "rt_seam.asm", "rt.payload.json",
                   ["U", "Z"], "phi-block downcast/upcast, with a canonical zero")
        seam4 = child(mcp, "geo-seam4", "seam4.asm", "seam4.payload.json",
                      ["R"], "residual of two injected seam values")
        seam8 = child(mcp, "geo-seam8", "seam8.asm", "seam8.payload.json",
                      ["R"], "residual of two injected seam values")

        ok = chain(mcp, "geo-fold-chain-ok", fold_ok, seam4,
                   {"A": "link0.A", "B": "link0.B"}, "fold-law")
        bad = chain(mcp, "geo-fold-chain-bad", fold_bad, seam4,
                    {"A": "link0.A", "B": "link0.B"}, "fold-law")
        rt_chain = chain(mcp, "geo-rt-chain", rt, seam8,
                         {"A": "link0.U", "B": "link0.input.X"}, "roundtrip-law")
    finally:
        mcp.close()

    rows = [
        ("fold law (positive)", ok, "pass"),
        ("fold law (control)", bad, "fail"),
        ("round-trip seam", rt_chain, "pass"),
    ]
    failed = False
    for label, result, want in rows:
        got = result.get("verdict")
        status = "ok" if got == want else "UNEXPECTED"
        if got != want:
            failed = True
        print(f"{label:22s} verdict={got!s:6s} (want {want}) {status}")
        for c in result.get("claims", []):
            print(f"  claim {c.get('id')}: {c.get('status')}  left={c.get('left_hash')} right={c.get('right_hash')}")
        print(f"  certificate: {result.get('certificate')}")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
