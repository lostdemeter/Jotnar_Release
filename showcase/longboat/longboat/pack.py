# SPDX-License-Identifier: GPL-3.0-only
"""Gate packs: a portable, checkable bundle of tasks for a gate.

A pack is the unit worth distributing. Not weights, and not a checkpoint: a
small directory of listings, the payloads they need, the hashes each run must
produce, and the identity of the gate that produced those hashes.

Why the gate identity is part of it: a certificate says what it says about the
toolchain that made it. Two builds of the same project with different op
registries are different machines, and a hash recorded against one is a claim
about that one. So a pack pins what it needs and refuses, rather than
pretending a hash is a universal constant.

Layout:

    mypack/
      pack.json
      listings/*.asm
      payloads/*.json          (may be external; hashes are still mandatory)
      certificates/*.json      (optional provenance)

`verify()` runs each listing through a live gate and compares `exact_hash` per
output. File hashes are checked first, so a payload that changed underneath the
pack fails loudly instead of producing a confusing mismatch.

Honesty rules enforced here:
  * a missing external payload is SKIP, and the pack verdict is `incomplete`;
  * a hash mismatch is FAIL, never a warning;
  * a gate version mismatch is a warning unless --strict, because the pack
    cannot prove the registry matches, only report what it recorded.
"""
import hashlib
import json
import shutil
import time
from pathlib import Path

SCHEMA = 1


class PackError(Exception):
    pass


def _sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def load(pack_dir):
    # Resolve: the gate runs with its own cwd, so a relative listing path would
    # be resolved against that cwd rather than against the pack.
    p = Path(pack_dir).expanduser().resolve()
    pf = p / "pack.json"
    if not pf.is_file():
        raise PackError(f"no pack.json in {p}")
    try:
        pack = json.loads(pf.read_text())
    except Exception as e:  # noqa: BLE001
        raise PackError(f"pack.json is not valid JSON: {e}") from e
    pack["_dir"] = str(p)
    return pack


def problems(pack):
    """Structural validation. An empty list means the pack is well formed."""
    out = []
    if pack.get("schema") != SCHEMA:
        out.append(f"schema {pack.get('schema')!r} != {SCHEMA}")
    for key in ("name", "version", "tests"):
        if not pack.get(key):
            out.append(f"missing {key!r}")
    tests = pack.get("tests") or []
    if not isinstance(tests, list):
        return out + ["tests must be a list"]
    seen = set()
    for i, t in enumerate(tests):
        tid = t.get("id")
        if not tid:
            out.append(f"tests[{i}] has no id")
        elif tid in seen:
            out.append(f"duplicate test id {tid!r}")
        else:
            seen.add(tid)
        if not t.get("listing"):
            out.append(f"tests[{i}] has no listing")
        if not (t.get("expect") or {}):
            out.append(f"tests[{i}] has no expected hashes")
        if not t.get("outputs"):
            out.append(f"tests[{i}] has no outputs")
    if not (pack.get("requires") or {}).get("gate"):
        out.append("missing requires.gate (what gate is this pack for?)")
    return out


def _resolve_payload(pack_dir, spec):
    """Return (path or None, status, note).

    spec is either a relative path string, or an object with path/sha256 and
    optional external: true. External payloads are allowed to be absent; that is
    a SKIP, not a pass.
    """
    base = Path(pack_dir)
    if isinstance(spec, str):
        p = base / spec
        return (p if p.is_file() else None,
                "present" if p.is_file() else "missing", "")
    p = base / spec["path"]
    if p.is_file():
        return p, "present", ""
    if spec.get("external"):
        return None, "skip", spec.get("hint", "external payload not present")
    return None, "missing", ""


def check_files(pack):
    """Static checks: files present and matching their recorded sha256.

    This is what `install` can do without a gate. A swapped listing is caught
    here; a swapped payload is caught only when it is present.
    """
    base = Path(pack["_dir"])
    out = []
    for t in pack["tests"]:
        lp = base / t["listing"]
        if not lp.is_file():
            out.append(f"{t['id']}: listing missing: {t['listing']}")
            continue
        want = (t.get("sha256") or {}).get("listing")
        if want and _sha256(lp) != want:
            out.append(f"{t['id']}: listing sha256 mismatch")
        if t.get("payload"):
            p, state, _ = _resolve_payload(base, t["payload"])
            if p is not None:
                wp = (t.get("sha256") or {}).get("payload")
                if wp and _sha256(p) != wp:
                    out.append(f"{t['id']}: payload sha256 mismatch")
    return out


def verify(pack_dir, client, strict=False):
    """Run every test through `client` (an initialised MCPClient).

    Returns a report dict. Never raises for a task failure; raises PackError for
    a malformed pack.
    """
    pack = load(pack_dir)
    probs = problems(pack)
    if probs:
        raise PackError("malformed pack: " + "; ".join(probs))

    base = Path(pack["_dir"])
    gate = (pack.get("requires") or {}).get("gate") or {}
    live_name = getattr(client, "server", "") or ""
    live_ver = getattr(client, "server_version", "") or ""
    report = {"pack": pack["name"], "version": pack["version"],
              "gate": {"required": gate,
                       "live": f"{live_name} {live_ver}".strip(),
                       "version_mismatch": None},
              "tests": [], "summary": None}

    want = str(gate.get("mcp_version") or "")
    if want and live_ver and want != live_ver:
        report["gate"]["version_mismatch"] = (
            f"pack wants {want}, live gate reports {live_ver!r}")

    for t in pack["tests"]:
        rec = {"id": t["id"], "status": "fail", "notes": []}

        # 1. files, by hash
        lp = base / t["listing"]
        if not lp.is_file():
            rec["notes"].append(f"listing missing: {lp}")
            report["tests"].append(rec)
            continue
        want_l = (t.get("sha256") or {}).get("listing")
        if want_l:
            got = _sha256(lp)
            if got != want_l:
                rec["notes"].append(f"listing sha256 {got[:16]} != {want_l[:16]}")
                report["tests"].append(rec)
                continue

        payload_path, pstate, pnote = _resolve_payload(
            base, t["payload"]) if t.get("payload") else (None, "none", "")
        if pstate == "skip":
            rec["status"] = "skip"
            rec["notes"].append(pnote)
            report["tests"].append(rec)
            continue
        if pstate == "missing":
            rec["notes"].append(f"payload missing: {t['payload']}")
            report["tests"].append(rec)
            continue
        if payload_path is not None:
            want_p = (t.get("sha256") or {}).get("payload")
            if want_p:
                got = _sha256(payload_path)
                if got != want_p:
                    rec["notes"].append(
                        f"payload sha256 {got[:16]} != {want_p[:16]}")
                    report["tests"].append(rec)
                    continue

        # 2. the run, against the live gate
        args = {"listing_path": str(lp), "outputs": list(t["outputs"])}
        if payload_path is not None:
            args["payload_path"] = str(payload_path)
        res = client.call("run", args)
        if res["isError"]:
            rec["notes"].append("gate error: " + res["text"][:200])
            report["tests"].append(rec)
            continue
        try:
            out = json.loads(res["text"])
        except Exception:
            rec["notes"].append("gate returned non-JSON")
            report["tests"].append(rec)
            continue

        bad = []
        for name, want_hash in t["expect"].items():
            got_hash = ((out.get("streams") or {}).get(name) or {}).get("exact_hash")
            if got_hash != want_hash:
                bad.append(f"{name}: got {got_hash}, want {want_hash}")
        if bad:
            rec["notes"].extend(bad)
        else:
            rec["status"] = "pass"
        report["tests"].append(rec)

    s = {"pass": 0, "fail": 0, "skip": 0}
    for r in report["tests"]:
        s[r["status"]] += 1
    if s["fail"]:
        verdict = "fail"
    elif s["skip"]:
        verdict = "incomplete"
    else:
        verdict = "pass"
    if report["gate"]["version_mismatch"] and strict:
        verdict = "fail"
    report["summary"] = {"counts": s, "verdict": verdict}
    return report


def _artifact(cert, role):
    for a in cert.get("artifacts") or []:
        if a.get("role") == role:
            return a
    return None


def _outputs_from_cert(cert):
    """Stream names recovered from the recorded non-fpu output planes.

    The sealed certificate does not store the exact_hash values (it records that
    a falsifier was caught by them), so build captures them from a live gate.
    """
    names = []
    for a in cert.get("artifacts") or []:
        if a.get("role") != "nonfpu-output":
            continue
        parts = Path(str(a.get("path") or "")).name.split(".")
        if len(parts) >= 4 and parts[0] == "parity" and parts[1] == "out":
            n = parts[2]
            if n not in names:
                names.append(n)
    return names


def build(run_dir, out_dir, client, name=None, version="1.0.0",
          payload_copy=False, allow_toolchain_mismatch=False,
          description=None):
    """Turn a certified run directory into a pack.

    Requires a live gate: the expected hashes are captured by re-running the
    listing here, so a pack never claims a hash nobody on this machine observed.
    Refuses a certificate whose verdict is not `pass`, and refuses a toolchain
    mismatch unless explicitly allowed, because the hashes are only meaningful
    under the identity that produced them.
    """
    run = Path(run_dir).expanduser().resolve()
    cert_path = run / "certificate.json"
    if not cert_path.is_file():
        raise PackError(f"no certificate.json in {run}: build needs a certified run")
    cert = json.loads(cert_path.read_text())

    verdict = cert.get("verdict")
    if verdict != "pass":
        raise PackError(
            f"refusing to build a pack from a certificate with verdict "
            f"{verdict!r}: a pack asserts expected hashes, so it needs a "
            f"passing run")

    listing_src = run / "listing.asm"
    if not listing_src.is_file():
        raise PackError(f"no listing.asm in {run}")
    listing_sha = _sha256(listing_src)
    art = _artifact(cert, "listing")
    if art and art.get("sha256") and art["sha256"] != listing_sha:
        raise PackError(
            f"listing.asm sha256 {listing_sha[:16]} does not match the "
            f"certificate {art['sha256'][:16]}")

    # Prefer the payload the operator supplied (recorded as host-asset), which
    # is the human-facing form; fall back to the gate's own serialisation.
    payload_src, payload_kind = None, None
    for a in cert.get("artifacts") or []:
        if str(a.get("role", "")).startswith("host-asset"):
            p = Path(str(a.get("path") or ""))
            if p.is_file():
                payload_src, payload_kind = p, "host-asset"
                break
    if payload_src is None:
        p = run / "payload.json"
        if p.is_file():
            payload_src, payload_kind = p, "run-payload"
    if payload_src is None:
        raise PackError("no payload available (neither host-asset nor payload.json)")
    payload_sha = _sha256(payload_src)

    outputs = _outputs_from_cert(cert) or ["OUT"]
    tool = cert.get("toolchain") or {}
    want_ver = str(tool.get("mcp_version") or "")
    live_ver = getattr(client, "server_version", "") or ""
    if want_ver and live_ver and want_ver != live_ver and not allow_toolchain_mismatch:
        raise PackError(
            f"toolchain mismatch: certificate was produced by mcp_version "
            f"{want_ver!r}, live gate reports {live_ver!r}. These hashes are a "
            f"claim about {want_ver!r}. Pass --allow-toolchain-mismatch to "
            f"record the mismatch in the pack instead of refusing.")

    # capture the hashes from this gate
    res = client.call("run", {"listing_path": str(listing_src),
                              "payload_path": str(payload_src),
                              "outputs": outputs})
    if res["isError"]:
        raise PackError("gate refused the run: " + res["text"][:300])
    out = json.loads(res["text"])
    expect = {}
    for n in outputs:
        h = ((out.get("streams") or {}).get(n) or {}).get("exact_hash")
        if not h:
            raise PackError(f"gate returned no exact_hash for output {n!r}")
        expect[n] = h

    # write the pack
    dest = Path(out_dir).expanduser().resolve()
    (dest / "listings").mkdir(parents=True, exist_ok=True)
    slug = (name or cert.get("id") or run.name).replace("/", "-")
    listing_name = f"{slug}.asm"
    shutil.copyfile(listing_src, dest / "listings" / listing_name)

    payload_rel = f"payloads/{payload_src.name}"
    if payload_copy:
        (dest / "payloads").mkdir(parents=True, exist_ok=True)
        shutil.copyfile(payload_src, dest / payload_rel)

    claims = cert.get("claims") or []
    primary = claims[0] if claims else {}
    entry = {
        "id": "run",
        "listing": f"listings/{listing_name}",
        "payload": {"path": payload_rel,
                    "external": not payload_copy,
                    "hint": ("" if payload_copy else
                             f"{payload_src.stat().st_size} bytes ({payload_kind}); "
                             f"place the same bytes at {payload_rel} and the "
                             f"sha256 check will confirm them")},
        "outputs": list(outputs),
        "expect": expect,
        "sha256": {"listing": listing_sha, "payload": payload_sha},
    }
    if primary:
        entry["claim"] = {
            "kind": "acceptance" if "bound" in primary else "exact",
            "stream": primary.get("stream"),
            "bound": primary.get("bound"),
            "source": primary.get("bound_source"),
        }

    pack = {
        "schema": SCHEMA,
        "name": slug,
        "version": version,
        "created": int(time.time()),
        "description": description or (
            f"Built from {run.name}. Verdict {verdict}. "
            f"{len(claims)} declared claim(s)."),
        "requires": {"gate": {
            "name": getattr(client, "server", "") or "jotnar",
            "mcp_version": live_ver or want_ver,
            "jotnar_commit": tool.get("jotnar_commit"),
            "registry_count": tool.get("registry_count"),
            "registry_sha256": tool.get("registry_sha256"),
            "note": ("hashes captured from the live gate at build time; "
                     "registry fields are provenance and are not verified "
                     "by verify()"),
            "toolchain_mismatch": (None if want_ver == live_ver else
                                   f"certificate {want_ver!r} vs live {live_ver!r}"),
        }},
        "provenance": {
            "run_dir": str(run),
            "certificate": "certificate.json",
            "certificate_sha256": _sha256(cert_path),
            "lane": cert.get("lane"),
            "claim_ids": [c.get("id") for c in claims],
            "proves": cert.get("proves"),
            "does_not_prove": cert.get("does_not_prove"),
            "assumptions": cert.get("assumptions"),
            "payload_source": payload_kind,
        },
        "tests": [entry],
    }
    (dest / "pack.json").write_text(json.dumps(pack, indent=1) + "\n")
    return pack, dest


def summarise(report):
    g = report["gate"]
    lines = [f"pack {report['pack']} {report['version']}",
             f"gate required {g['required'].get('mcp_version')!r} "
             f"live {g['live']!r}"]
    if g["version_mismatch"]:
        lines.append("  WARNING: " + g["version_mismatch"])
    lines.append("")
    for r in report["tests"]:
        lines.append(f"  {r['status'].upper():<5} {r['id']}")
        for n in r["notes"]:
            lines.append(f"        {n}")
    c = report["summary"]["counts"]
    lines.append("")
    lines.append(f"pass {c['pass']}  fail {c['fail']}  skip {c['skip']}")
    lines.append("verdict: " + report["summary"]["verdict"].upper())
    return "\n".join(lines)
