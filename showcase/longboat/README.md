# Longboat

> Showcase application in the Jotnar release tree. Longboat is self-contained
> under `showcase/longboat/` and is not a Jotnar listing, certificate, or
> language claim; it is an HTTP front end that routes requests to a live gate.

An OpenAI-compatible endpoint where numerical claims go to a gate instead of
to the model's imagination.

Longboat sits between an OpenAI client and a chat model. The client speaks the
ordinary `/v1/chat/completions` protocol, so nothing on the outside has to
change. Inside, Longboat runs the model in an agent loop that can call a
Jotnar MCP server (a typed-stream dataflow engine with its own gate), and every
response carries a `jotnar` object naming what actually happened:

```json
{"jotnar": {"mode": "exact", "verdict": "pass",
            "reason": "every gate call returned ok=true: run",
            "tools": [{"tool": "run", "ok": true}],
            "record": "/jotnar/turns/turn-c86b1e5db9"}}
```

The model plans. The gate decides. The response says which.

## What this is not

Longboat does **not** make a model's weights geometric. A model served through
Longboat is still an ordinary model; its prose is still its prose. What changes
is that a request *can* be routed to an exact dataflow engine and end in a
verdict instead of a sentence. If the gate did not run, the verdict is
`unverified` — always, by construction.

Read the `jotnar` object, not the `content`. The two frequently disagree, and
the `jotnar` object is the one that was checked.

## Lanes

Advertised as separate model ids so the caller chooses the guarantee:

| model id | what runs | verdict |
|---|---|---|
| `<model>@passthrough` | the model only | `unverified`, always |
| `<model>@agent` | model + gate tools | derived from the gate's `ok` fields |
| `<model>@exact` | caller supplies the graph | `pass`, or **HTTP 422** with the gate's error |

`exact` never synthesises a graph. If you do not send `listing_path`, you get a
400 telling you so.

## Install

From the repository root:

```sh
cd showcase/longboat
pip install -e .            # no runtime dependencies; Python >= 3.10
```

The unit tests need no model, gate, or GPU:

```sh
./scripts/check.sh          # compileall + unittest
```

You also need a Jotnar gate binary and a reachable model. For the gate:

```sh
--mcp ~/longboat/bin/jotnar-mcp-v2 --root ~/longboat/jotnar-root
```

For the model, anything that speaks Ollama's HTTP API.

## Run

```sh
python -m longboat.server \
  --backend ollama \
  --ollama-model qwen4:35b-a3b \
  --mcp ~/longboat/bin/jotnar-mcp-v2 \
  --root ~/longboat/jotnar-root \
  --port 8099
```

Then, with the official SDK — no custom client, nothing that knows Jotnar
exists:

```python
from openai import OpenAI

client = OpenAI(base_url="http://127.0.0.1:8099/v1", api_key="not-needed")

r = client.chat.completions.create(
    model="qwen4:35b-a3b@exact",
    messages=[{"role": "user", "content": "run it"}],
    extra_body={
        "mode": "exact",
        "listing_path": "/abs/path/listing.asm",
        "payload_path": "/abs/path/payload.json",
        "outputs": ["OUT", "D"],
    },
)
print(r.choices[0].message.content)   # the gate's JSON
print(r.model_dump()["jotnar"])       # the verdict
```

A failing gate raises `UnprocessableEntityError` (422) and the body carries the
gate's own text. That is deliberate: a caller should not be able to read a
refusal as a success.

See `examples/` for a runnable SDK client and curl equivalents.

## Point it at a model

A model is usable here when it reliably emits one parseable `CALL` line, calls
the right tool, and does not claim success after a refusal. That is measurable,
so Longboat measures it instead of assuming it:

```sh
longboat-doctor \
  --ollama-model qwen4:35b-a3b \
  --mcp ~/longboat/bin/jotnar-mcp-v2 --root ~/longboat/jotnar-root \
  --save-profile qwen4
```

```
canary   tool    expect  got     result
accept   check   ok      ok      PASS
refuse   check   fail    fail    PASS
verify   verify  ok      ok      PASS

conformance 3/3 (100%)
profile saved: ~/.config/longboat/profiles/qwen4.json
```

Exit codes: `0` all canaries passed, `1` a canary failed, `2` the gate or the
model is unreachable. The canaries are scored from the gate's output, so a model
that says "the gate passed" without calling it scores zero.

Serve the measured configuration by name:

```sh
python -m longboat.server --profile qwen4 --port 8099
```

`/health` then reports the profile and its measured conformance, so an operator
can see whether the model behind the endpoint was ever tested.

This is calibration, not training. No fine-tuning, no bespoke checkpoint: a
portable JSON file that records which model, which settings, and what was
measured. A profile is the distributable artifact; it is small enough to review.

## Gate packs

A profile records *what a model can do*. A pack records *what a gate must
produce*, and that is the thing worth distributing.

A pack is a small directory: listings, the payloads they need, the hashes each
run must produce, and the identity of the gate that produced them.

```
examples/pack-qwen4-shexp/
  pack.json
  listings/shexp-l0.asm
```

```json
{"schema": 1, "name": "qwen4-shexp-l0", "version": "1.0.0",
 "requires": {"gate": {"mcp_version": "0.1.0", "jotnar_commit": "ee49a0be594b",
                       "registry_sha256": "b0a94f8e…"}},
 "tests": [{"id": "shexp_l0", "listing": "listings/shexp-l0.asm",
            "payload": {"path": "payloads/payload512_ref.json", "external": true},
            "outputs": ["OUT", "D"],
            "expect": {"OUT": "5a31bb0271b204cc", "D": "daba5bc5d66229ce"},
            "sha256": {"listing": "3a674f03…", "payload": "c2fa7090…"}}]}
```

```sh
longboat-pack info   examples/pack-qwen4-shexp
longboat-pack verify examples/pack-qwen4-shexp --mcp ~/longboat/bin/jotnar-mcp-v2
```

```
gate required '0.1.0' live 'jotnar 0.1.0'
  PASS  shexp_l0
verdict: PASS
```

```sh
# a certified run becomes a pack; no hand-written manifest
longboat-pack build runs/qwen4-shexp-l0-residual --out packs/shexp-l0 --version 1.0.0
```

```
built packs/shexp-l0
  name     qwen4-shexp-l0 1.0.0
  outputs  ['OUT', 'D']
           OUT = 5a31bb0271b204cc
           D = daba5bc5d66229ce
  payload  payloads/payload512_ref.json (external=True)
```

`build` needs a live gate, and that is deliberate: the sealed certificate does
not store the `exact_hash` values — it records that a falsifier was *caught by*
them — so the hashes are captured by re-running the listing here. A pack never
claims a hash nobody on this machine observed.

It refuses two things:

- a certificate whose verdict is not `pass` (a pack asserts expected hashes, so
  a negative run cannot produce one);
- a toolchain mismatch, because a hash captured under one gate version is a
  claim about that version. `--allow-toolchain-mismatch` records the mismatch in
  the pack instead of refusing.

Three outcomes, and the difference between them is the point:

| situation | status | exit |
|---|---|---|
| every run reproduces its recorded hash | `PASS` | 0 |
| a file changed, or a run produced another hash | `FAIL` | 1 |
| an external payload (weights) is absent | `INCOMPLETE` | 2 |

An absent payload is **not** a pass. That is why `external: true` exists rather
than shipping 60 MB of planes in a git repo: the pack carries the hash and the
operator supplies the bytes, and the hash decides whether they were the right
ones.

**Why the gate identity is in the pack.** A certificate says what it says about
the toolchain that produced it; two builds with different op registries are
different machines, and a hash is a claim about one of them. `verify` checks the
live `mcp_version` and reports a mismatch. The registry hash is recorded as
provenance and labelled as such — this version does not prove it, and does not
pretend to.



### Who says so

A pack asserts hashes. A signature says *who* asserted them. Longboat uses your
existing SSH key — no new key format, no new keyring, no new dependency.

```sh
# sign (writes pack.json.sig next to it)
longboat-pack sign packs/shexp-l0 --key ~/.ssh/id_ed25519

# install, refusing anything unsigned
longboat-pack install packs/shexp-l0.tar.gz \
    --allowed-signers maintainers.txt \
    --dest ~/.local/share/longboat/packs
```

`allowed_signers` is OpenSSH's own format, so it can be shared with git or ssh:

```text
alice ssh-ed25519 AAAAC3NzaC1lZDI1NTE5AAAAI...
```

`verify` accepts `--allowed-signers FILE` and `--require-signature` too, so the
same trust file can gate a manual check.

| situation | result |
|---|---|
| unsigned pack, no opt-out | **refused** (`--allow-unsigned` is the explicit opt-out, and says so in its output) |
| `pack.json` changed after signing | signature fails |
| listing swapped inside an otherwise valid archive | file hash fails, install stops |
| archive member escapes the extraction directory | refused **before** extraction |
| already installed | refused |

The layering is what makes it work: the signature covers `pack.json` exactly;
`pack.json` records the sha256 of every listing and payload; so signing the
manifest transitively pins the contents without a per-file signature.

Scope, stated plainly: a signature attests that a key holder produced this
manifest. It says nothing about the gate, the model, or whether the hashes are
correct — that is what `verify` does, against a live gate.

## What v1 deliberately does not do

**It does not convert weights.** Turning a checkpoint into Jotnar typed streams
is deterministic but architecture-specific and expensive — Qwen4 alone needs an
adapter for a hybrid SSM/attention MoE and emits planes roughly an order of
magnitude larger than the quantised source. That work belongs in the Jotnar
runtime, not in an HTTP shim, and shipping it before the gate is boringly
reliable would produce a "just works" that doesn't.

What v1 provides is the other half: any model you can serve becomes a usable
front end, with its competence *measured* rather than assumed. Conversion can
arrive later behind the same interface, and an architecture adapter is itself a
code-generation task with a check — which is exactly the loop Longboat runs.

## The verdict rule

```python
gate = [c for c in calls if c["server"] == "jotnar" and c["tool"] in GATE_TOOLS]
if not gate:            return "unverified", "no gate tool was called"
if any(ok is False):    return "fail", "gate returned ok=false for: ..."
if all(ok is True):     return "pass", "every gate call returned ok=true: ..."
return "unverified", "gate output was not parseable"
```

That function reads only the gate's `ok` fields. It never looks at the model's
words. If you change one thing in this repository, do not change that.

## Endpoints

| method | path | purpose |
|---|---|---|
| GET | `/health` | liveness, backend, model, gate binary |
| GET | `/v1/models` | one id per lane |
| POST | `/v1/chat/completions` | the OpenAI surface, plus `mode` |
| GET | `/jotnar/turns/<id>` | the full record for one turn |

Non-standard request fields: `mode`, `listing_path`, `payload_path`, `outputs`,
`gate_tool`, `steps`, `require`. Send them via `extra_body` in the SDK.

## Status

Baseline, working, and narrow. Known limits, stated rather than implied:

- **No weight conversion.** See "What v1 deliberately does not do" above.
- **Streaming is a single chunk** holding the whole message. OpenAI clients
  parse it correctly; they do not get partial output, and no step-level events
  are emitted.
- **Concurrency is measured at small scale.** 8 simultaneous `exact` requests
  against a 2-worker pool: 8/8 correct, 12.5 s wall; with 4 workers, 6.5 s.
  Agent mode, 4 simultaneous: 4/4 correct. Beyond a handful of concurrent
  requests, and under a slow model, it is unmeasured.
- **The native token lane** (`--backend jotnar`) lives outside this repository.
  Only the Ollama lane ships here.
- **`pass` covers the gate calls in that turn.** It is not a statement about
  the model or its prose.
- **Conformance is three canaries.** It catches a model that cannot hold the
  protocol; it does not establish competence on unseen prompts.

## Licence

GNU General Public License v3.0. See `LICENSE`.
