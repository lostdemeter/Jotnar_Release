# frame-harvest MCP — separate discovery server

A **separate** MCP server for LLM frame discovery. It is deliberately not the Jotnar
MCP (which is exact geometric assembly): this wraps the empirical frame pipeline as
agent tools. Thresholds, held-out splits, and nulls live inside the scripts, so an agent
calling these tools **cannot move the bar or cherry-pick a split**.

## Tools

- `frame_models()` — registry (key → HF id) and the atlas frames.
- `frame_atlas(model)` — directions × decisions cross-effect matrix + diagonal
  dominance (runs `negation_certify_atlas.py`).
- `frame_certify(model, carriers, folds, layer_frac)` — pre-registered (frame, framing)
  pair, out-of-fold pass rate per carrier (runs `negation_certify_prereg.py`).
- `frame_explain(model)` — politeness coherence/transfer/snr per layer (representation
  vs control).
- `frame_site_sweep(model, layers)` — negation site/layer sweep (mean vs last-token).
- `frame_two_site(model, layers)` — two-site negation composition + controls.
- `frame_discover(model, frame, layer)` — auto-discovery: the audited portfolio loop for a
  style frame (candidate designs → gate each → audit → propose next).
- `frame_surface(model)` — control surface: each axis's effect (own decision) + leak
  (coupling) + certified realizations + alpha calibration (linear ceiling, crossover) +
  pair composition verdicts; writes `SURFACE_<model>.md`.
- `frame_calibrate(model)` — alpha dose-response per axis: linear slope, linear regime,
  crossover alpha, saturation ratio.
- `frame_steer(model)` — generation steering gate: content vs design direction vs null on
  free generation; per-frame verdict (content_control / design_control / both / none).
- `frame_wbp(model, goal1, goal2, rotations=0)` — WBP slice for the composition wall:
  residual peel (AR) + held-out selection over interaction features (additive / product
  `v_f∘v_s` / product-gain / Hadamard-rotated products) with a decoy; verdict wall-broken vs
  genuine-wall. `rotations>0` runs the automated basis family.
- `frame_wbp_fit(model, goal1, goal2)` — fitted interaction readout `P=aF+bS+cF·S` (held-out)
  then peel the residual until AR(2) is ergodic, with a data-sufficiency guard. Mirrors the
  Jotnar listing `wbp-fit/interact3.asm` trained with `jotnar-fit`. Verdict: ergodic /
  structure-remains / no-signal / underpowered.
- `frame_wbp_grid(model, goal1, goal2, layers)` — two-axis WBP grid: site (layer) × basis
  (linear vs product interaction); per layer held-out R², `c(L)`, residual AR(2). Verdict:
  navigable-cell (a layer where the interaction generalizes) or no-signal-across-sites.
- `frame_wbp_basis(model, layer=19)` — basis search at one site: low-rank bilinear readout on
  the post-move state (PCA coords + products), rank selected on train, held-out, random-basis
  decoy, data-sufficiency guard. Verdict: basis-found / no-basis / underpowered.
- `frame_wbp_mgop(model, goal1, goal2)` — MGOP gate: multi-projection convergence
  (`σ/μ`; `<0.01` bound, `>0.05` new-structure → recurse on the divergent projection) plus the
  §10 real/decoy ratio (`>5` likely real, `≤2` numerology). The step the reduced WBP drops.
- `frame_wall_break(model, goal1, goal2, models, position)` — full GOP/MGOP protocol as one
  decision surface: runs the multi-projection gate + §9/§10 guardrail and returns
  `status`/`action` (certified-bound→contract, promote-recurse→specialize, numerology→reject,
  underpowered→collect-data, inconclusive→monitor).
- `frame_wall_auto(model, ...)` — autonomous wall dossier: runs the full protocol and returns
  the decision, a concrete action plan, and a markdown dossier. One call → a defensible verdict.
- `frame_decode_passrate(model, ...)` — decoding-time selection as a pass rate over draws: does
  best-of-N satisfy both goals reliably, or only on favorable draws?
- `frame_decode_constrain(model, ...)` — hard constrained decoder: force both marker classes
  mid-sequence; coherence (both markers, fluency NLL, repetition) vs unconstrained. Verdict:
  coherent-coexpression or forced-degraded (the boundary test).
- `frame_realization(model, idea)` — realization switch: flip the same idea between English and
  code via a decision-site direction; gate on realization flip + idea persistence.
- `frame_length(model)` — length control: terse vs expansive direction, measured token length;
  compared to the `max_new` constraint.
- `frame_realization_atlas(model, idea)` — realization atlas: per-realization (English/code/SQL/
  LaTeX/JSON) direction vs English; target hit, leakage, idea persistence.
- `frame_capability_realization(model)` — capability vs realization: same exact-answer items under
  direct / cot / json / latex / code; exact integer grading, paired McNemar gate, direction gate,
  decomposition into format-only gain, compute gain, and tool gain.
- `frame_report(model, deep)` — atlas + deep dive, writes `ATLAS_<model>.md`.

## Autonomous driver

`llm/mcp/run_map.py --model <key|hf>` runs the full gated battery deterministically
(no LLM in the loop) and writes `ATLAS_<model>.md`:

```bash
~/jotnar-venv/bin/python llm/mcp/run_map.py --model qwen25-1.5b-instruct
```


All results are **acceptance-lane measurements**, not exact certificates.

## Setup (GPU box)

```bash
python3 -m venv ~/frame-mcp-venv
~/frame-mcp-venv/bin/pip install mcp
# models: ~/.cache/huggingface/hub (Qwen2.5-1.5B-Instruct cached)
```

Env:
- `FRAME_REPO` (typo-safe: `FRAME_REPO`) — repo clone (default: this file's repo root).
- `FRAME_PY` — python with torch+transformers (default `~/jotnar-venv/bin/python`).
- `FRAME_OUT` — output dir (default `target/frame-mcp`).

## Client config (example)

```json
{
  "mcpServers": {
    "frame-harvest": {
      "command": "/home/mintsession2/frame-mcp-venv/bin/python",
      "args": ["/home/mintsession2/frame-harvest/llm/mcp/frame_server.py"],
      "env": {"FRAME_REPO": "/home/mintsession2/frame-harvest",
              "FRAME_PY": "/home/mintsession2/jotnar-venv/bin/python"}
    }
  }
}
```

## First run (verified)

`frame_atlas("qwen25-1.5b-instruct")` on the RX 7900 XTX reproduced the local atlas:
all six decisions diagonal-dominant, negation ↔ sentiment cross-talk 0.95.
