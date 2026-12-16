# Pick pipeline — constrain the selection, execute the offset exactly

`llm/tools/frame_pick_pipeline.py`. Artifacts `pick_pipeline_<model>{,_chat}.json` (six runs).

This is the formalize stage of the product pipeline applied to the one family where free-form
formalization keeps failing: the ambiguous referent. The measured split from `../navigation/` is that
the LLM can *select* the referent (`pick`) but cannot *compute* the offset (`direct`, `adjust`). This
run wires that split into a pipeline and grades the executed value:

    question --(LLM: select class)--> class --(kernel: S//3 + OFF[class])--> value
                         ^                                                ^
              closed set {smallest, middle, largest}            exact integer arithmetic

## Coverage, contracts, kernel

- **Coverage** is the class inventory `{smallest, middle, largest}` and a fixed offset table
  `{-1, 0, +1}`. The inventory is closed; held-out wording (8 synonyms: least/lowest/minimum,
  median, greatest/biggest/maximum/highest) is **not** in it. Zero-shot; no training.
- **Three contracts** on the same 44 items (12 sums; 36 seen = 12 × 3 labels; 8 held-out synonyms):
  - `direct` — emit `print(<expr>)`, execute it (the current product contract);
  - `pick_free` — generate an answer, parse the class word from it;
  - `pick_forced` — score the class words as a closed set and take the argmax. The prompt is
    anchored with `The question asks for the ` so the next token is the class, not sentence-initial
    prose.
- **Kernel** — `ans = S//3 + OFF[class]`. Exact integer arithmetic on a two-line table. Every miss in
  the table below is a *selection* miss; the kernel contributes none by construction.
- **Gate** — accuracy is the executed integer. Nothing grades a stated answer.

Pre-registered in `PRED`, written before the run:

    G1  direct held-out <= 0.30            (the formalization bottleneck reproduces on unseen wording)
    G2  forced-pick held-out >= 0.90       (selection + kernel generalizes)
    G3  forced-pick all >= 0.90            (no regression on the covered wording)
    G4  forced >= free on held-out         (constraining does not hurt)
    G5  forced - direct (held-out) >= 0.50 (the schema layer is the gain)

Lanes: selection is **acceptance** (accuracy, declared bounds); the kernel is **exact** integer
arithmetic. The kernel is not separately certified — it is two integer ops, not a compiled artifact.

## Result — executed value, seen / held-out

| model / realization | direct | pick_free | **pick_forced** | gates |
|---|---:|---:|---:|---|
| Qwen-1.5B raw | 0.44 / 0.25 | 0.67 / 1.00 | **1.00 / 1.00** | 5/5 |
| Qwen-1.5B chat | 0.11 / 0.12 | 1.00 / 1.00 | **1.00 / 1.00** | 5/5 |
| Qwen-7B raw | 0.72 / 0.62 | 1.00 / 1.00 | **1.00 / 1.00** | 3/5 (G1, G5) |
| Qwen-7B chat | 0.61 / 0.50 | 1.00 / 1.00 | **1.00 / 1.00** | 4/5 (G1) |
| Mistral raw | 0.00 / 0.00 | 0.75 / 0.62 | **1.00 / 0.88** | 4/5 (G2) |
| Mistral chat | 0.06 / 0.00 | 0.92 / 0.38 | **0.89 / 0.50** | 3/5 (G2, G3) |

Held-out is 8 synonym items (one per word), so a single miss is 0.125; treat per-word held-out
numbers as n=1.

| cell | G1 direct≤.30 | G2 forced≥.90 | G3 forced all≥.90 | G4 forced≥free | G5 gain≥.50 |
|---|---|---|---|---|---|
| Qwen-1.5B raw | PASS | PASS | PASS | PASS | PASS |
| Qwen-1.5B chat | PASS | PASS | PASS | PASS | PASS |
| Qwen-7B raw | **FAIL** (.62) | PASS | PASS | PASS | **FAIL** (.38) |
| Qwen-7B chat | **FAIL** (.50) | PASS | PASS | PASS | PASS (.50) |
| Mistral raw | PASS | **FAIL** (.88) | PASS | PASS | PASS |
| Mistral chat | PASS | **FAIL** (.50) | **FAIL** (.82) | PASS | PASS (.50) |

## Findings

- **On Qwen, selection + kernel is 1.00 on every cell, held-out wording included.** Direct on the
  same items is 0.11–0.72. The 7B failure is repaired: direct on `largest` is 4/12 raw and 0/12 chat,
  while forced pick is 12/12 both.
- **Constraining is not just re-scoring — it changes the output.** Qwen-1.5B raw `pick_free` scores
  0.67 because it answers "middle" with `2nd smallest integer`, which parses as `smallest`. Mistral
  raw answers `largest` with prose (`3 integers, but it also tells…`). The closed-set decode removes
  both failure modes: 1.00 and 0.98 overall.
- **The split is real but not model-invariant — this is the falsification.** Mistral does not reach
  the bound: 0.88 raw / 0.50 chat held-out, and 0.82 all under chat (G2/G3 fail). The two failures
  have different causes:
  - *raw*: `largest` itself is read at 2.29 nats, but the single held-out miss is `highest`
    (0.69 nats toward `smallest`) — a lexical generalization miss, not a tie on the referent.
  - *chat*: the upper referent is near-tied (0.38 mean margin) and flips at S=45/48/51/60, taking
    4/12 seen and 4/8 held-out with it. Smallest/middle stay at ≥ 8.8 nats.
  The closed set can only report a near-tie; it cannot make a near-tied selection reliable.
- **The suite fails at 7B for a known reason, not a new one.** G1 (direct ≤ 0.30) is false at 7B
  (0.62/0.50) — the same falsification as `xmodel-v1` — so G5 (gain ≥ 0.50) is unreachable at 7B
  raw (0.38). The pipeline is not worse there; the pre-registered direct bound assumed a weaker
  formalizer.
- **Kernel errors: zero.** Every wrong value is a wrong class; no value is wrong given the class.
  This is by construction (`S//3 + OFF`), and is why the interesting quantity is selection accuracy,
  not value accuracy.

## Cue control (`frame_pick_cue_control.py`)

The forced decode depends on the answer cue, so the cue must be shown not to set the class. Hold the
prompt fixed and vary the referent, including a nonsense referent (`zzqx`); logs next to this file.

| cell / sums | smallest margin | middle | largest | nonsense |
|---|---:|---:|---:|---|
| Mistral chat, S=30–39 | 9.51 | 17.11 | **0.55** | middle (1.34) |
| Mistral chat, S=45–60 | 9.08 | 16.96 | **0.20** (→ smallest, 4/4) | middle/smallest (0.60) |
| Qwen-7B chat, S=45–60 | 9.59 | 5.66 | **14.94** | largest (5.34) |
| Mistral raw, S=30–39 | 9.33 | 10.32 | **2.50** | middle/smallest (0.17) |

- **The cue tracks the referent; it is not the driver.** On the same failing sums where Mistral chat
  flips, Qwen-7B reads `largest` at 14.94 nats and Mistral still reads smallest/middle at ≥ 8.8. A
  constant cue prior would give one class regardless of the question; here the argmax follows the
  referent wherever the margin allows it.
- **Nonsense lands at 0.19–1.8 nats on middle/smallest, not on a fixed class.** That is a weak
  prior, and it is an order of magnitude below the tracked margins — which is why reading
  `largest`→`smallest` at 0.20 nats is the model's near-tie, not the prompt's preference.
- **Mistral raw reads `largest` at 2.5 nats.** Its lone held-out miss is `highest` (0.69 nats toward
  `smallest`): a lexical generalization miss, not the chat near-tie.


## Corrections during the run

- The first forced decode scored only the leading-space token (` smallest`). At the assistant turn
  Qwen emits the no-space form, which is multi-token, so the closed set was incomplete; free pick
  1.00 vs forced 0.38 on the same items exposed it. Fixed to score the max over both forms
  (`b3e5a63`), then to anchor the decode with the answer cue (`c00e8e4`). All numbers above are from
  the fixed tool; the intermediate run is not used.
- The first cue control probed S=30–39, where Mistral chat happens to read `largest` correctly. It
  was rerun on the failing sums; `cue_control_*_s45-60.txt` is the one that speaks to the failure.

## Abstention sweep — is the margin a squelch?

`llm/tools/frame_pick_abstain.py`. Artifacts `abstain_summary.json`, `abstain_log.txt`,
`abstain_prereg_tiebreak_largest.txt`.

The gate is the continuous knob, so sweep it instead of asserting a threshold. The top-2 margin is
the signal-strength meter; τ is squelch. Pre-registered rule, in source before the sweep: choose τ
that maximizes tuning coverage subject to at most one wrong answer, then confirm on a split the
tuning never saw. Two splits, as requested:

- **by sum** — 2-fold over the 12 sums: tune on one half of the seen items (18), confirm on the other
  half (18) + all 8 synonyms (26). Both folds reported.
- **by word** — tune on the three seen classes (36), confirm on the 8 synonyms.

Gate A: combined confirm wrong rate ≤ 0.10 and coverage ≥ 0.50. The oracle (best any τ can do at
coverage ≥ 0.50) is reported but is **not deployable**.

| cell | upper-family AUC | τ* | confirm combined | synonym slice | gate A |
|---|---:|---:|---|---:|---|
| Qwen-1.5B raw/chat, 7B raw/chat | n/a (0 errors) | 0 | 0/26 | 0/8 | PASS, squelch **off** |
| Mistral raw | 0.93 | 0 | 1/26 (0.04) | **1/8 (0.12)** | by-sum PASS, by-word **FAIL** |
| Mistral chat | **0.52** | 0.19–0.50 | 4/24–22 (0.17–0.18) | **3/7–8 (0.43)** | **FAIL all** |

By-sum confirm is 26 items (18 seen + 8 synonyms); by-word confirm is the 8 synonyms only.

Upper-referent margins (min/median/max):

| cell | correct | wrong |
|---|---|---|
| Mistral raw | 0.31 / 2.06 / 3.00 | 0.69 |
| Mistral chat | 0.19 / 0.44 / 0.88 | 0.00 / 0.38 / **3.03** |

- **The squelch is off in five of six cells.** Qwen has no errors, so the rule correctly sets τ*=0;
  there is nothing to squelch. Where abstention *does* engage (Mistral chat), it fails.
- **Raw: the information exists, the calibration does not.** Upper AUC 0.93, and an oracle τ=0.812
  reaches 0 wrong at 92% coverage (it sacrifices one correct synonym, `maximum`). But every seen
  item is ≥1.69, so a threshold tuned on seen sums is τ*=0 and the lexical miss survives. The by-sum
  gate passes only because 1/26 dilutes it; the by-word gate, which isolates novelty, fails at 1/8.
- **Chat: the meter cannot see the error.** Upper AUC 0.52 — a coin flip — and the wrong items are
  *louder* (up to 3.03) than any correct upper item (max 0.88). The only zero-wrong gate is τ=5.188,
  which refuses the entire upper family at 62% coverage. That is not selective abstention; it is
  switching the band off.
- **Even Qwen shows a scale shift.** The correct synonym `minimum` has margin 0.75 while every seen
  item is ≥3.5, so a seen-calibrated threshold throws away correct novelty. The first-pass tie-break
  did exactly that (τ*=3.5–6.7, zero errors, coverage 0.81–0.92); it is kept on the record and
  corrected to "smallest τ that meets the budget."

**Radio reading.** Squelch removes noise; it cannot remove a co-channel station. Raw is a weak
station that is audible if you know where to listen — the meter can find it, but only if the
calibration band contains the interference. Chat is a wrong station at higher power: the squelch
cannot help, and the only honest gate is to declare the band dead for that family.

## Cross-realization agreement — post-hoc, then confirmed on fresh sums

Raw and chat are two antennas. Require them to agree before accepting a class. Post-hoc on sums
30–63: 7 flips, all raw-correct/chat-wrong; agreement gives 37/44 coverage, 1/37 wrong. That
observation was **not** a gate, so it was pre-registered on sums 66–99 (disjoint from 30–63, the next
deterministic block, same 44-item structure) before the confirmation run.

| model | agree | accepted wrong | raw ok/chat bad | raw bad/chat ok | both bad | gate |
|---|---:|---:|---:|---:|---:|---|
| Mistral | 39/44 (0.89) | 1/39 (0.03) | **5** | 0 | 1 | **PASS** (coverage ≥0.75, wrong ≤2, asymmetry ≥2×) |
| Qwen-1.5B (control) | 44/44 (1.00) | 0/44 | 0 | 0 | 0 | **PASS** (coverage ≥0.95, wrong ≤1) |

- **All four predictions confirmed.** Flips recur (5); agreement catches them; the shared lexical
  miss survives; Qwen agrees everywhere.
- **The five flips**: `largest` at S=69/90/99, `greatest` S=78, `maximum` S=84. Raw says `largest`,
  chat says `smallest`; chat margins 0.25–1.94. The 1.94 shows the chat error is not always a
  near-tie — the margin gate would not catch it, agreement does.
- **The shared miss**: `highest` at S=87, both realizations say `smallest` (truth 30, chat margin
  1.50). A station both antennas hear. Diversity cannot cancel it; the accepted-wrong bound allows
  one such item, so the gate passes at 1/39.
- **It is a diversity gate, not a truth oracle.** The asymmetry (5/0) means on this family it is
  "trust raw when chat disagrees," not a symmetric agreement principle. This draw contains no case
  where chat is right and raw wrong, so the symmetric claim is untested.
- **Radio reading**: two antennas cancel a realization-specific image; they cannot cancel a
  co-channel station that both receive. The margin gate handles noise; the agreement gate handles
  images; neither handles a shared misread.

## Third antenna — identifiability as common-mode rejection

The two-antenna gate above has a blind spot it names itself: `highest` at S=87 is a co-channel
station both antennas receive, and agreement accepts it. That is the L3 question. A failure is
identifiable only if some realization in the gate's span fails to reproduce it; raw and chat share
the same word→class lookup, so their errors on a lexical item are correlated by construction.

This arm adds a third realization that **never sees the word**: the referent is posed as its
ordering relation (`less than both of the others` / `between the other two` / `greater than both of
the others`), in the same sentence slot as the word. Its error mechanism is the relation, not the
lexical lookup. The answer menu is unchanged, so the same forced-choice scorer applies. Graded on a
fresh block (sums 210–243), full factorial (11 words × 12 sums = 132 items) so `highest` and
`maximum` appear on every sum rather than once.

| model | 2-way agree | 2-way accepted wrong | 3-way agree | 3-way accepted wrong | gloss acc | +1 syn: raw / chat / gloss |
|---|---:|---:|---:|---:|---:|---|
| Mistral | 104/132 (0.79) | **7**/104 | 97/132 (0.74) | **0** | 1.000 | 0.854 / 0.271 / **1.000** |
| Qwen-1.5B (control) | 132/132 (1.00) | 0 | 88/132 (0.67) | 0 | 0.667 | 1.000 / 1.000 / 1.000 |

- **All three predictions pass on Mistral, none on Qwen** (P48–P50 below). The divergence has a
  single cause, given at the end.
- **The common mode was lexical, not relational.** All 7 accepted-wrong items are `highest`, and on
  every one both sites say `smallest`. The gloss says `largest` — correct — on all 7. So the failure
  is the word→class lookup, and a realization without the word does not reproduce it.
- **Unanimity makes the failure refusable.** 7 accepted-wrong → 0, at a coverage cost of 0.053
  (0.788 → 0.735). All 35 refusals are +1 synonyms; `highest`+`maximum` are 24/35 (0.69) against a
  0.18 base rate.
- **It refuses; it does not correct.** The gloss knows the right class on all 7, but unanimity has
  no way to prefer it. Using that answer needs a majority vote or a designated-antenna rule — a
  different gate with its own failure modes. Common-mode rejection buys detection, not correction.
- **The gloss is a clean class reader on Mistral, at both sites.** −1 → `smallest` 48/48, 0 →
  `middle` 24/24, +1 → `largest` 60/60, identical at the raw and chat sites.
- **Qwen's antenna is wrong, and it is not the site.** Qwen's gloss maps −1 → `middle` on 44/48 at
  the raw site and 48/48 at the chat site, while 0 and +1 are perfect. So it misreads "less than both
  of the others" as a middle referent, at both sites. With no common-mode failure to find (Qwen's
  two-antenna gate is 132/132, 0 wrong), the noisy antenna only costs coverage: 1.00 → 0.64.
- **The consequence is a qualifier on L3, not a refutation.** Mechanism-orthogonality is necessary
  but not sufficient: an antenna must also be *accurate on the deployed model*. A third realization
  whose errors are decoupled but frequent converts antenna noise into refusals — strictly worse than
  two antennas. The same wording is read correctly by Mistral-7B and misread by Qwen-1.5B, so
  whether a given realization is a usable antenna is itself a capability fact about the model.

**Reading correction.** The original 44-item block sampled each synonym once, so "one shared miss"
was an n=1 estimate. Under full factorial the two-antenna gate is wrong on `highest` at 7/12 sums,
and chat is **0/12** on both `highest` and `maximum`. The earlier "accepted wrong 1/39" understates
the rate on `highest`-type items by roughly an order of magnitude; the gate's bound (≤2/44) was
calibrated on a sample that could not see it. The two-antenna gate also fails that bound here
(7 > 2), which is a scale artifact of full factorial and is reported as a rate, not a bound.

**P48** gloss beats raw on +1 synonyms by ≥0.10 — Mistral +0.146 (pass); Qwen +0.000 (fail).
**P49** three-way lowers accepted wrong at ≤0.30 coverage cost — Mistral 7→0 at 0.053 (pass); Qwen
0→0 at 0.333 (fail).
**P50** refusals enriched in `highest`/`maximum` — Mistral 0.69 vs 0.18 (pass); Qwen 0.00 vs 0.18
(fail).
The pre-registered falsifier (gloss agrees with the wrong pair on every accepted-wrong item) did not
fire on Mistral.

Two post-hoc notes, labelled as such. First, the gloss prompt was revised twice on dev blocks
(TinyLlama, sums 138–141 and 174–177) and the graded block moved to 210–243 so no graded sum was seen
during tuning; both revisions are in the tool's docstring. Second, the chat-site gloss is a post-hoc
diagnostic, not part of P48–P50.

## What this does not establish

- **Not a universal patch.** The constrained decode fixes Qwen and the compliance half of Mistral;
  it does not repair Mistral's near-tied upper referent. Selection remains the gate.
- **Abstention is a coverage control, not a correctness control.** It can withhold a weak signal; it
  cannot detect a confident misread. The chat oracle is a family-level refusal, not item-level
  squelch.
- **The diversity gate is one-directional on this family.** All 5 fresh flips are raw-correct/
  chat-wrong; the gate is "trust raw when chat disagrees," not a symmetric agreement principle. No
  case where chat is right and raw wrong occurred, so that half is untested.
- **Diversity does not remove shared misreads.** `highest` at S=87 is accepted and wrong; the
  accepted-wrong bound (≤2/44) allows it. The gate reduces realization-specific errors, not lexical
  ones.
- The fresh sums are the next deterministic block (66–99), not a random draw; wording is the same.
  One run, greedy decoding.
- The abstention cells are small: tuning n=18 (by sum) or 36 (by word), confirm n=26 or 8, one run.
  AUC with a single wrong item is coarse (raw upper AUC 0.93 is 14 of 15 correct above the one miss),
  and the Wilson intervals on 8 synonyms are wide (0/8 is consistent with ≤0.32).
- One deterministic run per cell, greedy decoding; `chat` is a different realization, never pooled
  with raw. Held-out is 8 items; per-synonym claims are n=1.
- The kernel result is trivial exactness (a lookup plus integer division of a multiple of 3). It
  demonstrates the LLM/kernel split; it is not a verification of a general kernel.
- The answer cue is part of the contract. All forced numbers are conditional on it; a different cue
  is a different realization and must be re-gated.
- The abstention oracle is not deployable: it is the best threshold on the confirm split, used only
  to show whether any gate exists.

**Third antenna, specifically.** One block (210–243), one model with the failure, greedy, one run per
cell. The gloss is class-keyed, so synonyms of one class get the identical prompt: it localises a
lexical error but does not show the model understands `highest` better. Unanimity's output is a
refusal, so the coverage cost is real and the gate needs downstream tolerance for abstention. The
Qwen result shows the antenna fails on a model 5× smaller; whether any fixed wording is a usable
antenna across a model family is untested. The two-antenna rate correction comes from full
factorial on one block; the rate on other blocks is not measured.

## Reproduce

```
for M in qwen25-1.5b-instruct qwen25-7b-instruct mistral-7b-v02; do
  python llm/tools/frame_pick_pipeline.py --model $M --n-sums 12
  python llm/tools/frame_pick_pipeline.py --model $M --n-sums 12 --chat
done
python llm/tools/frame_pick_cue_control.py --model mistral-7b-v02 --chat --sums 45,48,51,60
python llm/tools/frame_pick_cue_control.py --model qwen25-7b-instruct --chat --sums 45,48,51,60
python llm/tools/frame_pick_abstain.py            # primary (smallest-tau tie-break)
python llm/tools/frame_pick_abstain.py --tie-break largest   # first pass, on the record
python llm/tools/frame_pick_diversity.py --model mistral-7b-v02
python llm/tools/frame_pick_diversity.py --model qwen25-1.5b-instruct
python llm/tools/frame_pick_diversity.py --model mistral-7b-v02 --realizations raw,chat,gloss \
    --full-factorial --sum-start 210 --sum-n 12 --sum-step 3 --run-tag pick-third-v1
python llm/tools/frame_pick_diversity.py --model qwen25-1.5b-instruct --realizations raw,chat,gloss \
    --full-factorial --sum-start 210 --sum-n 12 --sum-step 3 --run-tag pick-third-v1
python llm/tools/frame_pick_diversity.py --model qwen25-1.5b-instruct --realizations raw,chat,gloss \
    --gloss-site chat --full-factorial --sum-start 210 --sum-n 12 --sum-step 3 \
    --run-tag pick-third-chatgloss
```
