# Frame content — what the directions mean

`llm/tools/frame_content.py`, Qwen2.5-1.5B-Instruct layer 14.

The battery/steering work established the **structure**: which directions exist,
how specific they are, whether they steer. This reads the **content**: what each
direction promotes and suppresses in the next-token distribution, and what the
principal axes of the sentence space are.

Method: estimate each frame direction at the readout site (last token), inject it
at layer 14 on five neutral prompts (`The`, `It was`, `We will`, `Please`,
`I think`), average the next-token logit change, and rank the words. The top-k
lists include subword fragments (a real artefact of vocabulary readout); the
suppress lists are cleaner.

## What each direction promotes / suppresses

| frame | promotes | suppresses |
|---|---|---|
| **sentiment** | `ably`, `ible`, `able`, `ibly`, `smoothly` (positive-adjective morphology) | `worse`, `unhappy`, `panic`, `embarrassing`, `boredom`, `nightmares`, `bitterness` |
| **formality** | `pursuant`, `pertinent`, `conforme`, `SenderId`, `ResponseBody` (legal/technical) | `guesses`, `guess`, `drink`, `fight`, `cheat`, `already` (casual verbs) |
| **politeness** | `Members`, `gentlemen`, `please`, `gent` (address terms) | `shit`, `ocracy`, `ification` (profanity/fragments) |

The content is semantically coherent even though the promote lists are noisy:
sentiment is about **valence** (negative words suppressed cleanly); formality is
**legal/technical register**; politeness is **address and "please"**.

## The shared direction is a profanity/emotion axis

The first principal direction of the five frame directions promotes
`shit, fucked, scream, fucking, sob, shitty, crying` (+1.1 to +1.3). The shared
component across frames is not "a content word changed" — it is a
**strong-emotion/profanity** axis. (Measurement; the promote list is subword-noisy
and the direction is a first PC of five contrasts.)

## The space is dominated by topic, not style

PCA of the last-token sentence states over the frame sentences:

| component | variance | top promoted | reading |
|---|---:|---|---|
| pc1 | 0.160 | `Disclosure, Surgical, Permissions, Healthcare, Metals, Genetics` | **topic / domain** |
| pc2 | 0.108 | `until, bec, financial, herself, better` | register/function |
| pc3 | 0.075 | `please, Please, pls` | **politeness** |
| pc4 | 0.045 | `Tom, Op, Directions, Please, Article` | document structure |
| pc5 | 0.041 | `appointment, appointed, approved` | formality/appointment |

The largest axis of variation is **topic**; style frames are lower-variance
residuals on top. That is the content-level version of "the absolute frame is
generic, the identity is a residual": *content dominates the space; style is a
small, specific perturbation.*

## Structure vs content, stated

- **Structure**: sentiment, formality and politeness are distinct, causal,
  cross-model directions (cos(sent,form)=0.06, cos(sent,pol)=0.03,
  cos(form,pol)=0.46). The method and the battery live in the earlier docs.
- **Content**: what those directions *do* — suppress negative words / promote
  register terms / address terms — and that the space's top variance is topic,
  with style as a low-variance residual.

## Honest limits

- One model, one layer, five prompts, α=0.5; vocabulary readout is subword-noisy
  on the promote side; the category averages (positive/formal/polite) are diluted.
- PCA over the frame sentence set, not a natural corpus; "topic" reflects those
  sentences.
- Measurement, not a certificate.

## Re-run

```
python llm/tools/frame_content.py --layer 14 --out target/frame-content
```
