# Does standard face preprocessing destroy the evidence?

**Pre-registered 2026-09-06, before any 448px model was trained.** Predictions and
falsification criteria below were written first, on purpose. If the results contradict them,
the record of having been wrong stays in git history.

---

## 1. The observation

Source images in this project are **1350×1350**. After `align_face(..., output_size=224)`,
both detectors see **224×224**.

```
224² / 1350²  =  50,176 / 1,822,500  =  2.75%
```

**97.2% of the pixels are discarded before either model looks at the image.** This is not a
bug — aligning to a fixed small square is completely standard face-pipeline practice,
inherited from face *recognition*, where identity is carried by geometry and coarse structure
that survive downsampling comfortably.

Morphing detection is not face recognition.

## 2. The mechanism, and why it predicts something

A morph is two faces warped onto a common geometry and blended. Blending averages away
per-person skin micro-texture — pores, fine lines, sensor noise — leaving regions that are
subtly **too smooth**. That signal is *high-frequency*: it lives in the difference between
adjacent pixels, not in the shape of the face.

Two things destroy high-frequency content first, by design:

- **Downsampling.** Averaging 6×6 blocks of pixels into one is a low-pass filter.
- **JPEG.** Its whole compression strategy is to discard high-frequency coefficients.

This is also exactly what LBP measures — it compares each pixel to its immediate neighbours.
So the classical baseline and the hypothesised morph cue are looking at the same frequency
band, and both are being attacked by the same two operations.

That yields a testable claim:

> **H1 — Information loss.** Both detectors are operating on a fraction of the available
> evidence. Preserving more of the native resolution should improve clean-data detection.

And it retro-explains two things already measured (see README): that a frozen-backbone CNN
merely *ties* a 1990s texture descriptor, and that quality-90 JPEG — invisible to a human —
more than doubles the CNN's error. Both are what you would expect if the discriminative signal
were faint, high-frequency, and already 97% gone before inference.

## 3. The complication that makes this a real experiment

The obvious test — retrain at 448px — may fail *for a reason unrelated to information*.

EfficientNet ends in **global average pooling**: the spatial feature map is averaged into 1,280
numbers. If a morph artifact is *local* (one cheek, a patch of forehead), then averaging
dilutes it — and averaging over a larger map dilutes it more.

```
224px input →  7×7 = 49 spatial positions averaged
448px input → 14×14 = 196 spatial positions averaged
```

So raising resolution simultaneously **adds** detail and **increases** the dilution of any local
evidence. The two effects push in opposite directions, and a null result from H1 alone would be
uninterpretable — it could mean "resolution doesn't matter" or "resolution matters but pooling
ate it."

That is why the experiment has two arms.

## 4. The two arms

**Arm A — whole image at 448px.** Retrain, changing only alignment output size. Tests resolution
and pooling-dilution *together*.

**Arm B — native-resolution patches.** Take 224×224 crops from the **1350×1350 original**, at
native scale, no downsampling. Score each patch independently; aggregate by **maximum**.

Arm B changes the question from *"is this face on average suspicious?"* to *"is any part of
this face suspicious?"* — which is the correct question for a local artifact, and it removes
whole-image averaging entirely.

## 5. Predictions

Written before running. The noise floor from the 3-seed baseline is **2.0 points**; nothing
smaller counts either way.

| | Prediction |
|---|---|
| **Arm A, clean** | Weak improvement or null. Detail gained, dilution worsened. I do **not** expect a clear win, and a null here does not refute H1. |
| **Arm B, clean** | The real test. If H1 holds, ≥2pp improvement over the 4.8% ± 1.1 baseline. |
| **Arm B, jpeg_q90** | Largest expected effect. The baseline CNN degrades 4.8% → 10.5% here; if that collapse is caused by high-frequency loss, native-resolution patches should substantially reduce it. |
| **StyleGAN subset** | No prediction. GAN re-synthesis is a different mechanism and may leave no fine-texture trace at all. |

## 6. What would falsify H1

Stated plainly so it cannot be quietly rationalised afterwards:

- **Arm B shows no improvement over baseline on clean data at 3 seeds.** Then resolution is not
  the binding constraint, the frozen ImageNet features simply do not encode this cue, and the
  next move is unfreezing the backbone, not more pixels.
- **Arm B improves clean but not q90.** Then the compression fragility has a different cause and
  the mechanism story above is wrong even if the headline number improves.
- **Seed spread widens beyond ~4pp.** Any conclusion is unsafe; report the instability and stop.

A result that only appears at one seed is not a result.

## 7. Controls

The point of the experiment is that **resolution is the only thing that changes.**

- **Identical train/test split.** `splits.csv` is *copied* from the 224 dataset, never
  regenerated — a re-derived split would confound resolution with a different subject partition.
- **Identical seeds** (0, 1, 2) and the same `src/seeding.py` pinning.
- **Backbone stays frozen.** Unfreezing is a separate experiment; changing two things at once
  makes both uninterpretable.
- **Head size is naturally constant.** Global average pooling emits 1,280 features regardless of
  input size, so the trainable head is 1,281 parameters in every arm. Same capacity, different
  input detail.
- **Same metrics code**, same ISO/IEC 30107-3 definitions, same `compute_deer`.
- **Two conditions only** — `clean` and `jpeg_q90`. The rest of the ladder sits above 50% D-EER
  (chance) for both models and carries no information; running it would cost 4.5× for nothing.

## 8. Cost

Measured from the 3-seed baseline: 26 minutes end to end on an M5 laptop.

| Stage | Estimate |
|---|---|
| Re-align 10,042 images at 448px | ~30 min, CPU-bound (MediaPipe) |
| Arm A: 3 seeds, 2 conditions | ~90 min |
| Arm B: 3 seeds, 5 patches/image | ~2 h |

No GPU required. That is itself on-thesis for the resource-constrained framing: if the answer
matters, it should be reachable by someone with one laptop.

## 9. What this cannot conclude

- Nothing about **real** print-scan. Degradation here is simulated (JPEG ladder + resize).
- Nothing general about **diffusion** morphs; MorDIFF access is still pending.
- Three seeds gives a rough spread, not a confidence interval.
- Positive results would be specific to EfficientNet-B0 with a frozen backbone, not to deep
  learning in general.
