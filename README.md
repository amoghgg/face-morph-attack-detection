# S-MAD — Single-Image Face Morphing Attack Detection

Deciding, from **one** face image, whether it is a genuine photo or a *morph* — a blend of two
people's faces engineered to verify as both. The classic passport-fraud attack.

**Status: research in progress.** Results below are a first pass on substitute data. Nothing here
is published. Read §Caveats before citing any number.

## What this project is actually about

The point was never the model. It was evaluation rigour. Morphing-attack detection is a field where
naive setups routinely report 99% accuracy that evaporates on contact with reality, so the project
was built around rules designed to make flattering results *hard to get*:

1. **Subject-disjoint splits** — no identity appears in both train and test, including as a
   *contributor* to a morph.
2. **Cross-generator generalisation is the headline** — train on one morph generator, test on
   unseen ones, report the drop honestly.
3. **ISO/IEC 30107-3 metrics only** — APCER, BPCER, D-EER, BPCER@APCER=5%/10%. Never bare accuracy.
4. **Compression / print-scan robustness** as a required axis, not an afterthought.
5. **A handcrafted baseline alongside the deep model.** If the CNN cannot beat LBP+SVM, say so.

`src/metrics.py` was written and unit-tested **before any model existed** — a bug in the metrics
silently invalidates every later result and is far easier to hide than a bug in a model.

## Data

All consented research data. No scraped photos. Image data is **not** redistributed here — `data/`
is gitignored; CFD in particular is request-gated and cannot be redistributed.

| Source | Role | Count |
|---|---|---|
| FRLL (Face Research Lab London, CC-BY) | bona fide | 204 |
| CFD (Chicago Face Database, request-gated) | bona fide | 827 |
| FRLL-Morphs (AMSL, FaceMorpher, OpenCV, StyleGAN, WebMorph) | attacks — *unseen* generators | 7,061 |
| Own landmark morphs (`generate_own_morphs.py`) | attacks — training only | 1,950 |

Manifest: **10,042 items** — 1,031 bona fide, 9,011 attacks.

### The split

Subjects are partitioned first, items second. An item joins a side only if **all** its subjects
belong to that side — a morph whose two contributors straddle the partition is **excluded, not
guessed**. That is why a third of the data goes unused:

```
train 5,551      test 1,174      excluded 3,317
```

**Train (2,669):** 719 bona fide + 1,950 of our own landmark morphs, and *only* our own.
**Test (1,174):** 312 bona fide + 862 attacks from five generators the detector has never seen.

That train/test design *is* the cross-generator experiment.

## Models

- **LBP + SVM** — Local Binary Patterns over an 8×8 cell grid (so it stays a *face* descriptor,
  not a generic texture one), fed to an RBF SVM. Morphing blends two people's skin texture through
  an affine warp, leaving smoothing artifacts a texture histogram can catch.
- **EfficientNet-B0** — 224px, frozen backbone, classifier head only (1,281 trainable parameters).
  Early stopping on a validation split carved out of *train*, never test.

Both import the same item lists and the same reporting code, so the comparison is like-for-like.

## Findings

**The generalisation gap is mechanism-shaped.** LBP+SVM trained only on our landmark morphs, tested
on five unseen generators: overall D-EER 4.8%, but StyleGAN 12.9% (BPCER@APCER=5% → 37.1%). Four of
those five generators are *landmark-warp based — the same mechanism we trained on*. The one that is
architecturally different, StyleGAN's GAN re-synthesis, is where it falls apart.

> The defensible claim is **not** "4.8% D-EER, good generalisation." It is: generalises within the
> warp family, still struggles against generative morphs.

**The CNN's weakness was data starvation, not architecture.** Scaling 355 → 2,669 training images
moved the CNN's overall D-EER 16.1% → 6.1% and StyleGAN 20.8% → 11.5%, while the LBP baseline barely
moved. But note what that achieved: the CNN **tied** a 1970s texture technique. It has not beaten it.

**Compression hurts both models more than generator choice does.** Trained clean, re-scored under a
JPEG and resize ladder, both degrade substantially further under compression than under a change of
morph generator. Mechanistically this fits: LBP is a high-frequency differencing operator, and
discarding high-frequency content is exactly what JPEG is designed to do.

## Three bugs caught by suspecting good news

The most useful part of the project.

1. **Generator leakage.** First run: D-EER 1.6%, with BPCER@5% and @10% both *exactly* 0.000. Not
   plausible. `assign_split` reasoned only about *subjects*, so **3,532 FRLL-Morphs images across all
   five "held-out" generators silently entered training**. No subject overlap, so the disjointness
   checker stayed quiet. The tell was that every generator scored equally well — which is not how
   cross-generator generalisation ever looks.
2. **Background artifact.** Whole-image LBP was partly reading warp artifacts near the canvas edge
   rather than facial texture. Cropping to a face-only region moved overall D-EER ~2% → 4.8% and
   StyleGAN 6.5% → 12.9%. **The more honest number is worse.**
3. **Subject-ID namespace collision.** Subject `"001"` from FRLL and `"001"` from CFD would have been
   treated as the same person, breaking the subject-disjoint guarantee the moment datasets merged.
   Caught before it bit.

Related judgment call: DigiFace-1M images are synthetic *renders*, visually distinct from camera
photos. Using them as bona fide would teach the classifier "rendered texture = fake" — the same
confound as bug #2. DigiFace is restricted to attack-side source material only.

## Caveats

- The "unseen generator" claim is softer than it sounds: four of five test generators share the
  training mechanism.
- The CNN has tied, not beaten, the classical baseline — and it is a frozen backbone with 1,281
  trainable parameters, not a real fine-tune.
- **The robustness numbers carry an asterisk:** `_augment()` in `dataset.py` is unseeded, and the
  CNN's clean D-EER moved 6.1% → 8.0% across runs on identical code and data. The robustness
  cross-study needs re-running 2–3× seeded before any of it is quoted as settled.
- Print-scan is *simulated* (JPEG ladder + resize round-trip), not real printed-and-scanned photos.
- Every result is a first pass on substitute data. No SMDD-scale training run has happened.

## Layout

```
src/metrics.py               ISO/IEC 30107-3 metrics — written first, on purpose
src/data/build_splits.py     subject-disjoint splitting (the leakage guarantee)
src/data/landmark_morph.py   MediaPipe FaceMesh + Delaunay warp/blend generator
src/data/robustness.py       JPEG ladder + resize round-trip
src/models/handcrafted.py    LBP features
src/models/backbones.py      EfficientNet-B0
src/eval_robustness.py       the generator × robustness cross-study
tests/                       97 cases
```

## Running it

```bash
pip install -r requirements.txt
python -m src.data.build_splits      # subject-disjoint manifest
python -m src.train_baseline         # LBP + SVM
python -m src.train                  # EfficientNet-B0 probe
python -m src.eval_robustness        # generator × degradation cross-study
pytest                               # 97 cases
```

`mediapipe` is pinned to `0.10.21`: 1.0+ replaced `mp.solutions` with FaceLandmarker, which crashes
on Apple Silicon ("Service is unavailable") even with the CPU delegate requested. dlib is
deliberately excluded for the same build-pain reason.
