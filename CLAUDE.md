# Face Morphing Attack Detection (S-MAD)

## What this is

A single-image morphing attack detection (S-MAD) system, built to publishable
standard. It is Amogh's portfolio centrepiece for applied computer vision and
biometrics roles.

Context that should shape every decision: Amogh is a backend engineer at
Innovatiview (exam security, production Aadhaar/liveness/face-matching at
scale) targeting a switch to applied CV / biometrics engineering roles in
Bangalore in early 2027. His CV currently shows integration work with
commercial face SDKs but no model he trained and evaluated himself. This
project exists to close exactly that gap. So the evaluation rigour matters
more than the model architecture. A modest detector with correct ISO metrics
and an honest generalization study beats a strong detector with an accuracy
number.

## Non-negotiable design decisions

These are what make the project credible. Do not quietly drop them for
convenience.

1. **Subject-disjoint splits.** No identity may appear in both train and test,
   including as a contributor to a morph. This is the #1 way naive MAD
   projects leak and report fake 99% scores.
2. **Cross-morph-type generalization is the headline result.** Train on one
   morph generator, test on unseen generators, report the drop. A detector
   that scores 0.99 on seen morphs and 0.65 on unseen ones is a real finding
   and must be reported as such, not buried.
3. **ISO/IEC 30107-3 metrics only.** APCER, BPCER, D-EER, and BPCER at
   APCER=5% and APCER=10%. Plus DET curves. Never report bare "accuracy".
4. **Print-scan and compression robustness.** Real passport morphs survive a
   print-scan cycle and heavy JPEG. At minimum simulate JPEG quality ladders
   and resize chains; treat robustness as an eval axis, not an afterthought.
5. **Handcrafted baseline alongside the deep model.** LBP or BSIF features
   plus an SVM. If the CNN cannot beat it, that is worth knowing and saying.

## Hardware and environment

- Apple Silicon MacBook Pro. Training runs on the **MPS** backend. There is no
  CUDA. Anything requiring custom CUDA extensions must have a pure-PyTorch
  fallback path or be cut.
- Python 3.11 in a `uv` venv at `.venv/`. Activate with
  `source .venv/bin/activate`. Install with `uv pip install`, never bare pip.
- Homebrew is the system package manager.
- **dlib is deliberately excluded.** It is a build nightmare on Apple Silicon.
  Use MediaPipe FaceMesh (468 landmarks) for all landmark work.
- Unified memory is the binding constraint on batch size and resolution.
  Prefer 224px and EfficientNet-B0 class backbones before reaching for
  anything larger.

## Data strategy

Morph generation is **inference only**. Do not train a GAN. That was the
original mistake to avoid.

Sources, in order of preference:
- **SMDD** (Synthetic Morphing Attack Detection Development set): fully
  synthetic identities. Ideal training source because it carries no privacy or
  licensing baggage when the repo goes public.
- **FRLL** (Face Research Lab London): CC-BY, consented, frontal, high
  quality. Good bona fide source.
- **FRLL-Morphs**: publicly available morph sets (OpenCV, FaceMorpher,
  StyleGAN2, WebMorph, AMSL) useful as an unseen-generator test set.
- **CFD** (Chicago Face Database): ~388 consented identities (2020 expansion
  included), request-gated (name/email/affiliation, non-commercial terms) --
  same access model as SMDD. Purpose: source material for our own
  landmark-morph generator, since FRLL's 102 subjects alone (71 in the train
  split) cap how many training morphs generate_own_morphs.py can produce.
  More subjects here directly relieves the "355 training images" bottleneck
  without waiting on SMDD. Request pending -- see download_cfd() in
  src/data/download.py for the manual steps.

Morph generators to implement:
1. **Landmark morph** — MediaPipe FaceMesh, Delaunay triangulation, warp and
   blend. CPU-cheap, no weights needed. Build this first.
2. **StyleGAN2 morph** — pretrained FFHQ generator plus an e4e or pSp encoder,
   encode both faces to W+, interpolate, generate. Inference only. Watch for
   CUDA-extension dependencies in NVlabs code and force the pure-PyTorch
   reference ops.
3. Optional third generator (diffusion-based) only if time allows.

### Ethics and licensing

This is defensive security research and standard published academic work. Keep
it that way:
- Only consented research datasets or synthetic identities. Never scraped
  photos of real people.
- Do not publish generated morphs of real identities beyond what the source
  dataset's licence permits. Prefer publishing code plus synthetic samples.
- The deliverable is a detector. Frame the repo that way.

## Repo layout

```
src/
  data/     download/prep, landmark_morph.py, stylegan_morph.py, build_splits.py
  models/   backbones.py, handcrafted.py
  metrics.py   ISO/IEC 30107-3 metrics -- write and unit-test this FIRST
  train.py
  eval.py
configs/    yaml experiment configs
experiments/  run outputs, never commit weights
docs/       writeup drafts
scripts/
```

## Status

- [x] Repo scaffold and requirements.txt
- [x] `src/metrics.py` with unit tests (APCER, BPCER, D-EER, BPCER@APCER)
- [x] Dataset download and face alignment pipeline (FRLL + FRLL-Morphs + CFD; SMDD and DigiFace-1M pending/in progress)
- [x] Landmark morph generator
- [x] Subject-disjoint split builder (extended with multi-dataset subject namespacing -- see IDENTITY_POOL in manifest.py)
- [x] Handcrafted LBP+SVM baseline (see src/train_baseline.py)
- [x] Deep detector fine-tune (src/train.py)

**Data-scale comparison** (355 train images: FRLL only vs. 2,669 train images: FRLL + CFD, own-morph pool 213 -> 1,950 pairs):

| | LBP+SVM, 355 img | LBP+SVM, 2,669 img | CNN (frozen), 355 img | CNN (frozen), 2,669 img |
|---|---|---|---|---|
| overall D-EER | 4.8% | 5.5% | 16.1% | **6.1%** |
| StyleGAN D-EER | 12.9% | 12.5% | 20.8% | **11.5%** |
| StyleGAN BPCER@APCER=5% | 37.1% | 23.1% | 51.6% | **26.6%** |

The LBP baseline barely moved (already near-ceiling on landmark/warp-style generators, its inductive bias already suits that signal). The CNN nearly **3x'd its D-EER improvement** and closed almost the entire gap to the baseline, from the SAME 1,281-param linear probe (backbone still frozen) -- confirms the original "CNN loses" finding was a data-starvation artifact, not an architecture problem. Natural next step once even more data lands: try unfreezing more of the backbone now that there's enough data to do it safely.
- [ ] StyleGAN2 morph generator
- [ ] Cross-generator generalization study
- [x] Robustness study (src/eval_robustness.py; LBP+SVM baseline collapses fast -- D-EER 4.8% clean -> 15.4% at JPEG q50 -> 52.5% at q30 (near-random); resize round-trip fails even worse, D-EER 51.6% at a mild 0.75 scale. Real weakness of raw LBP under compression/resolution loss, worth testing whether the CNN holds up better once it has real training data.)
- [ ] README with results table, and a writeup

## Working style

Amogh wants direct, honest feedback over encouragement, and dislikes
AI-sounding prose. If a result looks too good, suspect leakage before
celebrating. Say when something is not working.

Start with `src/metrics.py`. Getting the evaluation right before any model
exists is the whole point.
