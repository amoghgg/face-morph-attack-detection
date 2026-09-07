# Reading list: understanding this project from the ground up

Ordered so each tier makes the next readable. **Bold = the eight that matter most.**
Anything marked *(verify)* — check the exact venue/year before citing; I am confident the
work exists and is by these authors, less confident of the bibliographic details.

---

## Tier 0 — Read these five first (one weekend)

The minimum to understand what you built and why it matters.

1. **Ferrara, Franco, Maltoni (2014), "The Magic Passport", IJCB.**
   The paper that started the field. Demonstrates that one morphed passport photo verifies as
   two people, against real commercial systems and human examiners. Everything downstream
   exists because of this. Short and readable.

2. **Venkatesh, Ramachandra, Raja, Busch (2021), "Face Morphing Attack Generation and
   Detection: A Comprehensive Survey", IEEE Trans. Technology & Society.**
   The field map. Read once now for orientation, return to it constantly. Tells you where
   S-MAD (single-image) sits versus D-MAD (differential, compares against a live capture).

3. **ISO/IEC 30107-3** — the standard itself, Presentation Attack Detection, Part 3: Testing
   and Reporting. You already implement APCER, BPCER and D-EER; read the definitions you are
   claiming to follow. Skim the whole thing, read the metrics sections properly.

4. **Ojala, Pietikäinen, Mäenpää (2002), "Multiresolution Gray-Scale and Rotation Invariant
   Texture Classification with Local Binary Patterns", IEEE TPAMI 24(7).**
   Your baseline model, from the source. Read it specifically for the *radius and neighbourhood*
   parameters — that is the scale-invariance gap Arm A exposed and we have not fixed.

5. **Kapoor & Narayanan (2023), "Leakage and the Reproducibility Crisis in ML-based Science",
   Patterns.**
   Your leakage bug, generalised across an entire scientific literature. Surveys hundreds of
   papers whose results evaporated under proper splitting. This is the paper that explains why
   the boring part of your project is the valuable part.

---

## Tier 1 — The machinery inside your code

- **Cortes & Vapnik (1995), "Support-Vector Networks", Machine Learning 20(3).** Your classifier.
- **Tan & Le (2019), "EfficientNet: Rethinking Model Scaling for CNNs", ICML.** Your backbone.
  Note what "compound scaling" says about *resolution* — directly relevant to Arm A.
- **Yosinski et al. (2014), "How transferable are features in deep neural networks?", NeurIPS.**
  Why a frozen ImageNet backbone works at all, and where transfer stops working. Read this
  before deciding whether to unfreeze.
- **Razavian et al. (2014), "CNN Features off-the-shelf: an Astounding Baseline for
  Recognition", CVPRW.** The linear-probe-on-frozen-features recipe you are using, and why it
  was surprising.
- **Kartynnik et al. (2019), "Real-time Facial Surface Geometry from Monocular Video on Mobile
  GPUs".** MediaPipe Face Mesh — your landmark detector.
- **Beier & Neely (1992), "Feature-Based Image Metamorphosis", SIGGRAPH.** Classical image
  morphing. Your `landmark_morph.py` is a descendant of this.

---

## Tier 2 — The MAD field proper

- **Scherhag, Rathgeb, Merkle, Ramachandra, Busch (2019), "Face Recognition Systems Under
  Morphing Attacks: A Survey", IEEE Access 7.** The earlier survey; still the clearest on
  attack taxonomy.
- **Scherhag, Rathgeb, Merkle, Busch (2020), "Deep Face Representations for Differential
  Morphing Attack Detection", IEEE TIFS.** The strongest classical-era D-MAD result; read for
  the cross-dataset generalisation analysis, which is your headline problem.
- **Raja et al. (2020), "Morphing Attack Detection — Database, Evaluation Platform and
  Benchmarking", IEEE TIFS.** How the field benchmarks. Compare their protocol against yours.
- **Ramachandra & Busch (2017), "Presentation Attack Detection Methods for Face Recognition
  Systems: A Comprehensive Survey", ACM Computing Surveys 50(1).** The wider PAD context that
  ISO/IEC 30107 was written for.
- **NIST FRVT MORPH reports (NISTIR 8292 and its updates), Ngan, Grother, Hanaoka.** Public
  PDFs. Real commercial detectors evaluated at scale. Read one to calibrate what "good"
  actually means in deployment — it is humbling and useful.

---

## Tier 3 — Know the data you are using

Read the paper behind every dataset in your manifest. Reviewers ask.

- **DeBruine & Jones, Face Research Lab London Set (FRLL)** — figshare, CC-BY. Your bona fide.
- **Ma, Correll, Wittenbrink (2015), "The Chicago Face Database", Behavior Research Methods.**
  Your second bona fide source, and the reason your subject-ID namespacing bug mattered.
- **Sarkar, Korshunov, Colbois, Marcel — the FRLL-Morphs work** *(verify: Idiap; "Vulnerability
  Analysis of Face Morphing Attacks from Landmarks and Generative Adversarial Networks", and
  the ICASSP 2022 follow-up "Are GAN-based Morphs Threatening Face Recognition?")*. This is
  where your five test generators come from. **Read this one carefully** — it is the paper
  whose data your entire cross-generator claim rests on.
- **Neubert, Makrushin, Hildebrandt, Kraetzer, Dittmann — the AMSL morph dataset** *(verify)*.
  Your largest attack subset.
- **Damer et al. (2022), "Privacy-friendly Synthetic Data for the Development of Face Morphing
  Attack Detectors", CVPRW.** SMDD — the dataset you have not requested yet. Read it before
  emailing; it makes the email better.
- **Damer et al. (2023), "MorDIFF: Recognition Vulnerability and Attack Detectability of
  Diffusion-based Face Morphing Attacks", IWBF.** Diffusion morphs — your backlog item #2 and
  the field's live frontier.
- **Zhang et al. (2021), "MIPGAN — Generating Strong and High Quality Morphing Attacks Using
  Identity Prior Driven GAN", IEEE TBIOM.** Why GAN morphs behave differently from warp morphs
  — which is precisely the split your own results show.

---

## Tier 4 — Evaluation methodology (your actual differentiator)

If you are going to specialise in measurement, this tier *is* the specialisation.

- **Picard (2021), "torch.manual_seed(3407) is all you need", arXiv:2109.08203.**
  Seed variance as a first-class experimental problem. Read this the same week you found a
  10.3-point seed spread; it is the same finding at larger scale.
- **Bouthillier et al. (2021), "Accounting for Variance in Machine Learning Benchmarks",
  MLSys.** How to report results when everything wobbles. The formal version of the noise
  floor you now print.
- **Dietterich (1998), "Approximate Statistical Tests for Comparing Supervised Classification
  Learning Algorithms", Neural Computation 10(7).** When is model A actually better than model
  B? You need this to make the LBP-vs-CNN comparison rigorous instead of eyeballed.
- **Demšar (2006), "Statistical Comparisons of Classifiers over Multiple Data Sets", JMLR 7.**
  The standard reference for comparing across datasets and conditions.
- **Pineau et al. (2021), "Improving Reproducibility in Machine Learning Research", JMLR.**
  The NeurIPS reproducibility programme's report — the checklist culture your project already
  practises.

Books, not papers, but this is the real gap:
- **Montgomery, *Design and Analysis of Experiments*** — chapters 1–6. Confounding, controls,
  factorial design. This is the book for what went wrong in Arm A.
- **McElreath, *Statistical Rethinking*** — free lecture series. Rewires how you think about
  evidence.

---

## Tier 5 — Where the field is going

- **Nikisins et al. (2018), "On Effectiveness of Anomaly Detection Approaches against Unseen
  Presentation Attacks in Face Anti-Spoofing", ICB.** One-class training — your backlog item
  #3, and the honest answer to "you can never collect every generator."
- **Li et al. (2020), "Face X-ray for More General Face Forgery Detection", CVPR.** Detecting
  the *blending boundary* rather than the generator's fingerprint — a generalisation strategy
  that transfers directly to morphs.
- The deepfake-detection generalisation literature broadly: the same unsolved problem
  (unseen generators) with more people working on it. Borrow freely.

---

## A realistic order

**Weeks 1–2:** Tier 0. Five items, and you will understand your own project properly for the
first time.
**Weeks 3–4:** Tier 3, the datasets you actually use — fastest route to sounding credible with
the people gatekeeping SMDD and MorDIFF.
**Weeks 5–8:** Tier 2 (the field) alongside Tier 1 (the machinery), as needed.
**Ongoing, an hour a day:** Tier 4 and Montgomery. This is the one that compounds into a career
rather than a paper.

Read adversarially. For every paper: **how did they split their data, and could I break it?**
You already have that instinct — apply it to published work and you will be shocked how often
the answer is yes.
