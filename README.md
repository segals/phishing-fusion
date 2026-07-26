# PhishFusion — a decision-level fusion of two phishing detectors

This repo is the **fusion layer** that combines two separate course projects into a
single decision model. **It does not modify either original project** — it only reads
the probabilities they already export and adds a thin decision layer on top.

| Channel | Source project | Reads | Exports |
|---|---|---|---|
| **B — URL / link** | [phishing-url-detector](https://github.com/segals/phishing-url-detector) | the URL only | `P_url = P(phish)` |
| **A — content / NLP** | [EmailPhishingDetection](https://github.com/LiaBerco/EmailPhishingDetection) | subject + body text | `P_content = P(phish)` |

Both detectors emit a calibrated `P(phishing) ∈ [0,1]` under the **same** cost model
(a miss costs 5× a false alarm, threshold 0.5, seed 42), which is what makes a clean
score-level fusion possible.

## Why fuse?

Each detector has a documented **blind spot**, and they do not overlap:

* The **URL** detector collapses to ~0 recall when a phishing link is dressed up as a
  clean home-page, and to AUC 0.43 on novel domains — but it never reads the text.
* The **content** detector collapses under text obfuscation / dilution and concept
  drift — but it never reads the link.

So when one channel is evaded, the other still fires. Fusion catches the **union**.

## Files

Three Python files, that's the whole thing:

| File | What it is |
|---|---|
| `fusion/fusion.py` | The fusion layer. v1 = fixed rules (`mean`/`max`/`noisy-OR`/`weighted`) + `StackedFusion` (logistic over the two raw scores). v2 = `FusionV2`: isotonic **calibration** → confidence/**disagreement meta-features** → logistic combiner → **cost-optimal threshold** → **missing-channel** fallback + **selective prediction**. |
| `fusion/run_all.py` | Builds the joint benchmark, fits and evaluates v1 + v2, writes every table (T1–T7) and figure (F1–F11). |
| `fusion/build_deliverables.py` | Renders the PDF report and the PPTX deck from those tables/figures. |

**Outputs**

* `fusion/results/` — T1–T7 CSVs (all reported numbers come from here).
* `fusion/figures/` — F1 architecture · F2 per-regime · F3 ROC · F4 decision surface ·
  F5 coverage · F6 score histograms · F7 calibration · F8 cost-threshold ·
  F9 v1-vs-v2 stress · F10 risk-coverage · F11 v2 pipeline.
* `fusion/report/PhishFusion_report.pdf` — 5-page report.
* `fusion/presentation/PhishFusion_fusion.pptx` — 7 slides, **speaker notes on every slide**.
* `fusion/VIDEO_SCRIPT.md` — ~60-second narration script for NotebookLM / Gemini video.

## Running it

```bash
pip install -r requirements.txt
python fusion/run_all.py            # tables + figures
python fusion/build_deliverables.py # report + slides
```

Deterministic (seed 42) — a rerun reproduces every table bit-for-bit. It needs the
content detector's exported predictions in `email_project/artifacts/`; clone the content
project next to this folder, or copy that `artifacts/` directory in.

## How the benchmark is built (honest note)

The two projects are **unpaired**: no public corpus gives both the link and the body of
the same message. So the joint benchmark is built at the **score level**:

* **Content scores are REAL** — taken from the content detector's exported predictions
  (`preds_A_test.csv` clean, `preds_A_test_attacked.csv` after a text attack). Labels are
  the content detector's own confident decisions (F1 0.998 on this split → faithful proxy).
* **URL scores are SIMULATED** from the URL project's *published* operating points
  (Beta distributions calibrated to its reported recall/AUC per regime), because that
  model cannot be run on emails that carry no URL.

This is disclosed openly; the fusion *method* is exactly what you would deploy on real
paired traffic — only the URL channel's numbers are a calibrated stand-in.

## Headline result (held-out)

| Model | Recall | F1 | MCC | AUC |
|---|---|---|---|---|
| URL only | 0.77 | 0.87 | 0.82 | 0.95 |
| Content only | 0.99 | 0.99 | 0.99 | 1.00 |
| **Fusion (stacked)** | **1.00** | **1.00** | **1.00** | **1.00** |

Per-regime recall on phishing: URL-evasion **0.15 → 1.00**, content-evasion **0.96 → 0.99**,
and **0** phishing missed that either channel could have caught.

## Improving the fusion (v2)

Four research-grounded upgrades, each aimed at a documented weakness of the two projects
(refs: Wolpert 1992; Zadrozny & Elkan 2002; Elkan 2001; El-Yaniv & Wiener 2010):

1. **Per-channel calibration** (isotonic, before fusing) — cuts each channel's calibration
   error 3–5× (URL ECE **0.056 → 0.015**, content **0.017 → 0.003**).
2. **Confidence / disagreement meta-features** in the stacker.
3. **Cost-optimal threshold** (minimise `C_FP·FP + C_FN·FN`, the shared 5:1 cost) instead
   of a blind 0.5 — cuts expected cost **15 → 7 (−53%)** at equal F1.
4. **Missing-channel fallback + selective prediction** (defer the uncertain to human review).

| Stress scenario | URL only | Content only | Fusion v1 | Fusion v2 |
|---|---|---|---|---|
| Both-channel evasion (text **and** link attacked) | 0.38 | 0.00 | 0.20 | **0.56** |
| Missing URL channel (mail has no link) | — | 0.69 | 0.95 | **0.99** |

v2 nearly **triples** recall when both channels are attacked at once, and degrades
gracefully when a channel is absent.
