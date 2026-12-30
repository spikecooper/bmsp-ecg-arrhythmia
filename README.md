# From Raw ECG to Arrhythmia Classification: a reproducible classical pipeline on MIT-BIH

Course design project for **Biomedical Signal Processing (BMSP)**.
Author: Sufan Huang, student ID 2315103008.

This repository contains the complete, runnable code behind the course design report
*"From Raw ECG to Arrhythmia Classification: A Reproducible Classical Pipeline on the
MIT-BIH Database"*. From raw 360 Hz Holter records it

1. detects QRS complexes with a stage-by-stage Pan–Tompkins detector on the raw lead
   (the detector applies its own 5–15 Hz band-pass) and scores them against the
   expert annotations (±125 ms one-to-one matching),
2. conditions the MLII lead with a 0.5–40 Hz zero-phase band-pass for the beat windows,
3. segments every annotated beat into an R-anchored 0.6 s window resampled to 200 samples,
4. describes it with 35 features (8 rhythm, 10 morphology, 5 db4 wavelet energies,
   12 PCA shape components; two of the morphology columns are constant by construction),
5. trains six configurations — RBF-SVM and random forest × {none, class weights,
   resampling} — on 22 patients (DS1) and tests them on the 21 unseen patients of DS2,
6. writes every metric, the diagnostic analysis and every figure of the report.

## Headline results (seed-fixed, reproducible)

| Stage | Setting | Result |
|---|---|---|
| QRS detection | Pan–Tompkins, 43 records, 97,482 annotated beats | Se **99.34 %**, PPV **99.15 %** (TP 96,834, FP 834, FN 648) |
| Beat classification | random forest, no imbalance handling, 46,437 test beats | accuracy **94.83 %**, κ **0.690**, macro F1 **0.515**, F1(N/S/V/F) = 0.972 / 0.143 / 0.944 / 0.000 |
| Imbalance strategies | class weights / resampling to 10,000 beats per class | do **not** improve the random forest (macro F1 0.501 / 0.511) and cost the SVM accuracy (86.80 % → 80.73 % / 75.47 %) |
| Diagnostic baseline | rule `rr_prev / rr_ref < τ`, τ swept 0.40–1.00 | best supraventricular F1 **0.127** at τ = 0.66 (recall 13.5 %, precision 12.1 %) |

Interpretation: the supraventricular class (S) is *representation-limited*, not
classifier-limited. 88.9 % of S beats are classified as normal, and no threshold on
the RR interval can do better than F1 ≈ 0.13 on the same features. The full argument
is in Section 5 of the report.

## Repository layout

```
.
├── README.md
├── requirements.txt
├── src/
│   ├── download_data.py     # fetch MIT-BIH (48 records) from PhysioNet
│   ├── ecg_pipeline.py      # DSP library: filters, detector, features, models
│   ├── run_ecg.py           # experiment driver: detection + 6 classification settings
│   ├── analyse.py           # diagnostics: bookkeeping, error analysis, importances, RR rule
│   └── make_figures.py      # regenerates all six figures of the report
├── results/
│   ├── ecg_results.json     # every metric: per record, per class, per configuration
│   ├── ecg_arrays.npz       # features, labels, predictions, PCA variance
│   ├── analysis.json        # diagnostic numbers quoted in Sections 4 and 5
│   └── run_log.txt          # console log of the reference run
├── figures/                 # figures of the report (PNG, 220 dpi)
└── data/                    # created by download_data.py, not tracked (≈ 88 MB)
```

## Requirements

Python 3.10 or newer (developed with Python 3.13.14). The packages are listed in
`requirements.txt`:

| Package | Version used | Used for |
|---|---|---|
| numpy | 2.5.5 | arrays, resampling of beats, vectorised feature blocks |
| scipy | 1.18.1 | Butterworth filters, `filtfilt`, peak finding, skewness/kurtosis |
| scikit-learn | 1.10.0 | PCA, StandardScaler, SVC, RandomForestClassifier, metrics |
| PyWavelets | 1.8.0 | db4 discrete wavelet transform |
| wfdb | 7.1.0 | reading `.hea/.dat/.atr` records |
| matplotlib | 3.11.2 | figures |

```bash
python -m venv .venv && .venv\Scripts\activate      # Windows
pip install -r requirements.txt
```

## Getting the data

The MIT-BIH Arrhythmia Database is public on PhysioNet and distributed under the
Open Data Commons Attribution License v1.0. Download the 48 records (≈ 88 MB) with

```bash
python src/download_data.py --out data/mitdb
```

The script fetches `*.hea`, `*.dat` and `*.atr` for the 48 official records, skips
files that already exist and prints the number of files downloaded. It uses only the
Python standard library, so no PhysioNet account or extra package is needed.
(`wfdb.dl_database` also works but requires `pip install "wfdb[cloud]"` in wfdb 7.)

## Reproducing the report

From the repository root, on a laptop CPU (no GPU):

```bash
python src/download_data.py --out data/mitdb           # once, ≈ 88 MB
python src/run_ecg.py --data data/mitdb --out results  # ≈ 90 s
python src/analyse.py --data data/mitdb --results results                      # ≈ 15 s
python src/make_figures.py --data data/mitdb --results results --out figures   # ≈ 30 s
```

`run_ecg.py` prints one line per record, then the pooled detection result and one
line per configuration. The tail of the reference run (`results/run_log.txt`) is:

```
[detection] pooled Se=0.9934 PPV=0.9915 TP=96834 FP=834 FN=648
[pca] explained variance of 12 components: 0.975
[counts] {'N': {'DS1': 45851, 'DS2': 41602, 'total': 87453}, 'S': {'DS1': 944, ...}, ...}
[svm_none        ] acc=0.8680 kappa=0.4606 macroF1=0.5051 macroNSV=0.6728 f1/class=['0.926', '0.173', '0.919', '0.002'] (14.0 s)
[svm_weights     ] acc=0.8073 kappa=0.3603 macroF1=0.5038 macroNSV=0.6713 f1/class=['0.887', '0.202', '0.925', '0.001'] (18.3 s)
[svm_resampling  ] acc=0.7547 kappa=0.3089 macroF1=0.4727 macroNSV=0.6299 f1/class=['0.852', '0.202', '0.835', '0.001'] (14.5 s)
[rf_none         ] acc=0.9483 kappa=0.6899 macroF1=0.5147 macroNSV=0.6862 f1/class=['0.972', '0.143', '0.944', '0.000'] (13.8 s)
[rf_weights      ] acc=0.9248 kappa=0.5947 macroF1=0.5012 macroNSV=0.6672 f1/class=['0.959', '0.097', '0.945', '0.003'] (7.6 s)
[rf_resampling   ] acc=0.9035 kappa=0.5519 macroF1=0.5114 macroNSV=0.6810 f1/class=['0.946', '0.161', '0.936', '0.003'] (4.4 s)
[done] total 91.1 s -> results
```

Accuracy, κ and macro F1 are deterministic for a fixed library stack (a different
numpy/scikit-learn release can move the fourth decimal, so the reference run is
shipped in `results/`); the wall-clock times in parentheses vary by about ±1 s between
runs. When figures are needed, `make_figures.py` reloads the
records once more (for the raw detection trace and the class templates) and reads
`results/ecg_results.json` and `results/ecg_arrays.npz` for everything else.

## What the scripts do

| Script | Role |
|---|---|
| `src/download_data.py` | Downloads 48 records × 3 files from `https://physionet.org/files/mitdb/1.0.0/` with a 16-thread retry loop. |
| `src/ecg_pipeline.py` | Pure functions only (no experiment logic): `bandpass`, `pan_tompkins`, `match_peaks`, `load_record`, `rr_features`, `segment_beats`, `normalise_beat`, `extract_features`, `resample_balanced`, `make_model`. |
| `src/run_ecg.py` | Reads the 43 usable records, evaluates detection per record, fits the PCA on DS1 only, extracts the 35 features, trains and tests the six configurations, writes `results/ecg_results.json` + `results/ecg_arrays.npz`. |
| `src/analyse.py` | Reproduces the secondary numbers of the report: annotation bookkeeping (97,482 beats, 15 Q, 33 invalid windows), detector error analysis per record, forest impurity importances, and the RR-only threshold sweep; writes `results/analysis.json`. |
| `src/make_figures.py` | Produces the six figures: detection trace (record 100), class distribution, beat templates + RR plane, confusion matrix, per-class F1 by strategy, feature importance (forest refitted on the unstandardised features). |

## Library reference (`src/ecg_pipeline.py`)

| Function | Signature (defaults) | Purpose |
|---|---|---|
| `bandpass` | `(x, fs=360, lo=0.5, hi=40.0, order=3)` | zero-phase Butterworth band-pass via `filtfilt` |
| `pan_tompkins` | `(x, fs=360)` | 5–15 Hz band-pass → 5-point derivative → square → 150 ms moving average → adaptive double threshold with 200 ms refractory and search-back → refinement to max `|x|` in ±100 ms; returns sample indices |
| `match_peaks` | `(det, ref, fs=360, tol=0.125)` | greedy one-to-one matching inside ±125 ms (stricter than the 150 ms window of ANSI/AAMI EC57), returns `(tp, fp, fn)` |
| `load_record` | `(rec_path, lead="auto")` | reads record with wfdb, selects MLII by name (falls back to the first V lead, else channel 0), returns signal, fs, annotated beat samples, beat symbols, lead name |
| `rr_features` | `(r_peaks, fs=360)` | 8 rhythm features per beat: `rr_prev, rr_next, rr_local, rr_prev/rr_local, rr_prev−rr_local, rr_prev/rr_ref, rr_next/rr_ref, mean/rr_ref` |
| `segment_beats` | `(signal, r_peaks, fs=360, pre=0.25, post=0.35, n=200)` | cuts an R-anchored window and resamples it to 200 samples; returns segments and a validity mask |
| `normalise_beat` | `(seg)` | zero mean, unit peak-to-peak |
| `extract_features` | `(beats, rhs, valid, pca)` | stacks rhythm (8) + morphology (10) + db4 wavelet energies (5) + PCA shape (12) = 35 columns; after normalisation `beat_mean` ≡ 0 and `beat_ptp` ≡ 1, so 33 columns are informative |
| `resample_balanced` | `(X, y, target=10000, seed=0)` | under-samples large classes, over-samples small ones with replacement |
| `make_model` | `(kind, balanced)` | `"svm"`: `SVC(C=10, gamma="scale")`; `"rf"`: `RandomForestClassifier(300 trees, min_samples_leaf=2)` |

## Constants that define the experiment

| Constant | Value | Meaning |
|---|---|---|
| `FS` | 360.0 | sampling frequency (Hz) |
| `WINDOW_PRE`, `WINDOW_POST`, `WINDOW_N` | 0.25 s, 0.35 s, 200 | segmentation window and resampled length |
| `PCA_COMPONENTS` | 12 | retained 97.5 % of the variance of the training beats |
| `WAVELET`, `WAVELET_LEVEL` | `"db4"`, 4 | wavelet family and depth (5 energy bands) |
| `RESAMPLE_TARGET` | 10,000 | beats per class after resampling (40,000 total) |
| `SEED` | 0 | seed of the resampling, forest and PCA |
| DS1 / DS2 | 22 / 21 records | canonical inter-patient split of de Chazal et al. (2004) |
| excluded records | 102, 104, 107, 217 (paced), 213 (fusion-heavy) | see report Section 2.3 |

## Results files

`results/ecg_results.json` contains:

- `records`, `split` — the 43 record names and their DS1/DS2 assignment;
- `detection` — pooled TP/FP/FN, Se, PPV, per-record statistics;
- `class_counts` — N/S/V/F counts in DS1, DS2 and in total;
- `classification` — for each of the six `svm_*` / `rf_*` configurations: accuracy,
  Cohen's κ, macro F1 over the classes present (N,S,V,F), macro F1 over N,S,V,
  per-class precision/recall/F1/support, the 4×4 confusion matrix and the training
  time.

`results/analysis.json` contains the diagnostics that back the secondary claims of
the report: `corpus` (beat annotations, class-Q beats, invalid windows, non-beat
symbols), `detection_errors` (per record: runs of missed beats, QRS amplitude of
missed vs detected beats, distance of false positives to the nearest annotation, and
for record 207 the ventricular-flutter intervals and false-positive bursts),
`feature_importance` (family shares, top 15, zero-importance columns) and `rr_rule`
(threshold sweep, best threshold, S/N distribution of `rr_prev/rr_ref`).

`results/ecg_arrays.npz` contains `Xtr, ytr, Xte, yte`, `feature_names`,
`pca_variance`, `record_test` (record id of every test beat) and the prediction
vector of every configuration (`pred_svm_none`, ...). It is the file used by
`make_figures.py` and it lets anyone recompute a confusion matrix or a ROC curve
without re-running the pipeline.

## Expected figures (`figures/`)

| File | Content |
|---|---|
| `fig_detection.png` | record 100, 10 s excerpt: raw signal, conditioned signal, detections vs annotations |
| `fig_class_distribution.png` | N/S/V/F counts in DS1 and DS2 (log scale) |
| `fig_templates.png` | (a) mean normalised beat ± 1 SD per class; (b) `rr_prev/rr_median` vs `rr_next/rr_median` on DS2 |
| `fig_confusion.png` | row-normalised confusion matrix of `rf_none` |
| `fig_balancing.png` | per-class F1 vs imbalance strategy, both classifiers |
| `fig_importance.png` | 15 most important features of the random forest |

## Troubleshooting

| Symptom | Cause and fix |
|---|---|
| `FileNotFoundError: ... 100.dat` | data not downloaded or wrong `--data` path; run `download_data.py` and pass `--data data/mitdb` |
| `ModuleNotFoundError: physionet` | only if you use `wfdb.dl_database`; use `download_data.py` or `pip install "wfdb[cloud]"` |
| `OverflowError` / NaN when loading a record | a record contains NaN samples; `load_record` interpolates them, so check you are not pointing at a partial download |
| Results differ in the 4th decimal | a different numpy/scipy/scikit-learn version; pin the versions of `requirements.txt` |
| Training time in `results` differs | wall-clock times depend on CPU load; every metric is deterministic |
| `matplotlib` window does not open | headless use is expected (`Agg` backend); figures are written to `figures/` |
| `--skip-svm` | fast smoke test of the data path (runs only the three random-forest configurations) |

## Known limitations

- Single lead (MLII); the second lead is not used.
- Beat classification is evaluated at annotated R-peak positions, not at detected
  peaks, so detector errors and classifier errors are reported separately.
- Five of the 48 records are excluded (four paced, one fusion-dominated); the fusion
  class then has only 26 test beats and its F1 is not informative.
- No hyper-parameter search and no confidence intervals were computed.
- Two of the 35 features (`beat_mean`, `beat_ptp`) are constant after per-beat
  normalisation and carry no information; the forest's impurity importances are
  computed on the unstandardised features, where they stay exactly zero.

## Citation and licence

If you use this code, please cite the database and the two classical references:

- G. B. Moody and R. G. Mark, "The impact of the MIT-BIH Arrhythmia Database",
  *IEEE Eng. Med. Biol. Mag.*, 20(3):45–50, 2001.
- J. Pan and W. J. Tompkins, "A real-time QRS detection algorithm",
  *IEEE Trans. Biomed. Eng.*, 32(3):230–236, 1985.
- P. de Chazal, M. O'Dwyer, R. B. Reilly, "Automatic classification of heartbeats
  using ECG morphology and heartbeat interval features",
  *IEEE Trans. Biomed. Eng.*, 51(7):1196–1206, 2004.

The MIT-BIH data are distributed by PhysioNet under the Open Data Commons
Attribution License v1.0; this repository contains code only and no signal data.
The code in this repository is released for the purpose of the BMSP course project.
