"""Core signal-processing library for the MIT-BIH ECG arrhythmia pipeline.

The module is deliberately dependency-light (numpy, scipy, pywt, wfdb, scikit-learn)
and contains no experiment logic; every function can be imported and unit-tested on
a single record.  The experiment driver lives in ``run_ecg.py``.

Pipeline stages
---------------
bandpass          : 0.5-40 Hz zero-phase Butterworth conditioning (used for segmentation)
pan_tompkins      : QRS detection on the raw lead (5-15 Hz band-pass -> derivative ->
                    square -> integrate -> adaptive thresholds -> refinement)
match_peaks       : one-to-one +/-125 ms matching against expert annotations
load_record       : read one record, pick the MLII lead by name, decode AAMI labels
rr_features       : eight rhythm features per beat
segment_beats     : R-anchored [-0.25, +0.35] s window resampled to 200 samples
extract_features  : 35 features per beat (rhythm, morphology, wavelet, PCA shape)
resample_balanced : majority under-sampling + minority over-sampling to a common size
"""
from __future__ import annotations

import numpy as np
import pywt
import wfdb
from scipy.signal import butter, filtfilt, find_peaks
from scipy.stats import kurtosis, skew

# --------------------------------------------------------------------------- #
# Constants
# --------------------------------------------------------------------------- #
FS = 360.0                      # MIT-BIH sampling frequency (Hz)
WINDOW_PRE = 0.25               # seconds kept before the R peak
WINDOW_POST = 0.35              # seconds kept after the R peak
WINDOW_N = 200                  # samples after linear resampling
PCA_COMPONENTS = 12
WAVELET = "db4"
WAVELET_LEVEL = 4
RESAMPLE_TARGET = 10_000
SEED = 0

# AAMI super-class mapping (de Chazal et al.).  Symbols not listed here are
# rhythm / non-beat annotations and are dropped.
AAMI_MAP = {
    "N": "N", "L": "N", "R": "N", "e": "N", "j": "N",
    "A": "S", "a": "S", "J": "S", "S": "S",
    "V": "V", "E": "V",
    "F": "F",
    "/": "Q", "f": "Q", "Q": "Q",
}
CLASSES = ["N", "S", "V", "F"]
MODEL_CLASSES = ["N", "S", "V", "F"]      # classes kept for classification
BEAT_SYMBOLS = set(AAMI_MAP)


# --------------------------------------------------------------------------- #
# 1. Conditioning
# --------------------------------------------------------------------------- #
def bandpass(x: np.ndarray, fs: float = FS, lo: float = 0.5,
             hi: float = 40.0, order: int = 3) -> np.ndarray:
    """Zero-phase Butterworth band-pass (forward-backward, no peak shift).

    ``filtfilt`` applies the filter twice, so a third-order design gives an
    effective sixth-order response.  The conditioned signal feeds the beat
    segmentation; the detector runs its own 5-15 Hz stage on the raw lead.
    """
    nyq = fs / 2.0
    b, a = butter(order, [lo / nyq, min(hi / nyq, 0.99)], btype="band")
    return filtfilt(b, a, x)


# --------------------------------------------------------------------------- #
# 2. QRS detection (Pan-Tompkins, 1985)
# --------------------------------------------------------------------------- #
def pan_tompkins(x: np.ndarray, fs: float = FS) -> np.ndarray:
    """Return the sample indices of the detected R peaks.

    Stages
    ------
    1. 5-15 Hz band-pass (maximises QRS energy relative to P/T waves)
    2. five-point derivative (slope emphasis)
    3. squaring (non-linear amplification of large slopes, sign removal)
    4. 150 ms moving-window integration (one hump per QRS)
    5. adaptive double threshold with 200 ms refractory period and search-back
    6. refinement to the local maximum of |x_bandpass| inside +/-100 ms
    """
    x = np.asarray(x, dtype=float)
    nyq = fs / 2.0
    b, a = butter(2, [5.0 / nyq, 15.0 / nyq], btype="band")
    xb = filtfilt(b, a, x)

    dx = np.convolve(xb, np.array([1.0, 2.0, 0.0, -2.0, -1.0]) / 8.0, mode="same")
    sq = dx ** 2

    w = int(round(0.150 * fs))
    integ = np.convolve(sq, np.ones(w) / w, mode="same")

    cand, _ = find_peaks(integ, distance=int(round(0.200 * fs)))

    # threshold initialisation on the first two seconds
    seed = integ[: int(2 * fs)]
    spki = 0.25 * float(seed.max())
    npki = float(seed.mean())
    rr_mean = None          # running mean RR interval in samples
    refractory = int(round(0.200 * fs))

    accepted = []
    last = -10 ** 9
    for p in cand:
        v = float(integ[p])
        thr1 = npki + 0.25 * (spki - npki)
        thr2 = 0.5 * thr1
        long_gap = (p - last) > 1.66 * (rr_mean if rr_mean else fs)
        if v > thr1 or (v > thr2 and long_gap):
            accepted.append(p)
            spki = 0.125 * v + 0.875 * spki
            if rr_mean is None:
                rr_mean = float(p - last) if last > 0 else float(fs)
            else:
                rr_mean = 0.125 * (p - last) + 0.875 * rr_mean
            last = p
        elif v > thr2:
            spki = 0.25 * v + 0.75 * spki      # possible QRS, not a beat
        else:
            npki = 0.125 * v + 0.875 * npki

    if not accepted:
        return np.array([], dtype=int)

    # refinement: local maximum of |x_bandpass| inside +/-100 ms
    half = int(round(0.100 * fs))
    refined = []
    for p in accepted:
        lo, hi = max(0, p - half), min(len(xb), p + half + 1)
        refined.append(lo + int(np.argmax(np.abs(xb[lo:hi]))))
    refined = sorted(refined)

    # refractory enforcement: keep the larger deflection when two peaks collide
    keep = [refined[0]]
    for j in refined[1:]:
        if j - keep[-1] < refractory:
            if abs(xb[j]) > abs(xb[keep[-1]]):
                keep[-1] = j
        else:
            keep.append(j)
    return np.asarray(keep, dtype=int)


def match_peaks(det: np.ndarray, ref: np.ndarray, fs: float = FS,
                tol: float = 0.125):
    """One-to-one greedy matching inside +/- ``tol`` seconds.

    125 ms is slightly stricter than the 150 ms acceptance window of
    ANSI/AAMI EC57.  Returns (tp, fp, fn).
    """
    det = np.asarray(det, dtype=int)
    ref = np.asarray(ref, dtype=int)
    tol_n = int(round(tol * fs))
    used = np.zeros(len(ref), dtype=bool)
    tp = fp = 0
    for d in det:
        if ref.size == 0:
            fp += 1
            continue
        i = int(np.searchsorted(ref, d))
        best, best_d = -1, tol_n + 1
        for k in (i - 1, i):
            if 0 <= k < ref.size and not used[k]:
                dist = abs(int(ref[k]) - int(d))
                if dist < best_d:
                    best_d, best = dist, k
        if best >= 0:
            used[best] = True
            tp += 1
        else:
            fp += 1
    fn = int((~used).sum())
    return tp, fp, fn


# --------------------------------------------------------------------------- #
# 3. Data access
# --------------------------------------------------------------------------- #
def _select_lead(sig_names, lead="auto") -> int:
    """Choose the channel index: MLII when present, else first V lead, else 0."""
    names = [s.upper() for s in sig_names]
    if lead != "auto":
        return names.index(lead.upper())
    if "MLII" in names:
        return names.index("MLII")
    for pref in ("V5", "V2", "V1", "V4", "V3", "V6"):
        if pref in names:
            return names.index(pref)
    return 0


def load_record(rec_path: str, lead: str = "auto"):
    """Read one MIT-BIH record.

    Returns (signal, fs, beat_samples, beat_symbols, lead_name).  ``beat_samples``
    and ``beat_symbols`` contain every annotation whose symbol is a beat symbol
    in the AAMI map (that includes the paced/unclassifiable class Q).
    """
    rec = wfdb.rdrecord(rec_path)
    ann = wfdb.rdann(rec_path, "atr")
    idx = _select_lead(rec.sig_name, lead)
    x = np.asarray(rec.p_signal[:, idx], dtype=float)
    if np.isnan(x).any():                     # rare; linear fill
        ok = ~np.isnan(x)
        x = np.interp(np.arange(len(x)), np.flatnonzero(ok), x[ok])
    symbols = np.asarray(ann.symbol)
    keep = np.isin(symbols, list(BEAT_SYMBOLS))
    return x, float(rec.fs), np.asarray(ann.sample)[keep], symbols[keep], rec.sig_name[idx]


# --------------------------------------------------------------------------- #
# 4. Rhythm features and segmentation
# --------------------------------------------------------------------------- #
def rr_features(r_peaks: np.ndarray, fs: float = FS) -> np.ndarray:
    """Eight rhythm features per annotated beat: (n, 8).

    Columns: rr_prev, rr_next, rr_local, rr_prev/rr_local, rr_prev-rr_local,
    rr_prev/rr_ref, rr_next/rr_ref, mean(rr_prev, rr_next)/rr_ref, where rr_ref
    is the median RR interval of the record (the patient's prevailing rate).
    """
    r = np.asarray(r_peaks, dtype=float)
    n = r.size
    rr = np.diff(r) / fs
    if rr.size == 0:
        return np.zeros((n, 8))
    prev = np.full(n, np.nan)
    nxt = np.full(n, np.nan)
    prev[1:] = rr
    nxt[:-1] = rr
    local = np.full(n, np.nan)
    for i in range(n):
        seg = rr[max(0, i - 5): min(rr.size, i + 5)]
        if seg.size:
            local[i] = np.median(seg)
    ref = np.nanmedian(rr)

    feats = np.column_stack([
        prev, nxt, local,
        prev / local, prev - local,
        prev / ref, nxt / ref, 0.5 * (prev + nxt) / ref,
    ])
    # first/last beat of a record have no full context: fill with the median
    for j in range(feats.shape[1]):
        col = feats[:, j]
        bad = ~np.isfinite(col)
        if bad.any():
            col[bad] = np.nanmedian(col) if np.isfinite(col[~bad]).any() else 0.0
    return np.nan_to_num(feats)


def segment_beats(signal: np.ndarray, r_peaks: np.ndarray, fs: float = FS,
                  pre: float = WINDOW_PRE, post: float = WINDOW_POST,
                  n: int = WINDOW_N):
    """Cut an R-anchored window and resample it linearly to ``n`` samples."""
    pre_n, post_n = int(round(pre * fs)), int(round(post * fs))
    grid_src = np.linspace(0.0, 1.0, pre_n + post_n)
    grid_dst = np.linspace(0.0, 1.0, n)
    out = np.zeros((len(r_peaks), n)); valid = np.zeros(len(r_peaks), dtype=bool)
    for i, r in enumerate(r_peaks):
        lo, hi = int(r) - pre_n, int(r) + post_n
        if lo >= 0 and hi <= len(signal):
            out[i] = np.interp(grid_dst, grid_src, signal[lo:hi])
            valid[i] = True
    return out, valid


def normalise_beat(seg: np.ndarray) -> np.ndarray:
    """Zero mean, unit peak-to-peak amplitude."""
    return (seg - seg.mean()) / (np.ptp(seg) + 1e-9)


# --------------------------------------------------------------------------- #
# 5. Feature extraction (35 features)
# --------------------------------------------------------------------------- #
def feature_names():
    """Names of the 35 columns returned by :func:`extract_features`."""
    return (
        ["rr_prev", "rr_next", "rr_local", "rr_prev_local", "rr_prev_local_diff",
         "rr_prev_ref", "rr_next_ref", "rr_mean_ref"]
        + ["beat_min", "beat_max", "beat_ptp", "beat_mean", "beat_std", "beat_skew",
           "beat_kurt", "beat_absarea", "beat_energy", "beat_zerocross"]
        + [f"wav_e{i}" for i in range(5)]
        + [f"pca_{i + 1}" for i in range(PCA_COMPONENTS)]
    )


def extract_features(beats: np.ndarray, rhs: np.ndarray, valid: np.ndarray,
                     pca=None):
    """Compute the 35-dimensional feature vector of every segmented beat.

    Parameters
    ----------
    beats : (n, WINDOW_N) raw segments
    rhs   : (n, 8) rhythm features from :func:`rr_features`
    valid : (n,) boolean, False when the window fell outside the record
    pca   : fitted sklearn PCA (n_components=PCA_COMPONENTS) or None.  If None a
            zero block is returned for the PCA columns (used when fitting it).

    Note: because :func:`normalise_beat` fixes the mean at 0 and the
    peak-to-peak amplitude at 1, the ``beat_mean`` and ``beat_ptp`` columns are
    constant (0 and 1) and carry no information; they are kept so that the
    descriptor has a fixed layout.
    """
    n = beats.shape[0]
    bp = np.zeros((n, beats.shape[1]))
    for i in range(n):
        bp[i] = normalise_beat(beats[i]) if valid[i] else 0.0

    # --- morphology (10) ---------------------------------------------------
    c = bp - bp.mean(axis=1, keepdims=True)
    morph = np.column_stack([
        bp.min(axis=1), bp.max(axis=1), np.ptp(bp, axis=1), bp.mean(axis=1),
        bp.std(axis=1), skew(bp, axis=1), kurtosis(bp, axis=1),
        np.abs(c).mean(axis=1), np.sum(c ** 2, axis=1) / bp.shape[1],
        np.sum(np.diff(np.signbit(c).astype(int), axis=1) != 0, axis=1),
    ])
    morph[~valid] = 0.0

    # --- wavelet energies (5) ----------------------------------------------
    wav = np.zeros((n, WAVELET_LEVEL + 1))
    for i in range(n):
        if not valid[i]:
            continue
        coeffs = pywt.wavedec(bp[i], WAVELET, level=WAVELET_LEVEL)
        e = np.array([np.sum(c_ ** 2) for c_ in coeffs])
        wav[i] = e / (e.sum() + 1e-12)
    wav[~valid] = 0.0

    # --- PCA shape (12) ----------------------------------------------------
    if pca is not None:
        shape = pca.transform(bp)
        shape[~valid] = 0.0
    else:
        shape = np.zeros((n, PCA_COMPONENTS))

    rhs = np.array(rhs, dtype=float, copy=True)   # do not zero the caller's array
    rhs[~valid] = 0.0
    return np.hstack([rhs, morph, wav, shape])


# --------------------------------------------------------------------------- #
# 6. Imbalance handling and classifiers
# --------------------------------------------------------------------------- #
def resample_balanced(X: np.ndarray, y: np.ndarray,
                      target: int = RESAMPLE_TARGET, seed: int = SEED):
    """Pull every class to ``target`` beats: under-sample the majority,
    over-sample the minorities with replacement."""
    rng = np.random.default_rng(seed)
    idx = []
    for c in np.unique(y):
        ii = np.flatnonzero(y == c)
        if ii.size >= target:
            idx.append(rng.choice(ii, size=target, replace=False))
        else:
            idx.append(rng.choice(ii, size=target, replace=True))
    keep = np.concatenate(idx)
    rng.shuffle(keep)
    return X[keep], y[keep]


def make_model(kind: str, balanced: bool):
    """Create one of the two classifier families.

    kind      : "svm" (RBF, C=10) or "rf" (300 trees, min_samples_leaf=2)
    balanced  : re-weight the loss by inverse class frequency
    """
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.svm import SVC

    if kind == "svm":
        return SVC(C=10.0, gamma="scale", kernel="rbf",
                   class_weight="balanced" if balanced else None)
    if kind == "rf":
        return RandomForestClassifier(
            n_estimators=300, min_samples_leaf=2, n_jobs=-1, random_state=SEED,
            class_weight="balanced_subsample" if balanced else None)
    raise ValueError(kind)
