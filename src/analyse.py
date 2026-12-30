"""Diagnostic analyses quoted in Sections 4 and 5 of the course design report.

Usage
-----
    python src/analyse.py --data data/mitdb --results results

``run_ecg.py`` produces the headline metrics (Tables 5--7 of the report).  The
secondary numbers --- the annotation bookkeeping, the error analysis of the
detector, the family shares of the forest's impurity importance and the RR-only
baseline --- are produced here from the same arrays and the same detector, so
that every value in the report can be regenerated from the repository.

Inputs : <results>/ecg_results.json, <results>/ecg_arrays.npz, the records
Output : <results>/analysis.json
"""
from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np
import wfdb
from sklearn.ensemble import RandomForestClassifier

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import ecg_pipeline as ep  # noqa: E402

BEAT_SYMBOLS = set("NLRVeAjJSaVEFfQ/")    # AAMI beat symbols + unclassifiable
AMP_PRE, AMP_POST = 0.100, 0.100          # +-100 ms window for the QRS amplitude


def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/mitdb")
    ap.add_argument("--results", default="results")
    return ap.parse_args()


def assign(det, ref, fs, tol=0.125):
    """One-to-one greedy assignment, same rule as ecg_pipeline.match_peaks.

    Returns (matched_ref_indices, unmatched_detection_indices).
    """
    tol_n = int(round(tol * fs))
    used = np.zeros(len(ref), dtype=bool)
    matched, false_pos = [], []
    for j, d in enumerate(det):
        i = int(np.searchsorted(ref, d))
        best, best_d = -1, tol_n + 1
        for k in (i - 1, i):
            if 0 <= k < len(ref) and not used[k]:
                dist = abs(int(ref[k]) - int(d))
                if dist < best_d:
                    best_d, best = dist, k
        if best >= 0:
            used[best] = True
            matched.append(best)
        else:
            false_pos.append(j)
    return np.asarray(matched, dtype=int), np.asarray(false_pos, dtype=int)


def runs_of(idx):
    """Number and length of the longest run of consecutive indices."""
    if idx.size == 0:
        return 0, 0
    br = np.split(idx, np.flatnonzero(np.diff(idx) > 1) + 1)
    return len(br), max(len(b) for b in br)


def vfl_brackets(ann):
    """Intervals bracketed by '[' ... ']' (ventricular flutter) in seconds."""
    s = np.asarray(ann.sample) / 360.0
    op = [t for t, sy in zip(s, ann.symbol) if sy == "["]
    cl = [t for t, sy in zip(s, ann.symbol) if sy == "]"]
    return list(zip(op, cl))


def amp_ptp(xb, samples, fs):
    pre, post = int(round(AMP_PRE * fs)), int(round(AMP_POST * fs))
    return np.array([np.ptp(xb[max(0, s - pre): min(len(xb), s + post)])
                     for s in samples])


def detection_analysis(records, data_dir):
    """Annotation bookkeeping and the error analysis of the detector."""
    corpus = {"beat_annotations": 0, "q_beats": 0, "invalid_windows": {},
              "non_beat_symbols": {}}
    per_record = {}
    for rec in records:
        path = os.path.join(data_dir, rec)
        x, fs, r_ann, sym, lead = ep.load_record(path)
        ann = wfdb.rdann(path, "atr")
        corpus["beat_annotations"] += int(r_ann.size)
        labels = np.array([ep.AAMI_MAP[s] for s in sym])
        corpus["q_beats"] += int((labels == "Q").sum())
        for s_ in ann.symbol:
            if s_ not in BEAT_SYMBOLS:
                corpus["non_beat_symbols"][s_] = corpus["non_beat_symbols"].get(s_, 0) + 1

        xb = ep.bandpass(x, fs)
        det = ep.pan_tompkins(x, fs)
        matched, fp_idx = assign(det, r_ann, fs)
        miss = np.setdiff1d(np.arange(r_ann.size), matched)
        _, valid = ep.segment_beats(xb, r_ann, fs)
        for s_ in labels[~valid]:
            corpus["invalid_windows"][s_] = corpus["invalid_windows"].get(s_, 0) + 1

        fps = det[fp_idx]
        row = {"lead": lead, "n_beats": int(r_ann.size), "tp": int(matched.size),
               "fp": int(fps.size), "fn": int(miss.size),
               "se": float(matched.size / max(r_ann.size, 1)),
               "ppv": float(matched.size / max(det.size, 1))}
        if miss.size:
            row["fn_runs"], row["fn_longest_run"] = runs_of(miss)
            am, ad = amp_ptp(xb, r_ann[miss], fs), amp_ptp(xb, r_ann[matched], fs)
            row["amp_missed_mv"] = float(np.median(am))
            row["amp_detected_mv"] = float(np.median(ad))
        if fps.size:
            dist = np.abs(fps[:, None] - r_ann[None, :]).min(axis=1) / fs
            row["fp_nearest_ann_median_s"] = float(np.median(dist))
            row["fp_nearest_ann_max_s"] = float(dist.max())
            row["fp_within_045s"] = int((dist < 0.45).sum())
            brk = vfl_brackets(ann)
            if brk:
                inside = np.array([any(a <= t / fs <= b for a, b in brk) for t in fps])
                row["fp_inside_vfl"] = int(inside.sum())
                row["vfl_intervals_s"] = [[round(a, 1), round(b, 1)] for a, b in brk]
                gaps = np.diff(np.sort(fps))
                bursts = sorted(np.split(np.sort(fps), np.flatnonzero(gaps > 3 * fs) + 1),
                                key=len, reverse=True)
                row["bursts"] = [{"n": int(b.size), "from_s": round(b[0] / fs, 1),
                                  "to_s": round(b[-1] / fs, 1),
                                  "mean_spacing_s": round((b[-1] - b[0]) / fs / max(b.size - 1, 1), 2)}
                                 for b in bursts if b.size > 1]
        per_record[rec] = row
    corpus["invalid_windows"]["total"] = sum(
        v for k, v in corpus["invalid_windows"].items() if k != "total")
    return corpus, per_record


def importance_analysis(Xtr, ytr, names):
    rf = RandomForestClassifier(n_estimators=300, min_samples_leaf=2, n_jobs=-1,
                                random_state=ep.SEED).fit(Xtr, ytr)
    imp = rf.feature_importances_
    fam = {"rhythm": 8, "morphology": 10, "wavelet": 5, "pca": 12}
    shares, i = {}, 0
    for k, n in fam.items():
        shares[k] = float(imp[i:i + n].sum())
        i += n
    order = np.argsort(-imp)
    return {
        "family_shares": shares,
        "top15": [{"feature": names[j], "importance": round(float(imp[j]), 4)}
                  for j in order[:15]],
        "zero_importance": [names[j] for j in range(len(names)) if imp[j] == 0.0],
    }


def rr_baseline(Xte, yte, names):
    """One-feature rule: flag S when rr_prev/rr_ref < tau."""
    prev_ref = Xte[:, names.index("rr_prev_ref")]
    S, N = yte == "S", yte == "N"
    sweep = []
    for tau in np.round(np.arange(0.40, 1.001, 0.01), 2):
        flag = prev_ref < tau
        tp = int((flag & S).sum())
        r = tp / max(int(S.sum()), 1)
        p = tp / max(int(flag.sum()), 1)
        f1 = 2 * p * r / (p + r) if p + r > 0 else 0.0
        sweep.append({"tau": float(tau), "flagged": int(flag.sum()), "tp": tp,
                      "recall": round(r, 4), "precision": round(p, 4),
                      "f1": round(f1, 4)})
    best = max(sweep, key=lambda d: d["f1"])
    sel = {str(t): next(d for d in sweep if abs(d["tau"] - t) < 1e-9)
           for t in (0.66, 0.70, 0.75, 0.85)}

    def best_of(feat):
        x = Xte[:, names.index(feat)]
        out = None
        for tau in np.round(np.arange(0.50, 1.001, 0.01), 2):
            flag = x < tau
            tp = int((flag & S).sum())
            r, p = tp / S.sum(), tp / max(int(flag.sum()), 1)
            f1 = 2 * p * r / (p + r) if p + r > 0 else 0.0
            if out is None or f1 > out["f1"]:
                out = {"feature": feat, "tau": float(tau), "f1": round(f1, 4),
                       "recall": round(r, 4), "precision": round(p, 4)}
        return out

    return {
        "n_S": int(S.sum()), "n_N": int(N.sum()),
        "median_prev_ref_S": round(float(np.median(prev_ref[S])), 4),
        "median_prev_ref_N": round(float(np.median(prev_ref[N])), 4),
        "frac_below_085_S": round(float((prev_ref[S] < 0.85).mean()), 4),
        "frac_below_085_N": round(float((prev_ref[N] < 0.85).mean()), 4),
        "best": best, "selected": sel,
        "best_local": best_of("rr_prev_local"),
        "sweep": sweep,
    }


def templates(records, split, data_dir):
    """Mean normalised beat per class on DS1 and its deviation from the N template."""
    beats = {c: [] for c in "NSVF"}
    for rec in records:
        if split[rec] != "DS1":
            continue
        x, fs, r_ann, sym, lead = ep.load_record(os.path.join(data_dir, rec))
        xb = ep.bandpass(x, fs)
        segs, valid = ep.segment_beats(xb, r_ann, fs)
        lab = np.array([ep.AAMI_MAP[s] for s in sym])
        for c in "NSVF":
            sel = segs[valid & (lab == c)]
            if sel.size:
                beats[c].append(np.array([ep.normalise_beat(b) for b in sel]))
    tm = {c: np.vstack(v) for c, v in beats.items()}
    mu = {c: tm[c].mean(axis=0) for c in tm}
    sd_n = tm["N"].std(axis=0)
    out = {"n_DS1": {c: int(len(tm[c])) for c in tm}, "vs_N": {}}
    for c in "SFV":
        diff = np.abs(mu[c] - mu["N"])
        out["vs_N"][c] = {
            "max_abs_mean_diff": round(float(diff.max()), 3),
            "mean_sd_N": round(float(sd_n.mean()), 3),
            "mean_sd_class": round(float(tm[c].std(axis=0).mean()), 3),
            "frac_samples_diff_gt_sd_N": round(float((diff > sd_n).mean()), 3),
        }
    return out


def main():
    args = parse_args()
    res = json.load(open(os.path.join(args.results, "ecg_results.json")))
    z = np.load(os.path.join(args.results, "ecg_arrays.npz"), allow_pickle=True)
    names = [str(s) for s in z["feature_names"]]
    Xtr, ytr, Xte, yte = z["Xtr"], z["ytr"], z["Xte"], z["yte"]

    corpus, det = detection_analysis(res["records"], args.data)
    tpl = templates(res["records"], res["split"], args.data)
    corpus["classification_beats"] = int(len(ytr) + len(yte))
    out = {
        "corpus": corpus,
        "detection_errors": det,
        "templates": tpl,
        "feature_importance": importance_analysis(Xtr, ytr, names),
        "rr_rule": rr_baseline(Xte, yte, names),
    }
    with open(os.path.join(args.results, "analysis.json"), "w") as fh:
        json.dump(out, fh, indent=1)
    print("[corpus] beats=%d  Q=%d  invalid=%d  -> classification %d"
          % (corpus["beat_annotations"], corpus["q_beats"],
             corpus["invalid_windows"]["total"], corpus["classification_beats"]))
    print("[rr] best tau=%.2f f1=%.4f recall=%.4f precision=%.4f  (local best f1=%.4f)"
          % (out["rr_rule"]["best"]["tau"], out["rr_rule"]["best"]["f1"],
             out["rr_rule"]["best"]["recall"], out["rr_rule"]["best"]["precision"],
             out["rr_rule"]["best_local"]["f1"]))
    sh = out["feature_importance"]["family_shares"]
    print("[templates] S vs N: max|dmean|=%.3f  frac>SD_N=%.3f"
          % (tpl["vs_N"]["S"]["max_abs_mean_diff"],
             tpl["vs_N"]["S"]["frac_samples_diff_gt_sd_N"]))
    print("[imp] rhythm=%.3f morphology=%.3f wavelet=%.3f pca=%.3f"
          % (sh["rhythm"], sh["morphology"], sh["wavelet"], sh["pca"]))
    print("[done] -> %s" % os.path.join(args.results, "analysis.json"))


if __name__ == "__main__":
    main()
