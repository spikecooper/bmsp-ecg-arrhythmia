"""Experiment driver: MIT-BIH QRS detection + AAMI beat classification.

Usage
-----
    python src/run_ecg.py --data data/mitdb --out results

The script performs, in order:
  1. download-independent loading of the 43 usable MIT-BIH records (48 minus the
     four paced records 102/104/107/217 and the fusion-heavy record 213);
  2. QRS detection with Pan-Tompkins on the raw lead (the detector filters 5-15 Hz
     internally) and evaluation against the expert annotations (Se, PPV, FP, FN,
     per record and pooled); the 0.5-40 Hz band-passed lead is used for segmentation;
  3. beat segmentation, PCA fitting on the training half only, and extraction of
     the 35 features of every beat;
  4. six classification settings (2 classifiers x 3 imbalance strategies) fitted
     on DS1 (22 patients) and evaluated on DS2 (21 unseen patients);
  5. results written to results/ecg_results.json and results/ecg_arrays.npz.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

import numpy as np
from sklearn.decomposition import PCA
from sklearn.metrics import (accuracy_score, cohen_kappa_score,
                             confusion_matrix, precision_recall_fscore_support)
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import ecg_pipeline as ep  # noqa: E402

# Canonical inter-patient split of de Chazal et al. (2004)
DS1 = ["101", "106", "108", "109", "112", "114", "115", "116", "118", "119",
       "122", "124", "201", "203", "205", "207", "208", "209", "215", "220",
       "223", "230"]
DS2 = ["100", "103", "105", "111", "113", "117", "121", "123", "200", "202",
       "210", "212", "213", "214", "219", "221", "222", "228", "231", "232",
       "233", "234"]
PACED = {"102", "104", "107", "217"}
FUSION_HEAVY = {"213"}

CONFIGS = [
    ("svm", "none"), ("svm", "weights"), ("svm", "resampling"),
    ("rf", "none"), ("rf", "weights"), ("rf", "resampling"),
]


def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/mitdb")
    ap.add_argument("--out", default="results")
    ap.add_argument("--skip-svm", action="store_true")
    return ap.parse_args()


def evaluate(model, X, y, classes):
    pred = model.predict(X)
    acc = float(accuracy_score(y, pred))
    kappa = float(cohen_kappa_score(y, pred, labels=classes))
    p, r, f1, sup = precision_recall_fscore_support(
        y, pred, labels=classes, average=None, zero_division=0)
    present = [i for i, c in enumerate(classes) if sup[i] > 0]
    macro = float(np.mean(f1[present])) if present else 0.0
    nsv = [i for i, c in enumerate(classes) if c in ("N", "S", "V")]
    macro_nsv = float(np.mean(f1[nsv]))
    cm = confusion_matrix(y, pred, labels=classes)
    return {
        "accuracy": acc, "kappa": kappa, "macro_f1": macro,
        "macro_f1_nsv": macro_nsv,
        "precision": p.tolist(), "recall": r.tolist(), "f1": f1.tolist(),
        "support": sup.tolist(), "confusion": cm.tolist(),
        "pred": pred,
    }


def main():
    args = parse_args()
    os.makedirs(args.out, exist_ok=True)
    t_start = time.time()

    records = [r for r in sorted(set(DS1) | set(DS2))
               if r not in PACED and r not in FUSION_HEAVY]
    split = {r: ("DS1" if r in DS1 else "DS2") for r in records}
    print(f"[load] {len(records)} records (DS1={sum(s == 'DS1' for s in split.values())}, "
          f"DS2={sum(s == 'DS2' for s in split.values())})")

    # ------------------------------------------------------------------ #
    # 1. per-record loading, detection, features (collect raw segments)
    # ------------------------------------------------------------------ #
    rec_data = {}
    det_rows = {}
    for rec in records:
        path = os.path.join(args.data, rec)
        x, fs, r_ann, sym, lead = ep.load_record(path)
        xb = ep.bandpass(x, fs)          # conditioned lead, used for the beat windows
        det = ep.pan_tompkins(x, fs)     # detector filters the raw lead itself (5-15 Hz)
        tp, fp, fn = ep.match_peaks(det, r_ann, fs)
        det_rows[rec] = {
            "lead": lead, "n_beats": int(r_ann.size), "tp": int(tp),
            "fp": int(fp), "fn": int(fn),
            "se": float(tp / max(tp + fn, 1)), "ppv": float(tp / max(tp + fp, 1)),
        }

        labels = np.array([ep.AAMI_MAP[s] for s in sym])
        rhs_all = ep.rr_features(r_ann, fs)
        segs_all, valid_all = ep.segment_beats(xb, r_ann, fs)
        # a beat is used for classification when it has a learnable label and a
        # complete segmentation window (not too close to either end of the record)
        keep = np.isin(labels, ep.MODEL_CLASSES) & valid_all
        rec_data[rec] = {
            "beats": segs_all[keep], "rhs": rhs_all[keep],
            "valid": valid_all[keep], "y": labels[keep], "fs": fs,
        }
        print(f"  {rec} [{split[rec]}] lead={lead:<4s} beats={r_ann.size:4d} "
              f"Se={tp / max(tp + fn, 1):.4f} PPV={tp / max(tp + fp, 1):.4f} "
              f"FPs={fp}")

    # ------------------------------------------------------------------ #
    # 2. detection summary
    # ------------------------------------------------------------------ #
    tot = {k: int(sum(r[k] for r in det_rows.values()))
           for k in ("n_beats", "tp", "fp", "fn")}
    det_json = {
        "n_records": len(records), "pooled": tot,
        "se": tot["tp"] / (tot["tp"] + tot["fn"]),
        "ppv": tot["tp"] / (tot["tp"] + tot["fp"]),
        "mean_se": float(np.mean([r["se"] for r in det_rows.values()])),
        "mean_ppv": float(np.mean([r["ppv"] for r in det_rows.values()])),
        "per_record": det_rows,
    }
    print(f"[detection] pooled Se={det_json['se']:.4f} PPV={det_json['ppv']:.4f} "
          f"TP={tot['tp']} FP={tot['fp']} FN={tot['fn']}")

    # ------------------------------------------------------------------ #
    # 3. PCA on training beats, features for every beat
    # ------------------------------------------------------------------ #
    tr_recs = [r for r in records if split[r] == "DS1"]
    te_recs = [r for r in records if split[r] == "DS2"]

    def stack(recs):
        return (np.vstack([rec_data[r]["beats"] for r in recs]),
                np.vstack([rec_data[r]["rhs"] for r in recs]),
                np.concatenate([rec_data[r]["valid"] for r in recs]),
                np.concatenate([rec_data[r]["y"] for r in recs]))

    btr, rtr, vtr, ytr = stack(tr_recs)
    bte, rte, vte, yte = stack(te_recs)

    norm_tr = np.array([ep.normalise_beat(btr[i]) if vtr[i] else np.zeros(ep.WINDOW_N)
                        for i in range(len(btr))])
    pca = PCA(n_components=ep.PCA_COMPONENTS, random_state=0).fit(norm_tr[vtr])
    print(f"[pca] explained variance of {ep.PCA_COMPONENTS} components: "
          f"{pca.explained_variance_ratio_.sum():.3f}")

    Xtr = ep.extract_features(btr, rtr, vtr, pca)
    Xte = ep.extract_features(bte, rte, vte, pca)

    scaler = StandardScaler().fit(Xtr)
    Xtr_s = scaler.transform(Xtr)
    Xte_s = scaler.transform(Xte)

    counts = {c: {"DS1": int((ytr == c).sum()), "DS2": int((yte == c).sum()),
                  "total": int((ytr == c).sum() + (yte == c).sum())}
              for c in ep.MODEL_CLASSES}
    print("[counts]", counts)

    # ------------------------------------------------------------------ #
    # 4. six configurations
    # ------------------------------------------------------------------ #
    results, predictions = {}, {}
    for kind, strategy in CONFIGS:
        if args.skip_svm and kind == "svm":
            continue
        key = f"{kind}_{strategy}"
        t0 = time.time()
        if strategy == "resampling":
            Xf, yf = ep.resample_balanced(Xtr_s, ytr)
            balanced = False
        else:
            Xf, yf = Xtr_s, ytr
            balanced = strategy == "weights"
        model = ep.make_model(kind, balanced)
        model.fit(Xf, yf)
        ev = evaluate(model, Xte_s, yte, ep.MODEL_CLASSES)
        predictions[key] = ev.pop("pred")
        ev["train_seconds"] = round(time.time() - t0, 1)
        ev["n_train"] = int(len(yf))
        results[key] = ev
        print(f"[{key:16s}] acc={ev['accuracy']:.4f} kappa={ev['kappa']:.4f} "
              f"macroF1={ev['macro_f1']:.4f} macroNSV={ev['macro_f1_nsv']:.4f} "
              f"f1/class={['%.3f' % v for v in ev['f1']]} "
              f"({ev['train_seconds']} s)")

    # ------------------------------------------------------------------ #
    # 5. persist
    # ------------------------------------------------------------------ #
    out_json = {
        "records": records, "split": split,
        "detection": det_json, "class_counts": counts,
        "classification": results,
        "total_seconds": round(time.time() - t_start, 1),
    }
    with open(os.path.join(args.out, "ecg_results.json"), "w") as fh:
        json.dump(out_json, fh, indent=1)

    np.savez_compressed(
        os.path.join(args.out, "ecg_arrays.npz"),
        Xtr=Xtr, ytr=ytr, Xte=Xte, yte=yte,
        feature_names=np.array(ep.feature_names()),
        pca_variance=pca.explained_variance_ratio_,
        record_test=np.concatenate([[r] * len(rec_data[r]["y"]) for r in te_recs]),
        **{f"pred_{k}": v for k, v in predictions.items()},
    )
    print(f"[done] total {time.time() - t_start:.1f} s -> {args.out}")


if __name__ == "__main__":
    main()
