"""Regenerate every figure of the report from the experiment outputs.

    python src/make_figures.py --data data/mitdb --results results --out figures

Requires results/ecg_results.json and results/ecg_arrays.npz (written by
run_ecg.py).  The script also reloads the MIT-BIH records to draw the raw
detection trace (figure 1) and the class templates (figure 3).
"""
from __future__ import annotations

import argparse
import json
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.ensemble import RandomForestClassifier

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import ecg_pipeline as ep  # noqa: E402

plt.rcParams.update({
    "font.size": 9, "axes.titlesize": 10, "axes.labelsize": 9,
    "xtick.labelsize": 8, "ytick.labelsize": 8, "legend.fontsize": 8,
    "axes.spines.top": False, "axes.spines.right": False,
    "savefig.dpi": 220, "figure.dpi": 110,
})
COL = {"N": "#4C72B0", "S": "#DD8452", "V": "#55A868", "F": "#C44E52"}


def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/mitdb")
    ap.add_argument("--results", default="results")
    ap.add_argument("--out", default="figures")
    return ap.parse_args()


def fig_detection(data, out):
    """Record 100: raw trace, conditioned trace, detected vs annotated peaks."""
    rec = os.path.join(data, "100")
    x, fs, r_ann, sym, lead = ep.load_record(rec)
    xb = ep.bandpass(x, fs)
    det = ep.pan_tompkins(x, fs)

    t0 = int(60 * fs)                     # 60 s start, 10 s window
    t1 = t0 + int(10 * fs)
    t = np.arange(t0, t1) / fs
    ann = r_ann[(r_ann >= t0) & (r_ann < t1)]
    dt = det[(det >= t0) & (det < t1)]

    fig, ax = plt.subplots(2, 1, figsize=(7.0, 3.4), sharex=True,
                           gridspec_kw={"height_ratios": [1, 1.25]})
    ax[0].plot(t, x[t0:t1], lw=0.6, color="#333333")
    ax[0].set_ylabel("raw (mV)")
    ax[0].set_title(f"Record 100, lead {lead}: raw and conditioned signal")
    ax[1].plot(t, xb[t0:t1], lw=0.6, color="#333333", label="band-passed 0.5-40 Hz")
    ax[1].plot(dt / fs, xb[dt], "o", ms=5.0, mfc="none", mec=COL["V"],
               mew=0.9, label="Pan–Tompkins detections")
    ax[1].vlines(ann / fs, ymin=0.55, ymax=0.95, transform=ax[1].get_xaxis_transform(),
                 color="#333333", lw=0.8, ls="--", label="expert annotations")
    ax[1].set_ylabel("conditioned")
    ax[1].set_xlabel("time (s)")
    ax[1].set_ylim(-0.4, 2.15)
    ax[1].legend(loc="upper right", ncol=3, frameon=True, framealpha=0.92,
                 edgecolor="none", handlelength=1.6, columnspacing=1.0)
    for a in ax:
        a.margins(x=0.005)
    fig.tight_layout()
    fig.savefig(os.path.join(out, "fig_detection.png"))
    plt.close(fig)


def fig_class_distribution(res, out):
    counts = res["class_counts"]
    classes = ["N", "S", "V", "F"]
    ds1 = [counts[c]["DS1"] for c in classes]
    ds2 = [counts[c]["DS2"] for c in classes]
    x = np.arange(len(classes))
    w = 0.38
    fig, ax = plt.subplots(figsize=(4.6, 2.9))
    b1 = ax.bar(x - w / 2, ds1, w, label="DS1 (train, 22 patients)", color="#4C72B0")
    b2 = ax.bar(x + w / 2, ds2, w, label="DS2 (test, 21 patients)", color="#DD8452")
    ax.set_yscale("log")
    ax.set_xticks(x, classes)
    ax.set_ylabel("beats (log scale)")
    ax.set_title("AAMI class counts in the two halves")
    for bars in (b1, b2):
        for r in bars:
            ax.annotate(f"{int(r.get_height()):,}", (r.get_x() + r.get_width() / 2, r.get_height()),
                        ha="center", va="bottom", fontsize=6.0,
                        xytext=(0, 1.5), textcoords="offset points")
    ax.legend(frameon=False, loc="upper right")
    ax.set_ylim(1, max(ds1) * 4)
    fig.tight_layout()
    fig.savefig(os.path.join(out, "fig_class_distribution.png"))
    plt.close(fig)


def class_templates(data, res):
    """Mean normalised beat of each class over the training half (DS1)."""
    ds1 = [r for r, s in res["split"].items() if s == "DS1"]
    acc = {c: [] for c in ["N", "S", "V", "F"]}
    for rec in ds1:
        x, fs, r_ann, sym, lead = ep.load_record(os.path.join(data, rec))
        xb = ep.bandpass(x, fs)
        labels = np.array([ep.AAMI_MAP[s] for s in sym])
        segs, valid = ep.segment_beats(xb, r_ann, fs)
        for c in acc:
            m = (labels == c) & valid
            if m.any():
                acc[c].append(np.array([ep.normalise_beat(s) for s in segs[m]]))
    out = {}
    for c, chunks in acc.items():
        if chunks:
            a = np.vstack(chunks)
            out[c] = (a.mean(axis=0), a.std(axis=0), a.shape[0])
    return out


def fig_templates(data, res, out):
    tpl = class_templates(data, res)
    t = (np.arange(ep.WINDOW_N) / ep.WINDOW_N) * (ep.WINDOW_PRE + ep.WINDOW_POST) - ep.WINDOW_PRE
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.7))
    for c in ["N", "S", "V", "F"]:
        if c not in tpl:
            continue
        m, s, n = tpl[c]
        axes[0].plot(t, m, lw=1.2, color=COL[c], label=f"{c} (n={n:,})")
        axes[0].fill_between(t, m - s, m + s, color=COL[c], alpha=0.15, lw=0)
    axes[0].axvline(0, color="k", lw=0.6, ls=":")
    axes[0].set_xlabel("time relative to R peak (s)")
    axes[0].set_ylabel("normalised amplitude")
    axes[0].set_title("Mean beat ± 1 SD per class (DS1)")
    axes[0].legend(frameon=False, loc="upper right")
    axes[0].set_ylim(-1.4, 1.5)

    # RR plane: why S and N overlap
    z = np.load(os.path.join("results", "ecg_arrays.npz"), allow_pickle=True)
    Xte, yte = z["Xte"], z["yte"]
    rng = np.random.default_rng(0)
    for c, mk, al, sz in [("N", "o", 0.10, 4), ("S", "o", 0.80, 9), ("V", "^", 0.45, 9)]:
        m = yte == c
        idx = np.flatnonzero(m)
        if c == "N":
            idx = rng.choice(idx, size=min(len(idx), 2500), replace=False)
        axes[1].scatter(Xte[idx, 5], Xte[idx, 6], s=sz, alpha=al, marker=mk,
                        color=COL[c], label=c, linewidths=0)
    axes[1].set_xlabel(r"$RR_{prev}/RR_{median}$")
    axes[1].set_ylabel(r"$RR_{next}/RR_{median}$")
    axes[1].set_title("Rhythm features on the test half")
    axes[1].set_xlim(0.5, 1.35)
    axes[1].set_ylim(0.5, 1.75)
    axes[1].axhline(1, color="k", lw=0.5, ls=":")
    axes[1].axvline(1, color="k", lw=0.5, ls=":")
    axes[1].legend(frameon=True, framealpha=0.9, edgecolor="none",
                   loc="upper left", markerscale=1.8)
    fig.tight_layout()
    fig.savefig(os.path.join(out, "fig_templates.png"))
    plt.close(fig)


def fig_confusion(res, out, key="rf_none"):
    classes = ["N", "S", "V", "F"]
    cm = np.array(res["classification"][key]["confusion"], dtype=float)
    row = cm.sum(axis=1, keepdims=True)
    cmn = np.divide(cm, row, out=np.zeros_like(cm), where=row > 0)

    fig, ax = plt.subplots(figsize=(4.2, 3.6))
    im = ax.imshow(cmn, cmap="Blues", vmin=0, vmax=1)
    ax.set_xticks(range(4), classes)
    ax.set_yticks(range(4), classes)
    ax.set_xlabel("predicted")
    ax.set_ylabel("true")
    for i in range(4):
        for j in range(4):
            v = cmn[i, j]
            ax.text(j, i, f"{v * 100:.1f}%\n({int(cm[i, j]):,})", ha="center", va="center",
                    fontsize=7, color="white" if v > 0.55 else "black")
    ax.set_title("Random forest, no imbalance handling (DS2)")
    fig.colorbar(im, ax=ax, fraction=0.045, pad=0.03, label="row-normalised")
    fig.tight_layout()
    fig.savefig(os.path.join(out, "fig_confusion.png"))
    plt.close(fig)


def fig_balancing(res, out):
    classes = ["N", "S", "V", "F"]
    strategies = ["none", "weights", "resampling"]
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.8), sharey=True)
    for ax, kind, title in [(axes[0], "svm", "RBF-SVM"), (axes[1], "rf", "Random forest")]:
        x = np.arange(len(strategies))
        w = 0.2
        for k, c in enumerate(classes):
            vals = [res["classification"][f"{kind}_{s}"]["f1"][k] * 100 for s in strategies]
            ax.bar(x + (k - 1.5) * w, vals, w, label=c, color=COL[c])
        ax.set_xticks(x, ["none", "class weights", "resampling"])
        ax.set_title(title)
        ax.set_ylim(0, 105)
    axes[0].set_ylabel("per-class F1 (%)")
    handles, labels = axes[0].get_legend_handles_labels()
    axes[1].legend(handles, labels, frameon=False, ncol=4, loc="lower center",
                   bbox_to_anchor=(0.5, -0.32))
    fig.tight_layout()
    fig.savefig(os.path.join(out, "fig_balancing.png"))
    plt.close(fig)


def fig_importance(out):
    z = np.load(os.path.join("results", "ecg_arrays.npz"), allow_pickle=True)
    names = [str(n) for n in z["feature_names"]]
    rf = RandomForestClassifier(n_estimators=300, min_samples_leaf=2, n_jobs=-1,
                                random_state=0).fit(z["Xtr"], z["ytr"])
    imp = rf.feature_importances_
    order = np.argsort(imp)[::-1][:15][::-1]
    fig, ax = plt.subplots(figsize=(4.8, 3.4))
    ax.barh(range(len(order)), imp[order], color="#4C72B0")
    ax.set_yticks(range(len(order)), [names[i] for i in order], fontsize=7)
    ax.set_xlabel("gini importance")
    ax.set_title("Random forest: 15 most informative features")
    fig.tight_layout()
    fig.savefig(os.path.join(out, "fig_importance.png"))
    plt.close(fig)


def main():
    args = parse_args()
    os.makedirs(args.out, exist_ok=True)
    res = json.load(open(os.path.join(args.results, "ecg_results.json")))
    fig_detection(args.data, args.out)
    fig_class_distribution(res, args.out)
    fig_templates(args.data, res, args.out)
    fig_importance(args.out)
    fig_confusion(res, args.out)
    fig_balancing(res, args.out)
    print("figures written to", args.out)


if __name__ == "__main__":
    main()
