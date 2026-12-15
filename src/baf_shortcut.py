"""RQ2/RQ3 supplement: does the Variant V model lean on the appended bias features (x1, x2)?

Trains LightGBM on Variant V months 0-4 (same protocol as baf_drift.py), then reports the mean |SHAP|
importance ranking on the validation month (5) and on each post-shift month (6, 7), plus recall at
1% FPR with and without x1/x2. Output: results/baf/shortcut_importance.csv, shortcut_ablation.csv and
figures/fig6_baf_shortcut.png."""
from __future__ import annotations

import argparse

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap

from baf_drift import MONTH, TARGET, cat_cols, read_variant
from common import ROOT, load_config, mean_abs_shap, out_dir, set_seed, threshold_at_fpr
from models import encode, fit_score


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config")
    ap.add_argument("--seeds", nargs="*", type=int)
    ap.add_argument("--plot-only", action="store_true", help="re-draw the figure from saved CSVs")
    args = ap.parse_args()
    cfg = load_config(args.config)
    bc = cfg["baf"]
    df = read_variant(ROOT / cfg["paths"]["baf_dir"], bc["drift_variant"])
    extra = [c for c in df.columns if c.startswith("x") and c[1:].isdigit()]
    imp_rows, abl_rows = [], []
    if args.plot_only:
        d0 = out_dir(cfg, "baf")
        imp_rows = pd.read_csv(d0 / "shortcut_importance.csv").to_dict("records")
        abl_rows = pd.read_csv(d0 / "shortcut_ablation.csv").to_dict("records")
    for seed in [] if args.plot_only else (args.seeds if args.seeds is not None else cfg["seeds"]):
        set_seed(seed)
        for variant_name, drop in (("all_features", []), ("without_appended", extra)):
            d = df.drop(columns=drop)
            cats = cat_cols(d.drop(columns=[TARGET]))
            tr = d[d[MONTH].isin(bc["train_months"])]
            va = d[d[MONTH].isin(bc["val_months"])]
            Xtr = encode(tr.drop(columns=[TARGET, MONTH]), cats)
            cols = list(Xtr.columns)
            model, score = fit_score("lightgbm", {"num_leaves": 31}, Xtr.to_numpy(), tr[TARGET].to_numpy(), seed)
            Xv = encode(va.drop(columns=[TARGET, MONTH]), cats, cols)
            yv = va[TARGET].to_numpy()
            tau = threshold_at_fpr(score(Xv.to_numpy())[yv == 0], 0.01)
            expl = shap.TreeExplainer(model) if variant_name == "all_features" else None
            for m in sorted(d[MONTH].unique()):
                if m < min(bc["val_months"]):
                    continue
                md = d[d[MONTH] == m]
                Xm = encode(md.drop(columns=[TARGET, MONTH]), cats, cols)
                ym = md[TARGET].to_numpy()
                s = score(Xm.to_numpy())
                abl_rows.append({"seed": seed, "features": variant_name, "month": int(m),
                                 "recall_fpr1": float(np.mean(s[ym == 1] > tau))})
                if expl is not None:
                    imp = mean_abs_shap(expl, Xm, max_rows=5000, seed=seed)
                    rank = pd.Series(imp, index=cols).rank(ascending=False)
                    for f in cols:
                        imp_rows.append({"seed": seed, "month": int(m), "feature": f,
                                         "mean_abs_shap": float(imp[cols.index(f)]), "rank": int(rank[f])})
        print(f"seed={seed} done", flush=True)
    d = out_dir(cfg, "baf")
    imp, abl = pd.DataFrame(imp_rows), pd.DataFrame(abl_rows)
    imp.to_csv(d / "shortcut_importance.csv", index=False)
    abl.to_csv(d / "shortcut_ablation.csv", index=False)
    # figure: recall by month with / without the appended features
    g = abl.groupby(["features", "month"])["recall_fpr1"].agg(["mean", "std"]).reset_index()
    fig, ax = plt.subplots(figsize=(5.8, 3.4))
    for (name, sub), col, ls in zip(g.groupby("features"), ["#2a6f97", "#e07a5f"], ["-", "--"]):
        ax.errorbar(sub.month, sub["mean"], yerr=sub["std"], marker="o", color=col, ls=ls, capsize=3,
                    label={"all_features": "trained with x1, x2", "without_appended": "trained without x1, x2"}[name])
    ax.axvline(5.5, color="grey", lw=0.8, ls=":")
    ax.text(5.55, ax.get_ylim()[1] * 0.95, "bias removed", fontsize=7.5, color="grey", va="top")
    ax.set_xlabel("Month (Variant V; threshold fixed on month 5)")
    ax.set_xticks(sorted(g.month.unique()))
    ax.set_ylabel("Recall at 1% FPR")
    ax.legend(frameon=False, fontsize=8)
    ax.set_title("Variant V: recall with and without x1, x2", fontsize=10, loc="left")
    fig.tight_layout()
    fig.savefig(out_dir(cfg, "figures") / "fig6_baf_shortcut.png", dpi=200)
    top = imp[imp.feature.isin(extra)].groupby(["feature", "month"])[["rank", "mean_abs_shap"]].mean()
    print(top.round(4))
    print(g.round(3))


if __name__ == "__main__":
    main()
