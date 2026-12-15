"""Collect every number the paper reports into results/key_numbers.json (no hand transcription)."""
from __future__ import annotations

import json
import sys

import numpy as np
import pandas as pd

from common import ROOT, load_config


def r3(x):
    return None if x is None or (isinstance(x, float) and not np.isfinite(x)) else round(float(x), 3)


def main(cfg_path=None):
    cfg = load_config(cfg_path)
    R = ROOT / cfg["paths"]["results"]
    out = {}

    # ---------------- RQ1
    p = R / "ids" / "loao_results.csv"
    if p.exists():
        r = pd.read_csv(p)
        m = r[r.analysis == "main"]
        out["rq1_seeds"] = sorted(m.seed.unique().tolist())
        g = m.groupby(["held_out_family", "model", "regime"])[["recall_fpr1", "recall_fpr5", "auroc"]].agg(["mean", "std"])
        cells = {}
        for (fam, mod, reg), row in g.iterrows():
            cells.setdefault(fam, {}).setdefault(mod, {})[reg] = {
                "recall1": r3(row[("recall_fpr1", "mean")]), "recall1_sd": r3(row[("recall_fpr1", "std")]),
                "recall5": r3(row[("recall_fpr5", "mean")]), "auroc": r3(row[("auroc", "mean")])}
        out["rq1_cells"] = cells
        sup = m[m.model_type == "supervised"]
        nov = m[m.model_type == "novelty"]
        seen_sup = sup[sup.regime == "seen"].recall_fpr1
        uns_sup = sup[sup.regime == "unseen"].groupby(["held_out_family", "model"]).recall_fpr1.mean()
        out["rq1_supervised_seen_recall_min"] = r3(seen_sup.min())
        out["rq1_supervised_seen_recall_mean"] = r3(seen_sup.mean())
        out["rq1_supervised_unseen_mean"] = r3(uns_sup.mean())
        out["rq1_supervised_unseen_min"] = r3(uns_sup.min())
        out["rq1_supervised_unseen_max"] = r3(uns_sup.max())
        out["rq1_supervised_unseen_by_family_mean"] = {k: r3(v) for k, v in uns_sup.groupby(level=0).mean().items()}
        out["rq1_supervised_unseen_by_family_max"] = {k: r3(v) for k, v in uns_sup.groupby(level=0).max().items()}
        out["rq1_supervised_unseen_by_model_mean"] = {k: r3(v) for k, v in uns_sup.groupby(level=1).mean().items()}
        out["rq1_cells_unseen_above_0.9"] = int((uns_sup > 0.9).sum())
        out["rq1_cells_unseen_below_0.1"] = int((uns_sup < 0.1).sum())
        out["rq1_cells_total"] = int(len(uns_sup))
        nu = nov[nov.regime == "unseen"].groupby(["held_out_family", "model"])[["recall_fpr1", "recall_fpr5", "auroc"]].mean()
        out["rq1_novelty_unseen"] = {f"{a}|{b}": {k: r3(v) for k, v in row.items()} for (a, b), row in nu.iterrows()}
        out["rq1_novelty_auroc_mean"] = {k: r3(v) for k, v in nov.groupby("model").auroc.mean().items()}
        hs = r[(r.analysis == "header_sensitivity") & (r.regime == "unseen")]
        if len(hs):
            out["rq1_header"] = {f"{mod}|{h}": r3(v) for (mod, h), v in
                                 hs.groupby(["model", "header_metadata"]).recall_fpr1.mean().items()}
        # web family precision illustration
        w = m[(m.held_out_family == "web") & (m.regime == "unseen")]
        out["rq1_web_precision_fpr1_mean"] = {k: r3(v) for k, v in w.groupby("model").precision_fpr1.mean().items()}
        out["rq1_realized_fpr1_mean"] = r3(m.realized_fpr_fpr1.mean())

    # ---------------- RQ2
    d = R / "baf"
    a = pd.concat([pd.read_csv(f) for f in sorted(d.glob("protocolA_results*.csv"))]) if list(d.glob("protocolA_results*.csv")) else None
    if a is not None:
        out["rq2_seeds"] = sorted(a.seed.unique().tolist())
        g = a.groupby(["test", "model"])[["recall_fpr1", "recall_fpr5", "auroc", "pr_auc"]].agg(["mean", "std"])
        out["rq2_A"] = {f"{t}|{mo}": {f"{c}_{s}": r3(v) for (c, s), v in row.items()} for (t, mo), row in g.iterrows()}
    b = pd.concat([pd.read_csv(f) for f in sorted(d.glob("protocolB_drift_curve*.csv"))]) if list(d.glob("protocolB_drift_curve*.csv")) else None
    if b is not None:
        gb = b.groupby(["data", "model", "month"]).recall_fpr1.mean()
        out["rq2_B"] = {f"{da}|{mo}|{mn}": r3(v) for (da, mo, mn), v in gb.items()}
    mm = pd.concat([pd.read_csv(f) for f in sorted(d.glob("manipulation_results*.csv"))]) if list(d.glob("manipulation_results*.csv")) else None
    if mm is not None:
        gm = mm.groupby(["model", "budget_k"])[["recall_fpr1", "recall_fpr5"]].agg(["mean", "std"])
        out["rq2_manip"] = {f"{mo}|{k}": {f"{c}_{s}": r3(v) for (c, s), v in row.items()} for (mo, k), row in gm.iterrows()}
    if (d / "shortcut_ablation.csv").exists():
        ab = pd.read_csv(d / "shortcut_ablation.csv").groupby(["features", "month"]).recall_fpr1.agg(["mean", "std"])
        out["rq2_shortcut_recall"] = {f"{f}|{mo}": {"mean": r3(row["mean"]), "sd": r3(row["std"])} for (f, mo), row in ab.iterrows()}
        imp = pd.read_csv(d / "shortcut_importance.csv")
        ex = imp[imp.feature.isin(["x1", "x2"])].groupby(["feature", "month"])[["rank", "mean_abs_shap"]].mean()
        out["rq2_shortcut_rank"] = {f"{f}|{mo}": {"rank": r3(row["rank"]), "shap": r3(row["mean_abs_shap"])} for (f, mo), row in ex.iterrows()}
        out["rq2_n_features_variant"] = int(imp.groupby(["seed", "month"]).feature.nunique().max())

    # ---------------- RQ3
    mon = R / "monitoring" / "monitoring_summary.csv"
    if mon.exists():
        s = pd.read_csv(mon)
        ids = s[s.dataset == "ids"]
        out["rq3_ids"] = {row.signal: {"auroc": r3(row.auroc_detect_degraded), "fire_degraded": r3(row.fire_rate_degraded),
                                       "fire_healthy": r3(row.fire_rate_healthy)} for row in ids.itertuples()}
        baf = s[s.dataset.str.startswith("baf")]
        out["rq3_baf"] = {f"{row.dataset}|{row.signal}|{int(row.seed)}": {
            "first_degraded": r3(row.first_degraded_month), "confirmed": r3(row.label_confirmed_month),
            "first_fire": r3(row.first_fire_month), "lead": r3(row.lead_time_months)} for row in baf.itertuples()}
        w = R / "monitoring" / "ids_windows.csv"
        if w.exists():
            iw = pd.read_csv(w)
            out["rq3_ids_windows"] = {"n": int(len(iw)), "n_degraded": int(iw.degraded.sum())}
        bm = R / "monitoring" / "baf_months.csv"
        if bm.exists():
            bmd = pd.read_csv(bm)
            fr = bmd.groupby(["data", "month"])[[c for c in bmd.columns if c.startswith("fire_rate_")] + ["recall_fpr1"]].mean()
            out["rq3_baf_fire_rates"] = {f"{da}|{mo}": {k: r3(v) for k, v in row.items()} for (da, mo), row in fr.iterrows()}
    (R / "key_numbers.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    print(json.dumps(out, indent=1)[:4000])


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else None)
