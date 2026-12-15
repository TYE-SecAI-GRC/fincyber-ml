"""Turn results/*.csv into the paper's figures (results/figures/*.png) and summary tables."""
from __future__ import annotations

import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from common import ROOT, load_config, out_dir

NICE = {"logreg": "Logistic regression", "random_forest": "Random forest", "xgboost": "XGBoost", "lightgbm": "LightGBM",
        "isolation_forest": "Isolation Forest", "autoencoder": "Autoencoder", "base": "Base", "drift_variant": "Variant V"}
PALETTE = ["#2a6f97", "#e07a5f", "#3d9970", "#8e6c8a", "#c9a227", "#5c677d"]


def fig_loao(cfg, figs, tabs):
    p = ROOT / cfg["paths"]["results"] / "ids" / "loao_results.csv"
    if not p.exists():
        return
    r = pd.read_csv(p)
    r = r[r.analysis == "main"]  # main analysis: header metadata removed
    order_m = ["logreg", "random_forest", "xgboost", "lightgbm", "isolation_forest", "autoencoder"]
    labels_m = ["LR", "RF", "XGBoost", "LightGBM", "Isol. Forest", "Autoencoder"]
    order_f = ["brute_force", "web", "dos", "ddos", "botnet"]
    labels_f = ["Brute force", "Web", "DoS", "DDoS", "Botnet"]
    g = r.groupby(["held_out_family", "regime", "model"])["recall_fpr1"].agg(["mean", "std"]).reset_index()
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.6), gridspec_kw={"width_ratios": [1, 1]})
    for ax, metric, title in ((axes[0], "recall_fpr1", "Unseen family: recall at 1% FPR"),
                              (axes[1], "recall_fpr5", "Unseen family: recall at 5% FPR")):
        mat = (r[r.regime == "unseen"].groupby(["held_out_family", "model"])[metric].mean()
               .unstack().reindex(index=order_f, columns=order_m))
        im = ax.imshow(mat.values, cmap="Blues", vmin=0, vmax=1, aspect="auto")
        ax.set_xticks(range(len(order_m)), labels_m, rotation=35, ha="right", fontsize=8)
        ax.set_yticks(range(len(order_f)), labels_f if ax is axes[0] else [], fontsize=8)
        for i in range(mat.shape[0]):
            for j in range(mat.shape[1]):
                v = mat.values[i, j]
                ax.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=7.5,
                        color="white" if v > 0.6 else "black")
        ax.axvline(3.5, color="white", lw=3)
        ax.set_title(title, fontsize=9, loc="left")
    fig.colorbar(im, ax=axes, fraction=0.025, pad=0.02)
    fig.savefig(figs / "fig_loao_heatmap.png", dpi=200, bbox_inches="tight")
    plt.close(fig)
    piv = g.pivot_table(index=["held_out_family", "model"], columns="regime", values="mean")
    piv["gap_seen_minus_unseen"] = piv["seen"] - piv["unseen"]
    piv.round(3).to_csv(tabs / "table4_loao_seen_vs_unseen.csv")
    hs = pd.read_csv(p)
    hs = hs[(hs.analysis == "header_sensitivity") & (hs.regime == "unseen")]
    hm = hs.groupby(["header_metadata", "model"])["recall_fpr1"].mean().unstack(0)
    hm.round(3).to_csv(tabs / "table4b_header_metadata_sensitivity.csv")


def _cat(base, stem):
    files = sorted(base.glob(f"{stem}*.csv"))
    return pd.concat([pd.read_csv(f) for f in files], ignore_index=True) if files else None


def fig_baf(cfg, figs, tabs):
    base = ROOT / cfg["paths"]["results"] / "baf"
    b = _cat(base, "protocolB_drift_curve")
    if b is not None:
        g = b.groupby(["data", "model", "month"])["recall_fpr1"].mean().reset_index()
        fig, ax = plt.subplots(figsize=(7, 3.6))
        for i, ((d, m), s) in enumerate(g.groupby(["data", "model"])):
            ax.plot(s.month, s.recall_fpr1, marker="o", color=PALETTE[i % 6],
                    ls="-" if d == "base" else "--", label=f"{NICE.get(m, m)} ({NICE.get(d, d)})")
        ax.set_xlabel("Test month (threshold frozen at month 2)")
        ax.set_xticks(sorted(g.month.unique()))
        ax.set_ylabel("Recall at 1% FPR")
        ax.legend(fontsize=7, ncol=2, frameon=False)
        ax.set_title("Fraud recall under month-over-month drift", fontsize=10, loc="left")
        fig.tight_layout()
        fig.savefig(figs / "fig3_baf_drift_curve.png", dpi=200)
        plt.close(fig)
    a = _cat(base, "protocolA_results")
    if a is not None:
        a.groupby(["train_data", "test", "model"])[["recall_fpr1", "recall_fpr5", "auroc", "pr_auc"]] \
            .mean().round(3).to_csv(tabs / "table5_baf_protocolA.csv")
    mres = _cat(base, "manipulation_results")
    if mres is not None:
        g = mres.groupby(["model", "budget_k"])["recall_fpr1"].agg(["mean", "std"]).reset_index()
        fig, ax = plt.subplots(figsize=(5.5, 3.4))
        for i, (m, s) in enumerate(g.groupby("model")):
            ax.errorbar(s.budget_k, s["mean"], yerr=s["std"], marker="o", color=PALETTE[i], label=NICE.get(m, m), capsize=3)
        ax.set_xlabel("Number of mutable features changed (k)")
        ax.set_ylabel("Recall at 1% FPR")
        ax.set_xticks(sorted(g.budget_k.unique()))
        ax.legend(frameon=False, fontsize=8)
        ax.set_title("Recall under constrained manipulation", fontsize=10, loc="left")
        fig.tight_layout()
        fig.savefig(figs / "fig4_baf_manipulation.png", dpi=200)
        plt.close(fig)


def fig_monitoring(cfg, figs, tabs):
    base = ROOT / cfg["paths"]["results"] / "monitoring"
    if (base / "monitoring_summary.csv").exists():
        pd.read_csv(base / "monitoring_summary.csv").to_csv(tabs / "table6_monitoring_summary.csv", index=False)
    w = base / "ids_windows.csv"
    if not w.exists():
        return
    iw = pd.read_csv(w)
    iw["category"] = "Known attacks\n(healthy)"
    iw.loc[(iw.window_kind == "unseen") & (iw.degraded == 0), "category"] = "New family,\nstill detected"
    iw.loc[(iw.window_kind == "unseen") & (iw.degraded == 1), "category"] = "New family,\nrecall dropped"
    cats = ["Known attacks\n(healthy)", "New family,\nstill detected", "New family,\nrecall dropped"]
    sigs = [("psi", "Input PSI"), ("d_pop", "SHAP rank shift (population)"), ("d_alert", "SHAP rank shift (alerts)")]
    rates = iw.groupby("category")[[f"fires_{k}" for k, _ in sigs]].mean().reindex(cats)
    rates.round(3).to_csv(tabs / "table6b_monitoring_fire_rates.csv")
    fig, ax = plt.subplots(figsize=(7, 3.4))
    width = 0.26
    for i, (k, lab) in enumerate(sigs):
        ax.bar([x + (i - 1) * width for x in range(len(cats))], rates[f"fires_{k}"], width, label=lab, color=PALETTE[i])
    ax.axhline(0.05, color="grey", lw=0.8, ls=":")
    ax.text(-0.45, 0.065, "design rate 5%", fontsize=7, color="grey", ha="left")
    ax.set_xticks(range(len(cats)), cats, fontsize=8)
    ax.set_ylabel("Share of windows that fire")
    ax.set_ylim(0, 1.05)
    ax.legend(fontsize=7.5, frameon=False, loc="upper left")
    fig.tight_layout()
    fig.savefig(figs / "fig_monitoring_fire_rates.png", dpi=200)
    plt.close(fig)


def main(cfg_path=None):
    cfg = load_config(cfg_path)
    figs, tabs = out_dir(cfg, "figures"), out_dir(cfg, "tables")
    fig_loao(cfg, figs, tabs)
    fig_baf(cfg, figs, tabs)
    fig_monitoring(cfg, figs, tabs)
    print("figures ->", figs, "\ntables ->", tabs)


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else None)
