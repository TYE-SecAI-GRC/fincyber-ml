"""Exploratory figures for Section 3.3 (results/figures/fig_eda_*.png, results/tables/eda_*.csv)."""
from __future__ import annotations

import json
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from baf_drift import MONTH, TARGET, read_variant
from common import ROOT, load_config, out_dir


def main(cfg_path=None):
    cfg = load_config(cfg_path)
    figs, tabs = out_dir(cfg, "figures"), out_dir(cfg, "tables")
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.4))

    # (a) IDS: rows per class in the source vs distinct rows kept in the working sample
    log = json.loads((ROOT / cfg["paths"]["results"] / "ids" / "data_cleaning_log.json").read_text(encoding="utf-8"))
    src = pd.Series(log["source_rows_per_class"])
    fin = pd.Series(log["final_rows_per_class"]).reindex(src.index).fillna(0)
    t = pd.DataFrame({"source_rows": src, "kept_distinct_rows": fin}).sort_values("source_rows")
    t.to_csv(tabs / "eda_ids_class_counts.csv")
    y = np.arange(len(t))
    axes[0].barh(y - 0.2, t.source_rows, 0.4, color="#9bb7d4", label="rows in LycoS18")
    axes[0].barh(y + 0.2, t.kept_distinct_rows, 0.4, color="#2a6f97", label="distinct rows kept")
    axes[0].set_yticks(y, t.index, fontsize=7)
    axes[0].set_xscale("log")
    axes[0].legend(fontsize=7, frameon=False, loc="lower right")
    axes[0].set_title("(a) IDS classes: source vs. kept", fontsize=9, loc="left")

    # (b) IDS: distinct destination ports per family
    df = pd.read_parquet(ROOT / cfg["paths"]["processed"] / "ids_sample.parquet")
    port = [c for c in df.columns if "port" in c]
    if port:
        u = df.groupby("family")[port[0]].nunique().sort_values()
        u.to_csv(tabs / "eda_ids_distinct_ports.csv")
        axes[1].bar(u.index, u.values, color="#e07a5f")
        axes[1].set_yscale("log")
        axes[1].set_ylabel("distinct destination ports")
        axes[1].tick_params(axis="x", labelsize=7, rotation=30)
        axes[1].set_title("(b) Destination ports per family", fontsize=9, loc="left")

    # (c) BAF: monthly fraud prevalence, Base vs drift variant
    bc = cfg["baf"]
    bdir = ROOT / cfg["paths"]["baf_dir"]
    prev = {}
    for name, stem in (("Base", bc["base_file"]), (bc["drift_variant"], bc["drift_variant"])):
        try:
            d = read_variant(bdir, stem)
        except FileNotFoundError:
            continue
        prev[name] = d.groupby(MONTH)[TARGET].mean() * 100
    if prev:
        p = pd.DataFrame(prev)
        p.to_csv(tabs / "eda_baf_monthly_prevalence.csv")
        for (name, s), col in zip(p.items(), ["#2a6f97", "#e07a5f"]):
            axes[2].plot(s.index, s.values, marker="o", color=col, label=name)
        axes[2].axvline(5.5, color="grey", lw=0.8, ls=":")
        axes[2].set_xlabel("month")
        axes[2].set_ylabel("fraud rate (%)")
        axes[2].legend(fontsize=7, frameon=False)
        axes[2].set_title("(c) BAF monthly fraud prevalence", fontsize=9, loc="left")
    fig.tight_layout()
    fig.savefig(figs / "fig_eda.png", dpi=200)
    print(t.to_string())


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else None)
