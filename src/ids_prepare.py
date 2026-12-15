"""Build the leakage-controlled working sample of LycoS-Unicas-IDS2018.

Pass 1 counts classes; pass 2 draws a seeded, per-class sample (benign stratified across the file,
attacks capped per class, small classes kept whole). Then: normalise column names, drop
capture-environment identifiers, replace +/-inf, remove exact duplicates, attach family labels,
and write data/processed/ids_sample.parquet plus a data-cleaning log."""
from __future__ import annotations

import re
import sys

import numpy as np
import pandas as pd

from common import ROOT, load_config, out_dir, save_json


def norm(c: str) -> str:
    return re.sub(r"[^0-9a-z]+", "_", c.strip().lower()).strip("_")


def find_label(cols):
    for c in cols:
        if norm(c) in ("label", "class", "attack_label", "labels"):
            return c
    raise KeyError(f"No label column found in {list(cols)[:10]}...")


def main(cfg_path=None):
    cfg = load_config(cfg_path)
    ic = cfg["ids"]
    src = ROOT / cfg["paths"]["lycos18_csv"]
    fam_of = {cls: fam for fam, classes in ic["families"].items() for cls in classes}

    # ---- pass 1: class counts
    counts = {}
    label_col = None
    for ch in pd.read_csv(src, chunksize=ic["chunksize"], low_memory=False):
        label_col = label_col or find_label(ch.columns)
        for k, v in ch[label_col].astype(str).str.strip().value_counts().items():
            counts[k] = counts.get(k, 0) + int(v)
    benign_name = next(k for k in counts if k.lower() == "benign")
    rates = {}
    for k, n in counts.items():
        target = ic["benign_rows"] if k == benign_name else ic["attack_cap_per_class"]
        rates[k] = min(1.0, target / n)
    unknown = [k for k in counts if k != benign_name and k not in fam_of]

    # ---- pass 2: sample
    rng = np.random.default_rng(0)
    parts = []
    for ch in pd.read_csv(src, chunksize=ic["chunksize"], low_memory=False):
        lab = ch[label_col].astype(str).str.strip()
        keep = rng.random(len(ch)) < lab.map(rates).fillna(0).values
        parts.append(ch.loc[keep].assign(**{label_col: lab[keep]}))
    df = pd.concat(parts, ignore_index=True)
    df.columns = [norm(c) for c in df.columns]
    label = norm(label_col)

    log = {"source_rows_per_class": counts, "sampling_rates": rates, "unmapped_classes_dropped": unknown}
    # ---- drop identifiers / capture artifacts
    id_pat = re.compile("|".join(ic["identifier_patterns"]))
    dropped = [c for c in df.columns if c != label and id_pat.search(c)]
    df = df.drop(columns=dropped)
    log["identifier_columns_dropped"] = dropped
    hdr_pat = re.compile("|".join(ic["header_patterns"]))
    log["header_metadata_columns"] = [c for c in df.columns if c != label and hdr_pat.search(c)]

    # ---- types, infinities, duplicates
    feats = [c for c in df.columns if c != label]
    non_num = [c for c in feats if not pd.api.types.is_numeric_dtype(df[c])]
    for c in non_num:
        df[c] = pd.to_numeric(df[c], errors="coerce")
    df[feats] = df[feats].replace([np.inf, -np.inf], np.nan)
    log["rows_with_nan_or_inf"] = int(df[feats].isna().any(axis=1).sum())
    df[feats] = df[feats].fillna(-1)
    const = [c for c in feats if df[c].nunique() <= 1]
    df = df.drop(columns=const)
    log["constant_columns_dropped"] = const
    before = len(df)
    df = df.drop_duplicates()
    log["exact_duplicates_removed"] = before - len(df)

    df = df[df[label].isin([benign_name] + list(fam_of))].copy()
    df["family"] = df[label].map(fam_of).fillna("benign")
    df["y"] = (df["family"] != "benign").astype(int)
    df = df.rename(columns={label: "attack_class"})
    log["final_rows_per_class"] = df["attack_class"].value_counts().to_dict()
    log["final_rows_per_family"] = df["family"].value_counts().to_dict()
    log["n_features"] = len([c for c in df.columns if c not in ("attack_class", "family", "y")])

    p = ROOT / cfg["paths"]["processed"]
    p.mkdir(parents=True, exist_ok=True)
    df.reset_index(drop=True).to_parquet(p / "ids_sample.parquet")
    save_json(log, out_dir(cfg, "ids") / "data_cleaning_log.json")
    print(pd.Series(log["final_rows_per_family"]))


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else None)
