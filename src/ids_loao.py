"""RQ1: leave-one-attack-family-out (LOAO) generalization on LycoS-Unicas-IDS2018.

For every held-out family F and seed:
  * benign rows are split into train / validation / test (test benign never used for fitting);
  * the other four families form the positive class (y = 1) for supervised models; 80% train,
    20% kept as a *seen-family* test set (in-distribution reference);
  * hyperparameters are chosen by an inner leave-family-out loop over the four training families,
    so tuning never sees F;
  * tau is fixed on validation benign scores at 1% and 5% FPR;
  * test = all flows of F + test benign ("unseen"), and seen-family holdout + test benign ("seen").
Run twice: with and without header metadata (protocol, destination port)."""
from __future__ import annotations

import argparse
import re

import numpy as np
import pandas as pd

from common import (ROOT, bootstrap_ci, load_config, metric_block, out_dir, set_seed,
                    threshold_at_fpr)
from models import GRIDS, NOVELTY, SUPERVISED, fit_score


def split_benign(n, rng, test_frac, val_frac):
    idx = rng.permutation(n)
    n_test, n_val = int(n * test_frac), int(n * val_frac)
    return idx[n_val + n_test:], idx[n_test:n_test + n_val], idx[:n_test]


def tune(name, Xtr, ytr, fam_tr, Xvb, seed, fast, max_rows=150_000):
    """Inner leave-family-out: pick params maximising mean recall@1%FPR on the inner held-out family."""
    grid = GRIDS[name]
    if len(grid) == 1:
        return grid[0]
    rng = np.random.default_rng(seed)
    best, best_score = grid[0], -1
    fams = [f for f in np.unique(fam_tr) if f != "benign"]
    for params in grid:
        scores = []
        for g in fams:
            tr = (fam_tr != g)
            idx = np.where(tr)[0]
            if len(idx) > max_rows:
                idx = rng.choice(idx, max_rows, replace=False)
            _, score = fit_score(name, params, Xtr[idx], ytr[idx], seed, fast)
            tau = threshold_at_fpr(score(Xvb), 0.01)
            scores.append(np.mean(score(Xtr[fam_tr == g]) > tau))
        if np.mean(scores) > best_score:
            best, best_score = params, float(np.mean(scores))
    return best


def run(cfg, with_header: bool, models: list[str], seeds: list[int], fast: bool, do_tune: bool):
    ic = cfg["ids"]
    df = pd.read_parquet(ROOT / cfg["paths"]["processed"] / "ids_sample.parquet")
    feats = [c for c in df.columns if c not in ("attack_class", "family", "y")]
    if not with_header:
        hdr = re.compile("|".join(ic["header_patterns"]))
        feats = [c for c in feats if not hdr.search(c)]
    X_all = df[feats].to_numpy(dtype=np.float32)
    fam = df["family"].to_numpy()
    families = list(ic["families"])
    taus_cfg = cfg["fpr_budgets"]
    rows = []
    ben = np.where(fam == "benign")[0]
    for seed in seeds:
        set_seed(seed)
        rng = np.random.default_rng(seed)
        b_tr, b_val, b_te = split_benign(len(ben), rng, ic["test_benign_frac"], ic["val_benign_frac"])
        b_tr, b_val, b_te = ben[b_tr], ben[b_val], ben[b_te]
        for held in families:
            known = np.where((fam != "benign") & (fam != held))[0]
            known = rng.permutation(known)
            k_tr, k_seen = known[int(0.2 * len(known)):], known[:int(0.2 * len(known))]
            tr = np.concatenate([b_tr, k_tr])
            Xtr, ytr, ftr = X_all[tr], (fam[tr] != "benign").astype(int), fam[tr]
            Xvb = X_all[b_val]
            unseen = np.where(fam == held)[0]
            for name in models:
                params = tune(name, Xtr, ytr, ftr, Xvb, seed, fast) if do_tune else GRIDS[name][0]
                _, score = fit_score(name, params, Xtr, ytr, seed, fast)
                sv = score(Xvb)
                taus = {k: threshold_at_fpr(sv, v) for k, v in taus_cfg.items()}
                s_te_b = score(X_all[b_te])
                for regime, pos in (("unseen", unseen), ("seen", k_seen)):
                    s_pos = score(X_all[pos])
                    y = np.r_[np.zeros(len(b_te)), np.ones(len(pos))]
                    s = np.r_[s_te_b, s_pos]
                    m = metric_block(y, s, taus)
                    lo, hi = bootstrap_ci(y, s, taus["fpr1"], "recall", n_boot=300, seed=seed)
                    rows.append({"seed": seed, "held_out_family": held, "regime": regime, "model": name,
                                 "model_type": "novelty" if name in NOVELTY else "supervised",
                                 "header_metadata": with_header, "params": str(params),
                                 "recall_fpr1_ci_lo": lo, "recall_fpr1_ci_hi": hi, **m})
                print(f"seed={seed} held={held:12s} {name:16s} unseen recall@1%={rows[-2]['recall_fpr1']:.3f} "
                      f"seen={rows[-1]['recall_fpr1']:.3f}", flush=True)
    return rows


def write_outputs(res: pd.DataFrame, d):
    res.to_csv(d / "loao_results.csv", index=False)
    main_res = res[res.analysis == "main"]
    summary = (main_res.groupby(["regime", "held_out_family", "model"])
               [["recall_fpr1", "recall_fpr5", "auroc", "pr_auc", "mcc_fpr1"]].agg(["mean", "std"]))
    summary.to_csv(d / "loao_summary.csv")
    gap = main_res.pivot_table(index=["seed", "held_out_family", "model"], columns="regime",
                               values="recall_fpr1").reset_index()
    gap["generalization_gap"] = gap["seen"] - gap["unseen"]
    gap.to_csv(d / "loao_generalization_gap.csv", index=False)
    print(summary.round(3).to_string())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config")
    ap.add_argument("--models", nargs="*", default=SUPERVISED + NOVELTY)
    ap.add_argument("--no-tune", action="store_true")
    ap.add_argument("--seeds", nargs="*", type=int, help="override config seeds (for running in chunks)")
    ap.add_argument("--part", choices=["all", "main", "header"], default="all")
    ap.add_argument("--tag", help="write rows to results/ids/parts/<tag>.csv instead of final outputs")
    ap.add_argument("--merge", action="store_true", help="combine results/ids/parts/*.csv into final outputs")
    args = ap.parse_args()
    cfg = load_config(args.config)
    d = out_dir(cfg, "ids")
    if args.merge:
        parts = sorted((d / "parts").glob("*.csv"))
        write_outputs(pd.concat([pd.read_csv(p) for p in parts], ignore_index=True), d)
        return
    fast = cfg["models"]["fast"]
    seeds = args.seeds if args.seeds is not None else cfg["seeds"]
    rows = []
    # main analysis: header metadata removed, all seeds;
    # sensitivity: header metadata removed vs kept, first seed, default params (like-for-like)
    if args.part in ("all", "main"):
        rows += [{**r, "analysis": "main"} for r in run(cfg, False, args.models, seeds, fast, not args.no_tune)]
    if args.part in ("all", "header"):
        for with_header in (False, True):
            rows += [{**r, "analysis": "header_sensitivity"}
                     for r in run(cfg, with_header, args.models, seeds[:1], fast, False)]
    res = pd.DataFrame(rows)
    if args.tag:
        (d / "parts").mkdir(exist_ok=True)
        res.to_csv(d / "parts" / f"{args.tag}.csv", index=False)
    else:
        write_outputs(res, d)


if __name__ == "__main__":
    main()
