"""RQ2: concept drift and constrained manipulation on the Bank Account Fraud (BAF) suite.

Protocol A (main): train months 0-4, validate 5 (tau at 1%/5% FPR on legitimate applications),
test 6-7 (Variant V changes its feature distribution after month 5), on Base and on the drift variant (model always trained on the same dataset it is tested on,
plus a cross-check: Base-trained model scored on the variant's month 7).
Protocol B (drift curve): train 0-1, validate 2, then score each month 3..7 with tau frozen.
Constrained manipulation: black-box, query-only search over attacker-mutable features. Replacement
values are drawn from the legitimate training distribution, so every perturbed row stays inside the
observed domain (valid categories, ranges and integer types)."""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from common import (ROOT, bootstrap_ci, load_config, metric_block, out_dir, set_seed,
                    threshold_at_fpr)
from models import GRIDS, SUPERVISED, encode, fit_score

TARGET, MONTH = "fraud_bool", "month"


def read_variant(baf_dir: Path, stem: str) -> pd.DataFrame:
    for ext in ("parquet", "csv"):
        p = baf_dir / f"{stem}.{ext}"
        if p.exists():
            df = pd.read_parquet(p) if ext == "parquet" else pd.read_csv(p)
            return df.drop(columns=[c for c in df.columns if c.startswith("Unnamed")])
    raise FileNotFoundError(f"{stem}.csv/.parquet not found in {baf_dir}")


def cat_cols(df):
    return [c for c in df.columns if df[c].dtype == object or str(df[c].dtype) in ("category", "string", "str")]


def fit_eval(train, val, tests: dict, models, seed, fast, tune=True):
    cats = cat_cols(train.drop(columns=[TARGET]))
    Xtr = encode(train.drop(columns=[TARGET, MONTH]), cats)
    cols = list(Xtr.columns)
    Xv = encode(val.drop(columns=[TARGET, MONTH]), cats, cols)
    ytr, yv = train[TARGET].to_numpy(), val[TARGET].to_numpy()
    out, fitted = [], {}
    for name in models:
        best, best_r = GRIDS[name][0], -1
        for params in (GRIDS[name] if tune else GRIDS[name][:1]):  # tuned on the validation month
            _, score = fit_score(name, params, Xtr.to_numpy(), ytr, seed, fast)
            sv = score(Xv.to_numpy())
            r = np.mean(sv[yv == 1] > threshold_at_fpr(sv[yv == 0], 0.01))
            if r > best_r:
                best, best_r = params, r
        model, score = fit_score(name, best, Xtr.to_numpy(), ytr, seed, fast)
        sv = score(Xv.to_numpy())
        taus = {k: threshold_at_fpr(sv[yv == 0], v) for k, v in CFG["fpr_budgets"].items()}
        fitted[name] = (model, score, taus, cols, cats)
        for tname, tdf in tests.items():
            Xt = encode(tdf.drop(columns=[TARGET, MONTH]), cats, cols).to_numpy()
            y, s = tdf[TARGET].to_numpy(), score(Xt)
            lo, hi = bootstrap_ci(y, s, taus["fpr1"], "recall", 300, seed)
            out.append({"seed": seed, "model": name, "test": tname, "params": str(best),
                        "recall_fpr1_ci_lo": lo, "recall_fpr1_ci_hi": hi, **metric_block(y, s, taus)})
    return out, fitted


def manipulate(fitted, legit_train: pd.DataFrame, fraud_test: pd.DataFrame, mutable, budgets, trials, seed):
    """Greedy random search: for each detected fraud, try `trials` random edits of k mutable features
    (values sampled from legitimate applications) and keep the lowest-scoring variant."""
    model, score, taus, cols, cats = fitted
    rng = np.random.default_rng(seed)
    mutable = [m for m in mutable if m in fraud_test.columns]
    enc = lambda d: encode(d.drop(columns=[TARGET, MONTH]), cats, cols).to_numpy()
    base_s = score(enc(fraud_test))
    rows = [{"budget_k": 0, "recall_fpr1": float(np.mean(base_s > taus["fpr1"])),
             "recall_fpr5": float(np.mean(base_s > taus["fpr5"]))}]
    for k in budgets:
        best = fraud_test.copy()
        best_s = base_s.copy()
        for _ in range(trials):
            cand = fraud_test.copy()
            for i in range(len(cand)):
                feats = rng.choice(mutable, size=min(k, len(mutable)), replace=False)
                for f in feats:
                    cand.iat[i, cand.columns.get_loc(f)] = legit_train[f].iat[rng.integers(len(legit_train))]
            cs = score(enc(cand))
            better = cs < best_s
            best.loc[better] = cand.loc[better]
            best_s = np.where(better, cs, best_s)
        rows.append({"budget_k": k, "recall_fpr1": float(np.mean(best_s > taus["fpr1"])),
                     "recall_fpr5": float(np.mean(best_s > taus["fpr5"]))})
    return rows


def main():
    global CFG
    ap = argparse.ArgumentParser()
    ap.add_argument("--config")
    ap.add_argument("--models", nargs="*", default=SUPERVISED + ["isolation_forest"])
    ap.add_argument("--attack-models", nargs="*", default=["logreg", "lightgbm"])
    ap.add_argument("--attack-sample", type=int, default=1000)
    ap.add_argument("--seeds", nargs="*", type=int, help="override config seeds")
    ap.add_argument("--tag", help="suffix for output files (for running seeds in chunks)")
    args = ap.parse_args()
    CFG = cfg = load_config(args.config)
    if args.seeds is not None:
        cfg["seeds"] = args.seeds
    sfx = f"_{args.tag}" if args.tag else ""
    bc, fast = cfg["baf"], cfg["models"]["fast"]
    bdir = ROOT / cfg["paths"]["baf_dir"]
    data = {"base": read_variant(bdir, bc["base_file"]), "drift_variant": read_variant(bdir, bc["drift_variant"])}
    d = out_dir(cfg, "baf")
    resA, resB, resM = [], [], []
    for seed in cfg["seeds"]:
        set_seed(seed)
        for dname, df in data.items():
            tr = df[df[MONTH].isin(bc["train_months"])]
            va = df[df[MONTH].isin(bc["val_months"])]
            tests = {f"{dname}_test": df[df[MONTH].isin(bc["test_months"])]}
            if dname == "base":
                v = data["drift_variant"]
                tests["variant_test_scored_by_base_model"] = v[v[MONTH].isin(bc["test_months"])]
            out, fitted = fit_eval(tr, va, tests, args.models, seed, fast)
            resA += [{**r, "train_data": dname} for r in out]
            # protocol B: drift curve with tau frozen at month 2
            trB, vaB = df[df[MONTH].isin([0, 1])], df[df[MONTH] == 2]
            testsB = {f"m{m}": df[df[MONTH] == m] for m in range(3, 8)}
            outB, _ = fit_eval(trB, vaB, testsB, ["logreg", "lightgbm", "isolation_forest"], seed, fast, tune=False)
            resB += [{**r, "data": dname, "month": int(r["test"][1:])} for r in outB]
            # constrained manipulation (Base only, main protocol)
            if dname == "base":
                te = tests["base_test"]
                legit = tr[tr[TARGET] == 0]
                for name in args.attack_models:
                    fr = te[te[TARGET] == 1]
                    fr = fr.sample(min(args.attack_sample, len(fr)), random_state=seed)
                    for r in manipulate(fitted[name], legit, fr, bc["mutable_features"],
                                        bc["perturbation_budgets"], bc["perturbation_trials"], seed):
                        resM.append({"seed": seed, "model": name, **r})
            print(f"seed={seed} {dname} done", flush=True)
    pd.DataFrame(resA).to_csv(d / f"protocolA_results{sfx}.csv", index=False)
    pd.DataFrame(resB).to_csv(d / f"protocolB_drift_curve{sfx}.csv", index=False)
    pd.DataFrame(resM).to_csv(d / f"manipulation_results{sfx}.csv", index=False)
    print(pd.DataFrame(resA).groupby(["train_data", "test", "model"])[["recall_fpr1", "auroc", "pr_auc"]].mean().round(3))


if __name__ == "__main__":
    main()
