"""RQ3: can attribution shift warn of degradation without labels, and better than input PSI?

Signals per window (all label-free):
  psi       mean population stability index of the inputs vs. the validation reference
  d_pop     1 - Spearman rho between mean|SHAP| ranking of a random window sample and the
            validation-sample ranking (rho_pop)
  d_alert   1 - rho between the ranking over the window's *alerts* (score > tau) and the ranking
            over *validation alerts* (rho_alert). Matching alerts with alerts avoids the selection
            bias of comparing an outcome-conditioned subset with the whole population.
Each signal "fires" when it exceeds the 95th percentile of the same signal over calibration windows
built from pre-deployment data with the same composition as monitored windows.

IDS: windows mix test benign with either seen-family attacks (no degradation expected) or one
     unseen family (degradation if recall@1%FPR drops >= delta). Report AUROC of each signal for
     separating degraded from healthy windows, plus firing rates.
BAF: model trained on months 0-1, validated on month 2; calibration windows from burn-in months
     (default 2-3); signals per later month (Base and drift variant). Lead time = (first degraded month + label delay) - first month the signal fires."""
from __future__ import annotations

import argparse
import re

import numpy as np
import pandas as pd
import shap
from sklearn.metrics import roc_auc_score

from common import (ROOT, load_config, mean_abs_shap, out_dir, psi_frame, rank_rho, set_seed,
                    threshold_at_fpr)
from models import encode, fit_score


def window_signals(expl, score, tau, Xw: pd.DataFrame, ref_pop, ref_alert, X_ref, seed):
    s = score(Xw.to_numpy())
    alerts = Xw[s > tau]
    imp_pop = mean_abs_shap(expl, Xw, max_rows=500, seed=seed)
    d_alert = np.nan
    if len(alerts) >= 10:
        d_alert = 1 - rank_rho(ref_alert, mean_abs_shap(expl, alerts, max_rows=500, seed=seed))
    return {"psi": psi_frame(X_ref, Xw), "d_pop": 1 - rank_rho(ref_pop, imp_pop), "d_alert": d_alert}


def calibrate(expl, score, tau, X_ref: pd.DataFrame, make_window, n_boot, seed):
    """Reference rankings come from X_ref (same composition as monitored windows). Each signal's
    firing threshold is the 95th percentile of that signal over `n_boot` calibration windows built by
    `make_window` from pre-deployment data, using exactly the same computation as at test time, so
    healthy windows fire at about 5% by construction."""
    s = score(X_ref.to_numpy())
    ref_pop = mean_abs_shap(expl, X_ref, max_rows=5000, seed=seed)
    ref_alert = mean_abs_shap(expl, X_ref[s > tau], max_rows=5000, seed=seed)
    cal = pd.DataFrame([window_signals(expl, score, tau, make_window(b), ref_pop, ref_alert, X_ref, seed + b)
                        for b in range(n_boot)])
    thr = {k: float(np.nanquantile(cal[k], 0.95)) if cal[k].notna().any() else np.inf for k in cal}
    return ref_pop, ref_alert, thr


def ids_monitoring(cfg, seed, n_windows=20):
    from ids_loao import split_benign
    ic, mc = cfg["ids"], cfg["monitoring"]
    df = pd.read_parquet(ROOT / cfg["paths"]["processed"] / "ids_sample.parquet")
    hdr = re.compile("|".join(ic["header_patterns"]))
    feats = [c for c in df.columns if c not in ("attack_class", "family", "y") and not hdr.search(c)]
    fam = df["family"].to_numpy()
    rng = np.random.default_rng(seed)
    ben = np.where(fam == "benign")[0]
    b_tr, b_val, b_te = [ben[i] for i in split_benign(len(ben), rng, ic["test_benign_frac"], ic["val_benign_frac"])]
    rows = []
    for held in ic["families"]:
        known = rng.permutation(np.where((fam != "benign") & (fam != held))[0])
        k_tr, k_seen = known[int(0.2 * len(known)):], known[:int(0.2 * len(known))]
        k_val, k_seen = k_seen[: len(k_seen) // 2], k_seen[len(k_seen) // 2:]
        tr = np.concatenate([b_tr, k_tr])
        X = df[feats]
        model, score = fit_score("lightgbm", {"num_leaves": 31}, X.iloc[tr].to_numpy(),
                                 (fam[tr] != "benign").astype(int), seed)
        expl = shap.TreeExplainer(model)
        tau = threshold_at_fpr(score(X.iloc[b_val].to_numpy()), 0.01)
        W = mc["window_size"]

        def mix(benign_pool, attack_pool, size, share, r):
            n_att = max(5, int(size * share))
            att = r.choice(attack_pool, min(n_att, len(attack_pool)), replace=len(attack_pool) < n_att)
            bn = r.choice(benign_pool, size - len(att), replace=False)
            return bn, att

        # reference and calibration windows use validation traffic with the SAME attack-share
        # distribution as monitored windows (benign + known-family attacks, share ~ U(1%, 10%))
        bn_r, at_r = mix(b_val, k_val, 10_000, 0.05, rng)
        X_ref = X.iloc[np.concatenate([bn_r, at_r])]
        crng = np.random.default_rng(seed + 1000)

        def cal_window(b):
            bn, at = mix(b_val, k_val, W, crng.uniform(0.01, 0.10), crng)
            return X.iloc[np.concatenate([bn, at])]

        ref_pop, ref_alert, thr = calibrate(expl, score, tau, X_ref, cal_window, mc["noise_boot"], seed)
        base_recall = np.mean(score(X.iloc[k_val].to_numpy()) > tau)
        unseen = np.where(fam == held)[0]
        for kind, pool in (("seen", k_seen), ("unseen", unseen)):
            for w in range(n_windows):
                share = rng.uniform(0.01, 0.10)
                bn, att = mix(b_te, pool, W, share, rng)
                idx = np.concatenate([bn, att])
                sig = window_signals(expl, score, tau, X.iloc[idx], ref_pop, ref_alert, X_ref, seed + w)
                rec = float(np.mean(score(X.iloc[att].to_numpy()) > tau))
                rows.append({"seed": seed, "held_out_family": held, "window_kind": kind, "window": w,
                             "attack_share": share, "recall_fpr1": rec, "baseline_recall": base_recall,
                             "degraded": int(base_recall - rec >= mc["recall_drop_delta"]),
                             **sig, **{f"fires_{k}": int(sig[k] > v) if np.isfinite(sig[k]) else 0
                                       for k, v in thr.items()},
                             **{f"thr_{k}": v for k, v in thr.items()}})
        print(f"[ids monitoring] seed={seed} held={held} done", flush=True)
    return pd.DataFrame(rows)


def baf_monitoring(cfg, seed):
    from baf_drift import MONTH, TARGET, cat_cols, read_variant
    bc, mc = cfg["baf"], cfg["monitoring"]
    bdir = ROOT / cfg["paths"]["baf_dir"]
    rows = []
    for dname, stem in (("base", bc["base_file"]), ("drift_variant", bc["drift_variant"])):
        df = read_variant(bdir, stem)
        cats = cat_cols(df.drop(columns=[TARGET]))
        tr, va = df[df[MONTH].isin([0, 1])], df[df[MONTH] == 2]
        Xtr = encode(tr.drop(columns=[TARGET, MONTH]), cats)
        cols = list(Xtr.columns)
        model, score = fit_score("lightgbm", {"num_leaves": 31}, Xtr.to_numpy(), tr[TARGET].to_numpy(), seed)
        expl = shap.TreeExplainer(model)
        Xv = encode(va.drop(columns=[TARGET, MONTH]), cats, cols)
        sv = score(Xv.to_numpy())
        tau = threshold_at_fpr(sv[va[TARGET].to_numpy() == 0], 0.01)
        base_recall = float(np.mean(sv[va[TARGET].to_numpy() == 1] > tau))
        rng = np.random.default_rng(seed)
        X_ref = Xv.sample(min(20_000, len(Xv)), random_state=seed)
        burn = df[df[MONTH].isin(mc["burn_in_months"])]
        X_burn = encode(burn.drop(columns=[TARGET, MONTH]), cats, cols)

        def cal_window(b):  # pre-deployment months: captures natural month-to-month variation
            return X_burn.iloc[rng.choice(len(X_burn), mc["window_size"], replace=False)]

        ref_pop, ref_alert, thr = calibrate(expl, score, tau, X_ref, cal_window, mc["noise_boot"], seed)
        for m in [m for m in range(3, 8) if m not in mc["burn_in_months"]]:
            mdf = df[df[MONTH] == m]
            Xm = encode(mdf.drop(columns=[TARGET, MONTH]), cats, cols)
            ym = mdf[TARGET].to_numpy()
            recall = float(np.mean(score(Xm.to_numpy())[ym == 1] > tau))
            sigs = []
            for w in range(10):  # 10 random windows per month
                idx = rng.choice(len(Xm), mc["window_size"], replace=False)
                sigs.append(window_signals(expl, score, tau, Xm.iloc[idx], ref_pop, ref_alert, X_ref, seed + w))
            sg = pd.DataFrame(sigs)
            rows.append({"seed": seed, "data": dname, "month": m, "recall_fpr1": recall,
                         "baseline_recall": base_recall,
                         "degraded": int(base_recall - recall >= mc["recall_drop_delta"]),
                         **{k: float(sg[k].mean()) for k in thr},
                         **{f"fire_rate_{k}": float((sg[k] > v).mean()) for k, v in thr.items()},
                         **{f"thr_{k}": v for k, v in thr.items()}})
        print(f"[baf monitoring] seed={seed} {dname} done", flush=True)
    return pd.DataFrame(rows)


def summarize(ids, baf, delay):
    out = []
    if ids is not None and len(ids):
        for sig in ("psi", "d_pop", "d_alert"):
            sub = ids.dropna(subset=[sig])
            if sub["degraded"].nunique() == 2:
                out.append({"dataset": "ids", "signal": sig,
                            "auroc_detect_degraded": roc_auc_score(sub["degraded"], sub[sig]),
                            "fire_rate_degraded": sub.loc[sub.degraded == 1, f"fires_{sig}"].mean(),
                            "fire_rate_healthy": sub.loc[sub.degraded == 0, f"fires_{sig}"].mean()})
    if baf is not None and len(baf):
        for (seed, dname), g in baf.groupby(["seed", "data"]):
            g = g.sort_values("month")
            deg = g.loc[g.degraded == 1, "month"]
            known = (deg.min() + delay) if len(deg) else np.nan
            for sig in ("psi", "d_pop", "d_alert"):
                fire = g.loc[g[f"fire_rate_{sig}"] >= 0.5, "month"]
                first = fire.min() if len(fire) else np.nan
                out.append({"dataset": f"baf_{dname}", "seed": seed, "signal": sig,
                            "first_degraded_month": deg.min() if len(deg) else np.nan,
                            "label_confirmed_month": known, "first_fire_month": first,
                            "lead_time_months": known - first if np.isfinite(known) and np.isfinite(first) else np.nan})
    return pd.DataFrame(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config")
    ap.add_argument("--skip-ids", action="store_true")
    ap.add_argument("--skip-baf", action="store_true")
    ap.add_argument("--seeds", nargs="*", type=int, help="override seeds (default: first 3 in config)")
    ap.add_argument("--tag", help="suffix for output files (for running in chunks)")
    ap.add_argument("--merge", action="store_true", help="combine tagged outputs and summarize")
    args = ap.parse_args()
    cfg = load_config(args.config)
    if args.merge:
        d = out_dir(cfg, "monitoring")
        ids = pd.concat([pd.read_csv(p) for p in sorted(d.glob("ids_windows_*.csv"))]) if list(d.glob("ids_windows_*.csv")) else None
        baf = pd.concat([pd.read_csv(p) for p in sorted(d.glob("baf_months_*.csv"))]) if list(d.glob("baf_months_*.csv")) else None
        if ids is not None:
            ids.to_csv(d / "ids_windows.csv", index=False)
        if baf is not None:
            baf.to_csv(d / "baf_months.csv", index=False)
        s = summarize(ids, baf, cfg["monitoring"]["label_delay_months"])
        s.to_csv(d / "monitoring_summary.csv", index=False)
        print(s.to_string())
        return
    d = out_dir(cfg, "monitoring")
    ids = baf = None
    sfx = f"_{args.tag}" if args.tag else ""
    for seed in (args.seeds if args.seeds is not None else cfg["seeds"][:3]):
        set_seed(seed)
        if not args.skip_ids:
            r = ids_monitoring(cfg, seed)
            ids = r if ids is None else pd.concat([ids, r])
        if not args.skip_baf:
            r = baf_monitoring(cfg, seed)
            baf = r if baf is None else pd.concat([baf, r])
    if ids is not None:
        ids.to_csv(d / f"ids_windows{sfx}.csv", index=False)
    if baf is not None:
        baf.to_csv(d / f"baf_months{sfx}.csv", index=False)
    s = summarize(ids, baf, cfg["monitoring"]["label_delay_months"])
    s.to_csv(d / "monitoring_summary.csv", index=False)
    print(s.to_string())


if __name__ == "__main__":
    main()
