# When Detectors Meet the Unseen

**Out-of-distribution generalization, temporal drift and attribution stability of ML models for financial cyber-fraud detection: a Korea-to-Canada case study**

Tae Yeon Eom · MSAI, The University of Texas at Austin · Final project for *Case Studies in Machine Learning* (Fall 2026)

**[Read the paper (PDF)](paper/When_Detectors_Meet_the_Unseen.pdf)**

## Summary

Machine-learning detectors for intrusion and fraud are usually validated as if the future will look like the training data. In production, attackers bring techniques the model has not seen, data drift over time, and ground-truth labels arrive late. This project measures all three failures on public benchmarks. It is motivated by the 2026 AI-assisted intrusions into peripheral services at South Korean financial institutions, and its findings are mapped to Canadian supervisory guidance (OSFI E-23, B-13 and B-10).

![Recall on an unseen attack family](results_final/figures/fig_loao_heatmap.png)

*Recall on an attack family the detector never saw in training (train on four families, test on the fifth), at 1% and 5% false-positive rates. Mean over three seeds.*

## Key findings

- **Unseen attacks.** Supervised detectors recalled known attack families almost perfectly, but recall on an unseen family at a 1% false-positive rate ranged from 0.00 to 1.00. Gradient-boosted ensembles generalized best, and a benign-only autoencoder helped only at a 5% budget.
- **Drift and manipulation.** A fraud model that relied on two temporarily predictive features lost most of its recall at the change point (threshold fixed on month 5: 0.55 → 0.16). Editing one applicant-controlled field cut recall from 0.27 to 0.08.
- **Monitoring without labels.** Label-free signals flagged distribution change but could not tell whether performance had suffered. SHAP attribution shift separated degraded windows best (AUROC 0.81, against 0.78 for input PSI), but it also fired on new attacks that were still being detected.

**Takeaway:** evaluate, document and monitor detectors on the attacks and time periods they have not seen.

## Research questions

| RQ | Question | Script |
|---|---|---|
| RQ1 | How much recall does a binary detector lose on an attack family it never saw? Do benign-only novelty detectors close the gap? | `src/ids_loao.py` |
| RQ2 | How much does fraud recall degrade under month-over-month drift and constrained manipulation? | `src/baf_drift.py` |
| RQ3 | Does SHAP attribution shift warn of degradation earlier than input PSI, without labels? | `src/monitoring.py` |

## 1. Get the data (not included in this repository)

1. **LycoS-Unicas-IDS2018** (Cantone et al., 2024): download `LycoS18_dataset.csv` from the link in
   <https://github.com/MarcoCantone/LycoS-Unicas-IDS2018> and place it at `data/raw/LycoS18_dataset.csv`.
   Fallback: the original CSE-CIC-IDS2018 files on AWS Open Data (`aws s3 ls --no-sign-request s3://cse-cic-ids2018/`);
   in that case, update the class names in `config.yaml`.
2. **Bank Account Fraud (BAF) suite** (Jesus et al., 2022): download from Kaggle (`sgpjesus/bank-account-fraud-dataset-neurips-2022`) and put
   `Base.csv` and `Variant V.csv` (CSV or Parquet) in `data/raw/baf/`.

## 2. Run

**Windows, easiest:** double-click `run_quick_windows.bat` (1 seed, small models, about 30–90 minutes).
It checks Python, installs the packages, skips any dataset that is missing, and keeps the window open.
Results go to `results_quick/`. When that works, `run_full_windows.bat` runs the full configuration in `config.yaml` (5 seeds; can take many hours).

**Command line:**

```bash
pip install -r requirements.txt
python run_all.py --quick    # quick first pass  -> results_quick/
python run_all.py            # everything, in order -> results/
# or step by step (from src/):
python ids_prepare.py        # cleaning + stratified ~1M sample  -> results/ids/data_cleaning_log.json
python ids_loao.py           # RQ1                               -> results/ids/*.csv
python baf_drift.py          # RQ2                               -> results/baf/*.csv
python monitoring.py         # RQ3                               -> results/monitoring/*.csv
python make_figures.py       # figures + tables for the paper    -> results/figures, results/tables
```

**Reported results.** The numbers in the paper use `config_final.yaml` (3 seeds, default IDS hyperparameters). Their outputs are included in [`results_final/`](results_final/): figures, tables, per-seed CSVs, and every reported number in `key_numbers.json`.

**Runtime.** On a laptop the full run can take many hours, mostly in `ids_loao.py`. For a first pass,
set `seeds: [0]` and `models: {fast: true}` in `config.yaml`, or run `python ids_loao.py --no-tune`.
Long runs can be split by seed and merged afterwards, e.g. `python ids_loao.py --config ../config_final.yaml --no-tune --part main --seeds 0 --tag main_s0`
and then `python ids_loao.py --config ../config_final.yaml --merge` (the same `--seeds/--tag/--merge` options exist in `monitoring.py`; `baf_drift.py` takes `--seeds/--tag`).

**Smoke test (no real data needed).** `python tests/make_synthetic.py data/synthetic`, then run any script with
`--config ../tests/config_synthetic.yaml`. Synthetic numbers are meaningless; never report them.

## 3. Design choices

- **Leakage control**: flow IDs, IPs, source port and timestamps are dropped; protocol/destination port are a
  with/without sensitivity test (`analysis == "header_sensitivity"`).
- **No chronological split on CSE-CIC-IDS2018**: attacks were run one or two families per day, so a time split would
  confound drift with unseen attacks. Drift is studied on BAF only.
- **Binary formulation + leave-one-attack-family-out (LOAO)**: train on four pooled families, test on the fifth; tuning uses an inner
  leave-family-out loop so it never sees the held-out family.
- **Fixed false-positive budget**: thresholds are set on *validation benign* scores at 1% / 5% FPR, then frozen.
- **Imbalance**: cost-sensitive weights (not resampling), so the benign score distribution that sets the threshold is untouched.
- **Novelty detectors** (Isolation Forest, autoencoder) are trained on benign rows only.
- **Prevalence-aware comparison**: compare families on recall@FPR and AUROC; compare PR-AUC/MCC only within a family.
- **Matched SHAP baselines**: alerts are compared with validation alerts (`rho_alert`), populations with populations (`rho_pop`).

## 4. Layout

```
config.yaml            full settings (5 seeds)
config_final.yaml      settings used for the reported results (3 seeds)
config_quick.yaml      quick first pass (1 seed)
src/common.py          thresholds, metrics, bootstrap CIs, PSI, SHAP ranking stability
src/models.py          model zoo (cost-sensitive supervised; benign-only novelty detectors)
src/ids_prepare.py     LycoS18 cleaning and sampling
src/ids_loao.py        RQ1
src/baf_drift.py       RQ2
src/monitoring.py      RQ3
src/baf_shortcut.py    RQ2 supplement: Variant V with/without the appended bias features x1, x2
src/eda.py             exploratory figures
src/make_figures.py    figures and tables
src/results_summary.py every reported number -> results/key_numbers.json
tests/                 synthetic data generator and config for smoke tests
results_final/         outputs behind the reported results
paper/                 the final paper (PDF)
```

## Responsible use and AI assistance

Only public datasets are used; no live systems are tested and no offensive tools are run.
AI tools were used for literature verification, as the execution environment for the final multi-seed runs, for figure generation and for proofreading, as described in Appendix B of the paper. The research design, analysis and conclusions are the author's.

## Citation

If you use this work, please cite it (GitHub's **Cite this repository** button uses `CITATION.cff`):

```bibtex
@misc{eom2026detectors,
  author = {Eom, Tae Yeon},
  title  = {When Detectors Meet the Unseen: Out-of-Distribution Generalization, Temporal Drift and Attribution Stability of Machine Learning Models for Financial Cyber-Fraud Detection},
  year   = {2026},
  note   = {Final project, Case Studies in Machine Learning, MSAI, The University of Texas at Austin},
  url    = {https://github.com/TYE-SecAI-GRC/fincyber-ml}
}
```

## License

The code is released under the MIT License (see `LICENSE`). The paper and figures are © 2026 Tae Yeon Eom. The datasets are not redistributed here and remain under their original licenses.
