# STATUS.md — Project State

Last updated: 2026-12-31

## Current Phase

- **ALL PHASES (0–5) & FOLLOW-UP COMPLETE** — `26/26` requirements in `REQUIREMENTS.md` are **`DONE`** (including `R1.4` per-product `image_anno.csv` defect breakdown & binarized white failure masks from `followup_assets.zip`).

## Phase Summary

| Phase | Deliverable | Gate Status | Notes |
|---|---|---|---|
| **Phase 0** | Research, `AGENTS.md`, `REQUIREMENTS.md`, `RESEARCH.md`, `DECISIONS.md`, `REVIEW_LOG.md`, `config.yaml`, `docs/explain.md`, repo scaffold | `APPROVED` | Committed & pushed as `386c415` |
| **Phase 1** | `01_data_check.ipynb`, `docs/kaggle_phase_1.md`, fixed splits, duplicate audit, confounder check | `DONE` | Verified full Kaggle run (`phase_1_outputs.zip`); committed `7c34008` |
| **Phase 2** | `02_baseline.ipynb`, memory banks, val scores, thresholds, `config_locked.yaml` + SHA-256 | `DONE` | Locked SHA-256 `29923e2d...ae49`; committed `c319418` |
| **Phase 3** | `03_evaluate.ipynb`, test scores, metrics, ROC/histograms/heatmaps, independent metric recomputation | `DONE` | `pcb1` AUROC 0.9705±0.0031; `capsules` AUROC 0.9822±0.0029; `f1262d8` |
| **Phase 4** | `04_break_it.ipynb`, brightness/blur robustness, 8 failure cases + post-hoc diagnostic checks | `DONE` | All 8 failure cases visually inspected; committed `5b34f92` |
| **Phase 5** | `report/REPORT.md`, `report/REPORT.pdf`, verdict, 2-week plan, `README.md`, `docs/viva_prep.md`, final audit | `DONE` | Final fresh audit `PASS`; pushed cleanly to `main` |

## Repository

- Remote: `https://github.com/PushkarPrabhath27/visa-anomaly-detection`
- Branch: `main`

## Active Blockers / Open Questions

1. **GitHub push authentication:** Resolved — `386c415` pushed and verified via `git ls-remote origin`.
2. **Optional comparison model (User confirmed):** WideResNet-50-2 deferred until primary DINOv2 finishes Phases 2–4 cleanly.
3. **Dataset download route on Kaggle (User confirmed):** Direct S3 download inside notebook (`VisA_20220922.tar`, ~1.8 GB); manual private Kaggle Dataset upload (`visa-raw`) documented as backup.
4. **Acceptable error bar for the factory-line verdict (User confirmed):** No preset target; Phase 5 will state an explicit cost assumption **and** show how the verdict changes under alternative cost assumptions.
