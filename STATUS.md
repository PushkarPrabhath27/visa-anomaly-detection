# STATUS.md — Project State

Last updated: 2026-12-29

## Current Phase

- **Phase 0: Research and Plan** — `IN PROGRESS` (deliverables built, awaiting review and user approval at `WAIT FOR USER` gate).

## Phase Summary

| Phase | Deliverable | Gate Status | Notes |
|---|---|---|---|
| **Phase 0** | Research, `AGENTS.md`, `REQUIREMENTS.md`, `RESEARCH.md`, `DECISIONS.md`, `REVIEW_LOG.md`, `config.yaml`, `docs/explain.md`, repo scaffold | `WAIT FOR USER` | Pending final review check & user go-ahead for Phase 1 |
| **Phase 1** | `01_data_check.ipynb`, `docs/kaggle_phase_1.md`, fixed splits, duplicate audit, confounder check | `NOT STARTED` | Blocked on Phase 0 approval |
| **Phase 2** | `02_baseline.ipynb`, memory banks, val scores, thresholds, `config_locked.yaml` + SHA-256 | `NOT STARTED` | Test set remains sealed |
| **Phase 3** | `03_evaluate.ipynb`, test scores, metrics, ROC/histograms/heatmaps, independent metric recomputation | `NOT STARTED` | Unseals test set after hash check |
| **Phase 4** | `04_break_it.ipynb`, brightness/blur robustness, 5-8 failure cases + post-hoc diagnostic checks | `NOT STARTED` | Fixed memory bank & threshold |
| **Phase 5** | `report/REPORT.md` (+ PDF), verdict, two-week plan, `README.md`, `docs/viva_prep.md`, final audit | `NOT STARTED` | Zero `PENDING` left at completion |

## Repository

- Remote: `https://github.com/PushkarPrabhath27/visa-anomaly-detection`
- Branch: `main`

## Active Blockers / Open Questions

1. **GitHub push authentication:** Ready to push after verifying credential manager access.
2. **Optional comparison model:** WideResNet50 comparison is planned only *after* primary DINOv2 ViT-S/14 pipeline passes Phase 3–4 cleanly. Confirm if you want to keep it optional.
3. **Dataset download route on Kaggle:** Default is direct S3 download inside notebook (`VisA_20220922.tar`, ~1.8 GB); manual private Kaggle Dataset upload (`visa-raw`) is documented as backup.
4. **Acceptable error bar for the factory-line verdict:** Will state explicit cost assumption in Phase 5 unless you specify a target SLA (e.g., max missed defects per 100 or max false rejects per 1,000).
