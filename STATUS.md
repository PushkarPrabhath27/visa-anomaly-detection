# STATUS.md — Project State

Last updated: 2026-12-29

## Current Phase

- **Phase 0: Research and Plan** — `APPROVED` (verified local & remote `HEAD` = `386c415`; both reviewers returned `PASS`).
- **Phase 1: Kaggle Setup & Data Check** — `DONE` (real Kaggle `phase_1_outputs.zip` verified: `smoke_test=false`, 26/26 SHA-256 OK, `config_hash` exact match, 1,806 images checked, 0 exact / 0 verified near duplicates, contact sheets inspected visually, 6 fixed splits committed to `splits/`).
- **Phase 2: Baseline & Threshold** — `DONE` (real Kaggle `phase_2_outputs.zip` verified: `smoke_test=false`, `test_set_sealed=true`, 12/12 SHA-256 OK, locked SHA-256 `29923e2d...ae49`, 286.0 s, 920.5 MB VRAM, 6×`[20000,384]` memory banks).
- **Phase 3: Honest Measurement** — `DONE` (real Kaggle `phase_3_outputs.zip` verified & pushed as `f1262d8`: `smoke_test=false`, locked SHA-256 match, 24/24 SHA-256 OK, `verification.json` `all_matched: true`, 0 sanity alarms; `pcb1` AUROC `0.9705 ± 0.0031`, `capsules` AUROC `0.9822 ± 0.0029`; latency `109.5` / `120.0 ms/image`).
- **Phase 4: Try to Break It** — `DONE` (real Kaggle `phase_4_outputs.zip` verified: `smoke_test=false`, locked SHA-256 match, 14/14 SHA-256 OK, `638.2 s`, `18` `AUROC_HOLDS_THR_FAILS` flags, all 8 failure-case images visually inspected).
- **Phase 5: Report & Verdict** — `IN PROGRESS` (writing `report/REPORT.md`, `report/REPORT.pdf`, `README.md`, `docs/viva_prep.md`, and running final fresh audit).

## Phase Summary

| Phase | Deliverable | Gate Status | Notes |
|---|---|---|---|
| **Phase 0** | Research, `AGENTS.md`, `REQUIREMENTS.md`, `RESEARCH.md`, `DECISIONS.md`, `REVIEW_LOG.md`, `config.yaml`, `docs/explain.md`, repo scaffold | `APPROVED` | Committed & pushed as `386c415` |
| **Phase 1** | `01_data_check.ipynb`, `docs/kaggle_phase_1.md`, fixed splits, duplicate audit, confounder check | `DONE` | Verified full Kaggle run (`phase_1_outputs.zip`); committed `7c34008` |
| **Phase 2** | `02_baseline.ipynb`, memory banks, val scores, thresholds, `config_locked.yaml` + SHA-256 | `DONE` | Locked SHA-256 `29923e2d...ae49`; committed `c319418` |
| **Phase 3** | `03_evaluate.ipynb`, test scores, metrics, ROC/histograms/heatmaps, independent metric recomputation | `DONE` | `pcb1` AUROC 0.9705±0.0031; `capsules` AUROC 0.9822±0.0029; `f1262d8` |
| **Phase 4** | `04_break_it.ipynb`, brightness/blur robustness, 5-8 failure cases + post-hoc diagnostic checks | `DONE` | All 8 failure cases visually inspected; committed next |
| **Phase 5** | `report/REPORT.md` (+ PDF), verdict, two-week plan, `README.md`, `docs/viva_prep.md`, final audit | `IN PROGRESS` | Final delivery + audit |

## Repository

- Remote: `https://github.com/PushkarPrabhath27/visa-anomaly-detection`
- Branch: `main`

## Active Blockers / Open Questions

1. **GitHub push authentication:** Resolved — `386c415` pushed and verified via `git ls-remote origin`.
2. **Optional comparison model (User confirmed):** WideResNet-50-2 deferred until primary DINOv2 finishes Phases 2–4 cleanly.
3. **Dataset download route on Kaggle (User confirmed):** Direct S3 download inside notebook (`VisA_20220922.tar`, ~1.8 GB); manual private Kaggle Dataset upload (`visa-raw`) documented as backup.
4. **Acceptable error bar for the factory-line verdict (User confirmed):** No preset target; Phase 5 will state an explicit cost assumption **and** show how the verdict changes under alternative cost assumptions.
