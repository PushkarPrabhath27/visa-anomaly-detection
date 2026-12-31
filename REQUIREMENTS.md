# REQUIREMENTS.md — Assignment Checklist

Source of truth: Section 1 of `VisA_agent_prompt.md`.
No phase is complete until its rows are satisfied with real Kaggle outputs (never fake data). Until then, status is `PENDING`.

| ID | Assignment Requirement | Phase | Satisfying File / Figure | Status |
|---|---|---|---|---|
| **R1.1** | Record dataset source URL, repo commit, archive size, and SHA-256 | 0, 1 | `RESEARCH.md`, `outputs/phase_1/data_summary.json` | `DONE` (`1,929,840,640` B, SHA-256 `2eb8690c...f362`) |
| **R1.2** | Record dataset licence (official CC BY 4.0 and note Anomalib CC BY-NC-SA 4.0 discrepancy) | 0, 1 | `RESEARCH.md`, `outputs/phase_1/license_check.txt`, `report/REPORT.md` | `DONE` (`LICENSE-DATASET`: CC BY 4.0) |
| **R1.3** | Record image counts per product (`pcb1`, `capsules`), split, and label vs official `1cls.csv` | 1 | `outputs/phase_1/data_summary.json`, `report/REPORT.md` | `DONE` (`pcb1`: 904/100/100, `capsules`: 542/60/100) |
| **R1.4** | Record defect types from `image_anno.csv`, image sizes, unreadable files | 1 | `outputs/phase_1/data_summary.json`, `outputs/phase_1/defect_types.csv` | `PARTIAL` (0 unreadable; `pcb1` 1404×1070, `capsules` 1500×1000; `image_anno.csv` absent from tar — check in Phase 4) |
| **R1.5** | Create fixed train/val/test split lists for seeds 0, 1, 2 (80/20 on good train; test unchanged) with relative path, label, split, seed, SHA-256 | 1 | `splits/pcb1_seed{0,1,2}.csv`, `splits/capsules_seed{0,1,2}.csv` | `DONE` (`pcb1` 723/181/200; `capsules` 434/108/160) |
| **R1.6** | Audit exact duplicates (file-byte SHA-256 and decoded-pixel SHA-256) within/across splits & classes | 1 | `outputs/phase_1/duplicates_exact.csv`, `outputs/phase_1/duplicate_report.json` | `DONE` (`0` file, `0` pixel across 1,806 images) |
| **R1.7** | Audit near-duplicates (perceptual hash + DINOv2 image embedding NN), distance distributions, pixel verification, contact sheets of closest pairs, and counts at each stage (including 0) | 1 | `outputs/phase_1/duplicates_near.csv`, `outputs/phase_1/contact_sheets/*.png`, `report/REPORT.md` | `DONE` (`230,667` pHash, `14,030` emb, `238,849` merged, `0` verified; contact sheets inspected) |
| **R1.8** | Check for confounders (resolution, brightness, background differences between good and defective) | 1 | `outputs/phase_1/confounder_check.json`, `outputs/phase_1/confounder_plots.png` | `DONE` (0 size diff; ~±2.2/255 brightness shift noted) |
| **R2.1** | Train baseline on **normal images only** using frozen pretrained model features (DINOv2 ViT-S/14 patch NN / PatchCore-style); record timing and GPU memory use | 2 | `src/model.py`, `notebooks/02_baseline.ipynb`, `outputs/phase_2/memory_banks/`, `outputs/phase_2/run_stats.json` | `DONE` (`286.0 s`, `920.5 MB` VRAM, `4.74 GB` RAM, 6×`[20000,384]` banks) |
| **R2.2** | Choose pass/fail threshold **without looking at the test set** (`k = ceil((n+1)*0.95)` on val good scores; secondary 1% & 10% reported) and save val score histograms | 2 | `src/threshold.py`, `outputs/phase_2/thresholds.json`, `outputs/phase_2/val_scores.csv`, `outputs/phase_2/val_histograms.png` | `DONE` (`pcb1`: 0.4625/0.4445/0.4328; `capsules`: 0.5386/0.5012/0.5020) |
| **R2.3** | Lock configuration before testing (`config_locked.yaml` + SHA-256) | 2 | `config_locked.yaml`, `outputs/phase_2/config_locked.sha256` | `DONE` (SHA-256 `29923e2d...ae49`) |
| **R2.4** | Independent ML audit confirms zero test leakage in Phase 2 | 2 | `REVIEW_LOG.md` (Phase 2 ML Auditor pass) | `DONE` (`PASS`, `test_set_sealed: true`) |
| **R3.1** | Report image AUROC per product and per seed (never average pcb1 and capsules); save ROC curves, score histograms with threshold line, and heatmaps | 3 | `outputs/phase_3/metrics.csv`, `outputs/phase_3/roc_curves.png`, `outputs/phase_3/score_histograms.png`, `outputs/phase_3/heatmaps/` | `PENDING` |
| **R3.2** | Report share of defects missed (raw count + %) per product and per seed | 3 | `outputs/phase_3/metrics.csv`, `outputs/phase_3/confusion_matrices.png` | `PENDING` |
| **R3.3** | Report share of good parts wrongly rejected (raw count + %) per product and per seed | 3 | `outputs/phase_3/metrics.csv`, `outputs/phase_3/confusion_matrices.png` | `PENDING` |
| **R3.4** | Show spread across 3 seeds (mean, std, min, max) and bootstrap 95% CI on test images; explain difference | 3 | `outputs/phase_3/metrics_summary.csv`, `report/REPORT.md` | `PENDING` |
| **R3.5** | Independent script recomputes every metric from per-image CSV and matches notebook output | 3 | `src/verify_metrics.py`, `outputs/phase_3/per_image_scores.csv`, `outputs/phase_3/verification.json` | `PENDING` |
| **R4.1** | Test again with brightness factors `0.5, 0.7, 1.3, 1.5` (applied at original resolution, fixed memory bank & threshold) | 4 | `outputs/phase_4/robustness_metrics.csv`, `outputs/phase_4/perturbation_examples.png` | `PENDING` |
| **R4.2** | Test again with Gaussian blur sigmas `1, 2, 4` (applied at original resolution, fixed memory bank & threshold) | 4 | `outputs/phase_4/robustness_metrics.csv`, `outputs/phase_4/perturbation_examples.png` | `PENDING` |
| **R4.3** | Show score-distribution shifts and highlight cases where AUROC holds but fixed threshold fails | 4 | `outputs/phase_4/score_shift_plots.png`, `report/REPORT.md` | `PENDING` |
| **R4.4** | Show at least 5 failure cases (aim for 8: missed defects & rejected good, both products, clean & perturbed) with image, heatmap, mask, score, threshold, defect size, hottest-patch-in-mask, suspected cause, and one diagnostic check | 4 | `outputs/phase_4/failure_cases/`, `outputs/phase_4/failure_cases.json`, `report/REPORT.md` | `PENDING` |
| **R4.5** | Visually inspect every failure case image before explaining causes; label unconfirmed causes as hypotheses | 4 | `report/REPORT.md`, `REVIEW_LOG.md` | `PENDING` |
| **R5.1** | Clear factory-line verdict per product (`yes` / `no` / `only as a supervised trial`) with per-1,000 good and per-100 defective rates, speed, lighting, drift, human re-check, and explicit cost assumption | 5 | `report/REPORT.md`, `report/REPORT.pdf` | `PENDING` |
| **R5.2** | Prioritised day-by-day 2-week plan tied to observed failures with measurement criteria (requiring a fresh test set) | 5 | `report/REPORT.md`, `report/REPORT.pdf` | `PENDING` |
| **R5.3** | Exact reproduction steps in `README.md` | 5 | `README.md` | `PENDING` |
| **R5.4** | Viva preparation doc with 20 likely questions and short answers backed by real results | 5 | `docs/viva_prep.md` | `PENDING` |
| **R5.5** | Final audit by fresh subagent: all requirements met, every number traced to a file, notebooks match `src/`, no `PENDING` left | 5 | `REVIEW_LOG.md` (Phase 5 Final Audit) | `PENDING` |
