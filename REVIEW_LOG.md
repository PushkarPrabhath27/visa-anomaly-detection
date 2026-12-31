# REVIEW_LOG.md — Independent Review and Audit Log

Every phase passes through independent **Code Reviewer** and **ML Auditor** checks before delivery to the user.

---

## Phase 0 — Research, Plan, Docs, and Config

- **Date:** 2026-12-29
- **Status:** `PASS` (both independent reviewers passed; all minor fixes applied)
- **Files reviewed:** `AGENTS.md`, `STATUS.md`, `REQUIREMENTS.md`, `RESEARCH.md`, `DECISIONS.md`, `config.yaml`, `docs/explain.md`, `.gitignore`

### Code / Config Reviewer Findings (subagent: `code-reviewer`)
- **Verdict:** `PASS` (0 CRITICAL, 0 MAJOR, 4 LOW, 1 INFO)
  1. `[LOW]` `config.yaml`: `image_anno.csv` relative path missing from `dataset` block.
  2. `[LOW]` `REQUIREMENTS.md`: R3.5 did not explicitly list `outputs/phase_3/per_image_scores.csv`.
  3. `[LOW]` `.gitignore`: `VisA*/` pattern could be overly broad on case-insensitive Windows.
  4. `[LOW]` `.gitignore`: `outputs/**/smoke_test/` not explicitly ignored.
  5. `[INFO]` `config.yaml`: Document that Euclidean distance on L2-normalized vectors is monotonic with cosine distance.

### ML Auditor Findings (subagent: `ml-auditor`)
- **Verdict:** `PASS` (0 CRITICAL, 0 MAJOR, 5 MINOR)
  1. `[MINOR]` `config.yaml` / `DECISIONS.md` D10: Unspecified edge case when `k > n` (e.g., 1% target with `n <= 99` or smoke test).
  2. `[MINOR]` `RESEARCH.md` Section 3: Add Kaggle docs link and note that exact quota/reset/RAM details need confirmation on the user's screen in Phase 1.
  3. `[MINOR]` `REQUIREMENTS.md`: Add archive size/SHA-256 (R1.1), val histograms/timing/memory (R2.1–R2.2), and score histograms/heatmaps (R3.1).
  4. `[MINOR]` `config.yaml`: Clarify that `expected_counts` are pre-deduplication counts.
  5. `[MINOR]` `config.yaml`: Note `fp32` fallback guard if `float16` AMP produces non-finite DINOv2 features on bright inputs.

### Fixes Applied
- Updated `config.yaml`: added `image_anno_relpath`, pre-dedup comment on `expected_counts`, `fp32_fallback_on_nonfinite: true`, and `k_overflow_policy: "clamp_to_n_with_warning"`.
- Updated `.gitignore`: changed `VisA*/` to `/VisA*/` and added `outputs/**/smoke_test/`.
- Updated `REQUIREMENTS.md`: added archive size/SHA-256 (`R1.1`), timing/memory/val histograms (`R2.1`–`R2.2`), score histograms/heatmaps (`R3.1`), and `per_image_scores.csv` (`R3.5`).
- Updated `DECISIONS.md`: documented Euclidean/cosine equivalence (`D08`) and `k > n` clamp-with-warning rule (`D10`).
- Updated `RESEARCH.md`: added official Kaggle docs link and marked quota/reset/CPU-RAM specs for on-screen verification in Phase 1.

---

## Phase 1 — Kaggle Setup, Data Check, Fixed Splits, Duplicate Audit & Confounders

- **Date:** 2026-12-29
- **Status:** `PASS` (both independent fresh-context reviewers passed; ready for user Kaggle run)
- **Files reviewed:** `src/__init__.py`, `src/utils.py`, `src/splits.py`, `src/duplicates.py`, `src/confounders.py`, `src/data_check.py`, `tests/test_utils.py`, `tests/test_splits.py`, `tests/test_duplicates.py`, `tests/test_confounders.py`, `tests/test_data_check.py`, `build_notebooks.py`, `notebooks/01_data_check.ipynb`, `docs/kaggle_phase_1.md`, `config.yaml`

### ML Auditor Findings (subagent: `ml-auditor`, fresh context)
- **Verdict:** `PASS` (0 CRITICAL, 0 MAJOR, 5 MINOR)
  1. `[MINOR]` `src/duplicates.py`: `DEFAULT_DINO_IMG_SIZE = 518` hardcoded; missing assertion against `config["model"]["embedding_dim"]`.
  2. `[MINOR]` `src/duplicates.py`: Unaligned `256x256` MAE pixel verification not recorded in `duplicate_report.json["rule"]`.
  3. `[MINOR]` `src/duplicates.py`: `audit_split_seed` not explicitly recorded in `duplicate_report.json`.
  4. `[MINOR]` `docs/kaggle_phase_1.md` vs `build_notebooks.py`: Hardware info and explicit manifest/non-overwrite lines promised in guide were not printed in notebook.
  5. `[MINOR]` `src/data_check.py`: `data_summary.json` did not point to `confounder_check.json` for image size summary.

### Code Reviewer Findings (subagent: `code-reviewer`, fresh context)
- **Initial Verdict:** `FAIL` (5 MAJOR, 4 MINOR)
  1. `[MAJOR]` `nbformat` 4.5 schema violation: missing cell `"id"` fields in `notebooks/01_data_check.ipynb`.
  2. `[MAJOR]` Potential read-only `/kaggle/input/` write crash when attached dataset lacks `split_csv/1cls.csv`.
  3. `[MAJOR]` Unpinned `PyYAML>=6.0` and missing `timm` check in notebook setup cell.
  4. `[MAJOR]` Docs promised hardware info (GPU model, CPU count, RAM) that code never collected/printed.
  5. `[MAJOR]` Missing `tests/test_data_check.py` and tar symlink/hardlink rejection tests.
  6. `[MINOR]` Hardcoded product names in `_detect_top_level_prefix()`.
  7. `[MINOR]` `safe_extract_visa_tar()` buffered full file bytes in RAM.
  8. `[MINOR]` Hardcoded `518`/ImageNet mean/std in `src/duplicates.py`.
  9. `[MINOR]` Clarify `/kaggle/working/` vs local `outputs/phase_1/smoke_test/` in `docs/kaggle_phase_1.md`.
- **Fixes Applied:**
  - Added deterministic cell IDs (`phase1_cell_00`..`phase1_cell_12`); verified `nbformat.validate` with `warnings=error`.
  - Updated `discover_data_root()` to prefer roots with `split_csv/1cls.csv`; notebook downloads missing `1cls.csv` to writable `work_dir / split_csv_rel` and passes `split_csv_path` into `run_phase1()`.
  - Pinned `imagehash==4.3.1`, `PyYAML==6.0.2`, and `timm==1.0.12` (installed only if missing, never touching PyTorch/torchvision).
  - Added `collect_hardware_info()` to `src/utils.py`, included in `data_summary.json` and `manifest.json["meta"]["hardware"]`, and printed hardware + manifest + smoke-isolation confirmations in notebook.
  - Added `tests/test_data_check.py` and symlink/hardlink rejection tests in `tests/test_utils.py`.
  - Passed `product_set` to `_detect_top_level_prefix()`, added `import shutil`, streamed extraction with `shutil.copyfileobj`.
  - Moved `dino_embed_img_size: 518` to `config.yaml`, passed mean/std/dim into `extract_dinov2_embeddings()` with dim assertion, recorded `audit_split_seed` and `alignment` in `duplicate_report.json`, added `image_size_summary_file` in `data_summary.json`, and clarified smoke zip path in `docs/kaggle_phase_1.md`.
- **Re-Check Verdict:** `PASS` (`19 passed in 56.97s`, `NBFORMAT_VALIDATE_OK`, `ALL_EMBEDDED_MATCH: True`).
  - Remaining non-blocking `[MINOR]` note: unused helper `_looks_like_data_root()` in `src/utils.py` (safe to clean up in Phase 2).

---

## Phase 2 — Baseline Memory Banks, Validation Thresholds & Config Lock

- **Date:** 2026-12-31
- **Status:** `PASS` (both independent fresh-context reviewers passed; ready for user Kaggle run)
- **Files reviewed:** `src/utils.py`, `src/model.py`, `src/threshold.py`, `src/baseline.py`, `tests/test_model.py`, `tests/test_threshold.py`, `tests/test_baseline.py`, `build_notebooks.py`, `notebooks/02_baseline.ipynb`, `docs/kaggle_phase_2.md`

### ML Auditor Findings (subagent: `ml-auditor`, fresh context)
- **Verdict:** `PASS` (0 CRITICAL, 0 MAJOR, 3 MINOR)
  1. `[MINOR]` `src/baseline.py`: Validation cache uses `float16` while Phase 3 extracts test features in `float32` (~1e-3 L2 quantization diff). Will note explicitly in Phase 3 doc/audit.
  2. `[MINOR]` `src/model.py`: `_greedy_kcenter_torch` used implicit `-1.0` sentinel instead of an explicit `selected_mask`.
  3. `[MINOR]` `docs/kaggle_phase_2.md` vs `build_notebooks.py`: Notebook did not explicitly print `config_locked.yaml` and `config_locked.sha256` filenames in the final summary.

### Code Reviewer Findings (subagent: `code-reviewer`, fresh context)
- **Verdict:** `PASS` (0 CRITICAL, 0 MAJOR, 5 MINOR; `38 passed in 54.48s`)
  1. `[MINOR]` CRLF vs LF line endings in embedded `splits/*.csv` (parsed identically by `csv.DictReader`).
  2. `[MINOR]` Redundant CPU→GPU copy of `memory_bank` per validation image (fast on PCIe; optional optimization for Phase 3).
  3. `[MINOR]` Python-loop inner chunking in `_greedy_kcenter_torch` (`~920k` launches for `pcb1`).
  4. `[MINOR]` `load_dinov2_model` checked exact string `device != "cuda"` instead of `not device.startswith("cuda")`.
  5. `[MINOR]` `run_phase2` length (~235 lines) & `.2f` FPR key formatting (non-blocking).

### Fixes Applied After Review
- `src/model.py`: Updated `_greedy_kcenter_torch` to use a single GPU `torch.matmul(feats, center)` op (replacing inner chunk loop) and explicit boolean `selected_mask`; updated `load_dinov2_model` to check `device.startswith("cuda")`.
- `build_notebooks.py`: Added explicit `Config lock written: config_locked.yaml and config_locked.sha256 inside {zip_path.name}` print line in Phase 2 summary only; rebuilt both notebooks.
- **Verification:** `pytest -v` -> **`38 passed in 74.88s`**; `notebooks/02_baseline.ipynb` `nbformat 4.5` (`warnings=error`) -> `OK`, executed end-to-end on fake data with **zero test images on disk** -> `END_TO_END_PHASE2_NOTEBOOK_OK | zip_entries: 13 | banks: 6 | locked_sha: 85576e32ffa9`.
- **Not tested locally:** PyTorch / `timm` / CUDA GPU paths (no GPU/PyTorch locally); will be exercised first on Kaggle `GPU T4 x2` with `SMOKE_TEST = True`.

---

## Phase 3 — Honest Measurement & Independent Verification

- **Date:** 2026-12-31
- **Status:** `PASS` (both independent fresh-context reviewers passed; Windows LF fix + hardening applied and re-verified)
- **Files reviewed:** `src/metrics.py`, `src/verify_metrics.py`, `src/evaluate.py`, `tests/test_metrics.py`, `tests/test_evaluate.py`, `build_notebooks.py`, `notebooks/03_evaluate.ipynb`, `docs/kaggle_phase_3.md`

### ML Auditor Findings (subagent: `ml-auditor`, fresh context)
- **Verdict:** `PASS` (0 CRITICAL, 0 MAJOR, 4 MINOR)
  1. `[MINOR]` Phase 2 `manifest.json` `config_hash` not cross-checked against `verified_sha`.
  2. `[MINOR]` Loaded memory bank shape not asserted against `config_locked.yaml["phase2_lock"]["memory_bank_shapes"]` in full mode.
  3. `[MINOR]` `verify_metrics.py` reuses `src.metrics` helpers (math correctness covered by hand-computed unit tests in `tests/test_metrics.py`).
  4. `[MINOR]` `docs/kaggle_phase_3.md` did not explicitly mention `float16` cache / `float32` distance parity.

### Code Reviewer Findings (subagent: `code-reviewer`, fresh context)
- **Verdict:** `PASS` (0 CRITICAL, 0 MAJOR, 8 MINOR; `50 passed in 72.19s`)
  - Highlighted ZipSlip-safe allowlisted zip extraction, zero averaging across products, exact embedded parity for all 15 files, and clean beginner guide.
  - Key optional suggestions: `config_hash` cross-check, ZipSlip unit test for `_safe_extract_phase2_zip`, optional GPU-resident bank caching.

### Fixes Applied After Review & End-to-End Execution
- **Bug caught by end-to-end execution:** `build_notebooks.py` `_embed_file_cell()` wrote embedded files without `newline='\n'`, causing Windows CRLF conversion to change `config_locked.yaml`'s SHA-256 and trip the lock guard on Windows. Fixed with `newline='\\n'` so LF bytes match identically on Windows and Linux Kaggle.
- `src/evaluate.py`: Cross-checked Phase 2 `manifest["config_hash"] == verified_sha` and asserted loaded bank shape against `config_locked.yaml["phase2_lock"]["memory_bank_shapes"]` in full mode.
- `tests/test_evaluate.py`: Added `test_safe_extract_phase2_zip_rejects_traversal_and_filters_allowlist`.
- `docs/kaggle_phase_3.md`: Added plain-English note on `float16` cache / `float32` distance parity with Phase 2.
- **Verification:** Rebuilt all 3 notebooks; `pytest -v` -> **`51 passed in 61.04s`**; `notebooks/03_evaluate.ipynb` `nbformat 4.5` (`warnings=error`) executed end-to-end on fake data with **zero train/val images on disk** -> `END_TO_END_PHASE3_NOTEBOOK_OK | zip_entries: 25 | heatmaps: 16 | all_matched: True`.
- **Not tested locally:** Real PyTorch / `timm` / CUDA GPU scoring against real VisA and real Phase 2 `phase_2_outputs.zip`; will be verified first on Kaggle with `SMOKE_TEST = True`.

---

## Phase 4 — Robustness Stress Test & Failure Case Analysis

- **Date:** 2026-12-31
- **Status:** `PASS` (both independent fresh-context reviewers initially caught the same MAJOR mask-downsampling bug; fixed, regression-tested, rebuilt, and both returned `PASS` on re-check)
- **Files reviewed:** `src/perturbations.py`, `src/break_it.py`, `tests/test_perturbations.py`, `tests/test_break_it.py`, `build_notebooks.py`, `notebooks/04_break_it.ipynb`, `docs/kaggle_phase_4.md`

### Initial Findings
- **ML Auditor (`ad4b1d29-4d53-4818-a581-2d887a356f66`):** `FAIL` (1 MAJOR, 3 MINOR)
- **Code Reviewer (`fc5dc6cb-c9f2-40ee-824b-ba61fa27ef00`):** `FAIL` (1 MAJOR, 5 MINOR; `62 passed in 74.99s`)
- **MAJOR bug caught by both:** `src/break_it.py:compute_mask_stats()` used `uint8` `L`-mode `Image.Resampling.BOX` downsampling, which rounded tiny defects (< 0.5/255 mean) down to `0` (`defect_patches = 0`, `hottest_patch_in_mask = False`).

### Fixes Applied
- `src/break_it.py`: Switched mask downsampling to `Image.fromarray(mask_bin.astype(np.float32), mode="F").resize((grid_w, grid_h), resample=Image.Resampling.BOX)`. Added `assert robustness_rows` / `assert summary_rows`, recorded `auroc_holds_min` and `threshold_fail_rate_max` in `run_stats.json`, and noted `image_anno.csv` absence in `failure_cases.json["selection_rule"]`.
- `src/perturbations.py`: Switched `apply_brightness()` to `np.rint(np.clip(...)).astype(np.uint8)`.
- `tests/test_break_it.py`: Added regression test `test_compute_mask_stats_preserves_single_pixel_defect_on_large_mask` (`1500x1500` 1-px defect → `48x48` grid).
- `docs/kaggle_phase_4.md`: Fixed `AssertionError` → `ValueError` in hash mismatch row and listed `robustness_summary.csv`, `failure_cases.json`, `run_stats.json`.
- Rebuilt all 4 notebooks (`python build_notebooks.py`).

### Re-Check Verdicts
- **ML Auditor:** **`PASS`** (all findings verified).
- **Code Reviewer:** **`PASS`** (`12 passed in 14.30s`, `nbformat 4.5`, 17/17 embedded files match disk exactly, `PARITY_OK: True`).
- **End-to-end fake-data execution (pre-fix):** `END_TO_END_PHASE4_NOTEBOOK_OK | zip_entries: 15 | failure_cases: 8 | fc_pngs: 8` (`12.7 s`, `warnings=error`).
- **Not tested locally:** PyTorch / `timm` / CUDA GPU paths on real VisA and real Phase 2 banks; will be exercised first on Kaggle with `SMOKE_TEST = True`.

---

## Phase 5 — Final Report, PDF, README, Viva Prep & Independent Audit

- **Date:** 2026-12-31
- **Status:** `PASS` (fresh independent audit passed; all 5 minor documentation items fixed)
- **Deliverables audited:** `report/REPORT.md`, `report/REPORT.pdf` (16 pages, embedded figures), `README.md`, `docs/viva_prep.md`, `REQUIREMENTS.md`

### Final Independent Auditor (`ml-auditor`, fresh context)
- **Verdict:** **`PASS`** (0 CRITICAL, 0 MAJOR, 5 MINOR)
  - Every headline and table figure traced directly to real verified Kaggle outputs (`outputs/phase_1..4/`).
  - Zero `PENDING` markers remain in `report/REPORT.md`, `README.md`, or `docs/viva_prep.md`.
  - `pcb1` and `capsules` are never averaged into one headline number.
  - All 5 MINOR items fixed: notebook filenames in `REPORT.md` §12, `MiB/MB` clarification in `viva_prep.md` Q8, `20:1` baseline cost ratio in `viva_prep.md` Q19, `R1.4` note in `REQUIREMENTS.md`, and `(from heatmap PNG)` attribution for peak-patch values in `REPORT.md` §9.
  - `report/REPORT.pdf` regenerated cleanly after §9/§12 edits.

---

## Post-Delivery Outside-Review Fixes Audit

- **Date:** 2026-12-31
- **Status:** `PASS` (no retraining, no threshold changes, no baseline number changes)
- **Auditor (`ml-auditor`, fresh context):** **`PASS`** (0 CRITICAL, 0 MAJOR, 2 minor polish items fixed)
- **Fixes verified:**
  1. `src/data_check.py`: Checks `{product}/image_anno.csv` before root fallback; added `src/defect_breakdown.py` + `tests/test_defect_breakdown.py` (multi-label safe); CPU-only fetch steps in `docs/kaggle_cpu_followup.md`.
  2. `report/REPORT.md`, `README.md`, `docs/viva_prep.md`: Labelled `896 px` post-hoc check **inconclusive** (cross-resolution confound; good scores also rose); labelled untested failure causes as **hypotheses**.
  3. Re-opened all 8 failure PNGs at high res and updated `REPORT.md` §9 (including Case #8's large far-left background cloth hotspot `xy ≈ [2, 27]`).
  4. `src/break_it.py`: `save_failure_case_figure()` maps nonzero GT mask pixels to white `255` + pixel-verified regression test in `tests/test_break_it.py`.
  5. Added `.gitattributes` enforcing `eol=lf` for `splits/*.csv`, normalized local CSVs to LF, documented canonical LF SHA-256 hashes in `REPORT.md` §3, and verified 6/6 exact on-disk matches.
  6. Removed unsourced consumer-electronics/pharma claim, clarified contact sheets are gitignored under `D16` (and annotated `REQUIREMENTS.md` `R1.7`), and stated unaligned near-duplicate verification caveat.
- **Verification:** `pytest -v` -> **`66 passed in 91.18s`** + strengthened mask binarization test **`1 passed in 2.88s`**; `report/REPORT.pdf` regenerated (`7,960,360` bytes); all 4 notebooks rebuilt.
