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
