# VisA Industrial Anomaly Detection (`pcb1` & `capsules`)

A reproducible, leakage-audited, **normal-only** industrial anomaly detection project built on the **VisA** dataset (`pcb1` and `capsules`). Instead of training a supervised classifier on defects, it learns what *good* parts look like using frozen **DINOv2 ViT-S/14** patch features and flags unfamiliar patches with a PatchCore-style nearest-neighbour memory bank.

All heavy computation ran on Kaggle's free **`GPU T4 x2`** notebooks using a locked configuration (`config_locked.yaml`, SHA-256 verified before testing).

---

## Verified Per-Product Results (Never Averaged)

Each product is evaluated independently across **3 random train/val split seeds (`0, 1, 2`)** on the untouched official test set from `1cls.csv`. The threshold is calibrated on **validation good images only** using the distribution-free conformal rule `k = ceil((n + 1) * 0.95)` targeting a 5% false reject rate. All metrics below were independently recomputed from raw per-image scores by `python -m src.verify_metrics` (`all_matched: true`, tolerance `1e-9`).

### Per-Seed Breakdown

| Product | Seed | Test Set (Defective / Good) | Threshold (`val` only) | AUROC [95% Bootstrap CI] | Missed Defects (FN / Defective) | False Rejects (FP / Good) | TP / FP / TN / FN |
|---|---:|---|---:|---|---|---|---|
| `pcb1` | 0 | 100 / 100 | `0.4625` | `0.9683` [`0.9441`–`0.9866`] | `15/100` (`15.0%`) | `6/100` (`6.0%`) | 85 / 6 / 94 / 15 |
| `pcb1` | 1 | 100 / 100 | `0.4445` | `0.9740` [`0.9527`–`0.9904`] | `8/100` (`8.0%`) | `10/100` (`10.0%`) | 92 / 10 / 90 / 8 |
| `pcb1` | 2 | 100 / 100 | `0.4328` | `0.9692` [`0.9465`–`0.9872`] | `3/100` (`3.0%`) | `18/100` (`18.0%`) | 97 / 18 / 82 / 3 |
| `capsules` | 0 | 100 / 60 | `0.5386` | `0.9848` [`0.9643`–`0.9975`] | `38/100` (`38.0%`) | `1/60` (`1.7%`) | 62 / 1 / 59 / 38 |
| `capsules` | 1 | 100 / 60 | `0.5012` | `0.9827` [`0.9588`–`0.9983`] | `12/100` (`12.0%`) | `2/60` (`3.3%`) | 88 / 2 / 58 / 12 |
| `capsules` | 2 | 100 / 60 | `0.5020` | `0.9790` [`0.9553`–`0.9958`] | `15/100` (`15.0%`) | `3/60` (`5.0%`) | 85 / 3 / 57 / 15 |

### 3-Seed Summary (mean ± std, min–max)

| Product | AUROC | Missed Defect Rate | False Reject Rate | Latency (`ms/img`) |
|---|---|---|---|---|
| `pcb1` | `0.9705 ± 0.0031` (`0.9683`–`0.9740`) | `8.7% ± 6.0%` (`3.0%`–`15.0%`) | `11.3% ± 6.1%` (`6.0%`–`18.0%`) | `109.54` (`78.70` extract + `30.85` score) |
| `capsules` | `0.9822 ± 0.0029` (`0.9790`–`0.9848`) | `21.7% ± 14.2%` (`12.0%`–`38.0%`) | `3.3% ± 1.7%` (`1.7%`–`5.0%`) | `119.95` (`85.89` extract + `34.06` score) |

> **Why never average?** `pcb1` and `capsules` have different defect scales, different validation sizes (`n=181` vs `n=108`), and different test balances (`100/100` vs `100/60`, where each `capsules` good image shifts false reject rate by `~1.7` percentage points).

---

## Key Audit, Robustness & Failure Takeaways

- **Zero exact / verified near-duplicates & clean splits (Phase 1):** All `1,806` images (`pcb1`: 1,104; `capsules`: 702) passed readability checks. Exact SHA-256 checks (file bytes and decoded RGB pixels) and pixel-verified near-duplicate checks (`238,849` merged pHash + DINOv2 embedding candidates) found **`0` exact duplicates** and **`0` verified near-duplicates**. *Caveat:* Stage-3 pixel verification (`256×256` MAE ≤ `2.0`) performed **no spatial alignment**, so shifted or rotated near-duplicate copies could be missed. Contact sheets (`20.8 MB`) are kept locally / in `phase_1_outputs.zip` (gitignored under `D16`).
- **Per-product `image_anno.csv` & missed-defect breakdown:** Retrieved official `pcb1/image_anno.csv` and `capsules/image_anno.csv` (`1,806/1,806` rows matched) via the 0-GPU follow-up step (`outputs/followup_assets/missed_by_defect_type.csv` and `missed_by_exact_combo.csv`). On `pcb1`, **`missing`** is consistently hardest (`4/20` = `20.0%` s0, `4/20` = `20.0%` s1, `2/20` = `10.0%` s2), while **`scratch`** is `0/21` (`0.0%`) missed across all 3 seeds. On **`capsules`**, **every defective image carries `bubble` (`100/100`) and labels overlap heavily** (every `leak`/`misshape` image carries `4` or `5` simultaneous defects), so per-type rates are **not independent** and small exact-combination groups (`n = 12–30`) limit isolated attribution (`bubble+discolor` alone: `14/15` s0, `7/15` s1, `7/15` s2). Note also that `pcb1/048.JPG` (Case #6, `blur_1.0` FN) was already missed on the **`clean`** image (`seed 0`: `0.4341` vs `0.4625`; `seed 1`: `0.4386` vs `0.4445`), so blur did not cause that miss.
- **Image geometry is not a shortcut (Phase 1):** Good and defective images share identical dimensions and aspect ratios within each product (`pcb1`: `1404 x 1070`; `capsules`: `1500 x 1000`). Small mean-brightness differences exist (`+2.12` on `pcb1`, `-2.21` on `capsules` on a 0–255 scale).
- **Strong ranking, sensitive thresholds (Phase 3):** Ranking performance (AUROC) is very stable across seeds (`std ~0.003`), yet the operating threshold varies strongly with which good images land in validation—most visibly on `capsules` seed 0 (`0.5386` vs `0.5012`/`0.5020`), pushing missed defects from `12%`–`15%` up to `38%`.
- **Brightening breaks `pcb1`, not `capsules` (Phase 4):** On `pcb1`, `brightness_1.3` cuts AUROC slightly (`0.9705` → `0.9441`) while exploding false rejects (`11.3%` → `49.7%`); `brightness_1.5` drops AUROC to `0.8218` and false rejects to `97.0%`. On `capsules`, AUROC stays `0.9755`–`0.9808` and false rejects stay `2.8%`–`3.9%` across every brightness setting (`0.5`–`1.5`).
- **Blur breaks thresholds even when AUROC holds (Phase 4):** Blur shifts *both* good and defective patch scores upward relative to the clean-calibrated threshold. On `pcb1`, `blur_2.0` keeps AUROC at `0.9323` yet rejects `93.0%` of good boards (`blur_4.0`: AUROC `0.9071`, `100.0%` false rejects). On `capsules`, `blur_4.0` keeps AUROC at `0.9364` yet rejects `80.0%` of good capsules.
- **Tiny defects & inconclusive post-hoc `896 px` diagnosis (Phase 4):** The farthest clean missed defect on `capsules` (`capsules/Data/Images/Anomaly/039.JPG`) covers only **`209 px`** (`0.0139%` of the image, `2` of `3,456` patches). Re-extracting it post-hoc at `896 px` shorter side raised its score by `+0.0278` (clean) and `+0.0405` (`brightness_1.5`), **but this check is inconclusive**: `896 px` queries were compared against a `672 px`-trained bank, and **good images' scores also rose** (`+0.0306` to `+0.0354` on Cases #3, #4, #8). All untested failure causes (including top-1% dilution and structural blindness to missing `pcb1` header pins) are labelled as **hypotheses**.

---

## Reproducing the Project

### 1. Local Verification & Unit Tests (No GPU Required)

```bash
python -m pytest -q
python -m src.verify_metrics
```

`src.verify_metrics` independently recomputes AUROC, confusion matrices, missed defect rates, and false reject rates from `outputs/phase_3/per_image_scores.csv` and compares them against `outputs/phase_3/metrics.csv` (recorded in `outputs/phase_3/verification.json`).

### 2. Run the Kaggle Notebooks (`01` → `04`)

Each notebook in `notebooks/` is self-contained (generated from `src/` by `python build_notebooks.py`) and runs on Kaggle's free **`GPU T4 x2`** accelerator with Internet **On**. Every notebook starts with `SMOKE_TEST = True` for a fast sanity run, then switches to `SMOKE_TEST = False` via **Save Version → Save & Run All**.

1. **[`notebooks/01_data_check.ipynb`](notebooks/01_data_check.ipynb)** — Downloads `VisA_20220922.tar` (`1,929,840,640` bytes), extracts `pcb1` and `capsules`, verifies `1cls.csv` counts and `LICENSE-DATASET`, runs the exact + near-duplicate audit and confounder check, and generates immutable split CSVs (`seeds 0, 1, 2`). Follow [docs/kaggle_phase_1.md](docs/kaggle_phase_1.md).
2. **[`notebooks/02_baseline.ipynb`](notebooks/02_baseline.ipynb)** — Extracts frozen DINOv2 ViT-S/14 patch features (aspect-preserving, shorter side `672 px`), builds greedy k-center coreset memory banks (`20,000 x 384`, `81.22 MiB` total / `~13.5 MiB` or `14.2 MB` each on disk), calibrates conformal thresholds on **validation good images only**, and writes `config_locked.yaml` + `config_locked.sha256` (`29923e2d9c0fe95ab63d5dade8e30a98fc88e31940dbbd30ec221bef0d2fae49`). Follow [docs/kaggle_phase_2.md](docs/kaggle_phase_2.md).
3. **[`notebooks/03_evaluate.ipynb`](notebooks/03_evaluate.ipynb)** — Verifies `config_locked.sha256`, unseals the official test set once, computes per-product/per-seed metrics with 10,000-resample bootstrap 95% CIs, saves ROC curves, confusion matrices, score histograms, and 16 anomaly heatmaps (`86.37 s`). Follow [docs/kaggle_phase_3.md](docs/kaggle_phase_3.md).
4. **[`notebooks/04_break_it.ipynb`](notebooks/04_break_it.ipynb)** — Verifies `config_locked.sha256`, runs fixed brightness (`0.5, 0.7, 1.3, 1.5`) and Gaussian blur (`1.0, 2.0, 4.0`) perturbations against the locked banks and thresholds, selects 8 stratified failure cases (from `1,894` total errors), and runs post-hoc `896 px` diagnostics (`638.2 s`). Follow [docs/kaggle_phase_4.md](docs/kaggle_phase_4.md).

---

## Repository Layout

```text
├── config.yaml                  # Single source of truth for pre-lock settings
├── config_locked.yaml           # Locked configuration written at end of Phase 2
├── config_locked.sha256         # SHA-256 hash verified by Phases 3 and 4
├── build_notebooks.py           # Generates self-contained .ipynb files from src/
├── src/                         # Core modules (model, baseline, evaluate, break_it, verify_metrics, ...)
├── tests/                       # Unit tests for splits, threshold, metrics, duplicates, perturbations
├── notebooks/                   # 01_data_check .. 04_break_it (generated for Kaggle)
├── splits/                      # Immutable CSV splits (pcb1 & capsules, seeds 0, 1, 2)
├── outputs/phase_1..4/          # Verified JSON/CSV summaries and plots from Kaggle runs
├── docs/                        # Plain-English guides, Kaggle runbooks, and viva prep
├── report/                      # Final report (REPORT.md & REPORT.pdf)
├── DECISIONS.md                 # Pre-locked design decisions (D01–D17)
├── RESEARCH.md                  # Verified dataset, model, licence, and Kaggle facts
└── REVIEW_LOG.md                # Independent code review & ML audit log
```

---

## Licences & Attribution

- **VisA dataset:** The official AWS Open Data / `amazon-science/spot-diff` repository (`LICENSE-DATASET`) releases VisA under **CC BY 4.0** (Attribution 4.0 International). *Discrepancy note:* Anomalib's documentation lists VisA as **CC BY-NC-SA 4.0**; see [`outputs/phase_1/license_check.txt`](outputs/phase_1/license_check.txt) and [`RESEARCH.md`](RESEARCH.md).
- **DINOv2 ViT-S/14 (`vit_small_patch14_dinov2.lvd142m`):** **Apache License 2.0**.

---

## Documentation Links

- [Final Report (`report/REPORT.md`)](report/REPORT.md)
- [Plain-English Project Walkthrough (`docs/explain.md`)](docs/explain.md)
- [Viva & Interview Prep — 20 Q&As (`docs/viva_prep.md`)](docs/viva_prep.md)
- Kaggle Step-by-Step Runbooks:
  - [Phase 1: Data Check](docs/kaggle_phase_1.md)
  - [Phase 2: Baseline & Lock](docs/kaggle_phase_2.md)
  - [Phase 3: Test Evaluation](docs/kaggle_phase_3.md)
  - [Phase 4: Robustness & Failure Analysis](docs/kaggle_phase_4.md)
- Governance & Verification: [DECISIONS.md](DECISIONS.md) | [RESEARCH.md](RESEARCH.md) | [REVIEW_LOG.md](REVIEW_LOG.md)
