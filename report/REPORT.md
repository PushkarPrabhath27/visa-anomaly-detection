# VisA Anomaly Detection Report — `pcb1` and `capsules`

> **How to read this report:** Every number below comes directly from real Kaggle `GPU T4 x2` runs (`outputs/phase_1` through `outputs/phase_4`) using a configuration locked before the test set was unsealed. Technical terms are defined in plain English the first time they appear. `pcb1` and `capsules` are always reported separately — never averaged into one headline score.

---

## 1. Executive Summary

- **Strong ranking, fragile fixed cutoff:** Across 3 random train/validation splits (`seeds 0, 1, 2`), the frozen **DINOv2** patch nearest-neighbour detector achieved **AUROC** (a ranking score where `1.0` is perfect and `0.5` is random guessing) of **`0.9705 ± 0.0031`** on `pcb1` and **`0.9822 ± 0.0029`** on `capsules`. However, turning that score into a real pass/reject cutoff using only a small normal validation set produced large error swings across seeds.
- **Clean test errors (mean ± std across 3 seeds):**
  - **`pcb1`:** missed defects **`8.7% ± 6.0%`** (range `3%–15%`); false rejects **`11.3% ± 6.1%`** (range `6%–18%`).
  - **`capsules`:** missed defects **`21.7% ± 14.2%`** (range `12%–38%`); false rejects **`3.3% ± 1.7%`** (range `1.7%–5.0%`).
- **Lighting and focus break the fixed threshold:** Brightening `pcb1` by `1.3×` kept AUROC at `0.9441` but spiked false rejects to **`49.7%`**. Heavy blur (`σ = 4.0`) pushed false rejects to **`100.0%`** on `pcb1` (AUROC `0.9071`) and **`80.0%`** on `capsules` (AUROC `0.9364`).
- **Visual failure inspection revealed candidate causes (all untested causes labelled as hypotheses):** (1) tiny `2-patch` specks on `capsules` (*hypothesis:* diluted by top-1% averaging), (2) **missing header pins** on `pcb1` (*hypothesis:* normal cloth behind the missing pin fools patch matching), and (3) foreign debris (`pcb1` black thread/wire), background cloth variance, and blur-induced smoothing (including large left-edge background hotspots on both `blur_4.0` cases).
- **Inconclusive post-hoc `896 px` check:** Re-running failure cases at `896 px` against the locked `672 px` memory bank shifted *both* defective and good scores upward (confounded cross-resolution test) — labelled **inconclusive**.
- **Factory-line verdict:** **`pcb1` → supervised trial only** (with locked lighting, locked focus, and a separate pin-count check). **`capsules` → no for unattended deployment today** (supervised trial only after recalibrating the threshold on a larger normal validation set).

---

## 2. Data Source, Licence & Counts

**Data source (verified in Phase 1 `outputs/phase_1/data_summary.json`):**

- Official repository: `https://github.com/amazon-science/spot-diff` (commit `2a692ab`), split file `split_csv/1cls.csv` (strictly one-class: good images only in training; never `2cls_*`).
- Direct archive: `https://amazon-visual-anomaly.s3.us-west-2.amazonaws.com/VisA_20220922.tar`
  - Filename: `VisA_20220922.tar`
  - Size: **`1,929,840,640` bytes** (~1.80 GiB)
  - SHA-256 (a unique digital fingerprint of the file): `2eb8690c803ab37de0324772964100169ec8ba1fa3f7e94291c9ca673f40f362`
- **Licence discrepancy (`outputs/phase_1/license_check.txt`):** The archive's own `LICENSE-DATASET` file and AWS Open Data specify **CC BY 4.0** (allows sharing and commercial use with attribution). However, Anomalib's documentation lists **CC BY-NC-SA 4.0** (NonCommercial-ShareAlike). We record this discrepancy explicitly; anyone planning commercial reuse should verify legal guidance against the official Amazon dataset release.
- **Per-product annotation files (`image_anno.csv`):** The official VisA layout stores annotations per product at `pcb1/image_anno.csv` and `capsules/image_anno.csv`. Both files were retrieved via the 0-GPU CPU-only follow-up step (`outputs/followup_assets/`, **`1,806` rows matched — 100% coverage**) and joined with Phase 3 `per_image_scores.csv` using `src/defect_breakdown.py` (see Section 7 for the full missed-defect breakdown by official defect type, product, and seed).

| Product | Train (good) | Test (good) | Test (defective) | Total | Image resolution (W × H) | Aspect ratio | Unreadable |
|---|---:|---:|---:|---:|---:|---:|---:|
| `pcb1` | 904 | 100 | 100 | **1,104** | `1404 × 1070` (all) | `1.3121` | 0 |
| `capsules` | 542 | 60 | 100 | **702** | `1500 × 1000` (all) | `1.5000` | 0 |
| **Total audited** | **1,446** | **160** | **200** | **1,806** | — | — | **0** |

---

## 3. Split Method

- The official VisA **test set** (`100` good + `100` defective for `pcb1`; `60` good + `100` defective for `capsules`) was **kept untouched and sealed** until Phase 3.
- Each product's official good training images were split **80% / 20%** into **train** (used to build the memory bank of normal patches) and **val** (validation — used *only* to pick the rejection threshold). No defective image ever enters train or val.
- We repeated this split with **3 random seeds** (`0, 1, 2`) to measure how sensitive the results are to which good images land in train vs. val:
  - **`pcb1`:** `723` train / `181` val / `200` test per seed.
  - **`capsules`:** `434` train / `108` val / `160` test per seed.
- Every split is saved as an immutable **LF-line-ending** CSV file in `splits/` (enforced across Windows and Linux via `.gitattributes`) with the canonical Git/LF SHA-256 hashes below:

| Split CSV | SHA-256 (canonical LF / Git blob) |
|---|---|
| `splits/capsules_seed0.csv` | `c263d41f2706df0395f6acb754a91bef825ea501480c4ae985fe8a9590e39a69` |
| `splits/capsules_seed1.csv` | `cddfe7d6f3f6ba078d957a8ef1f8c5e8c803db3578de656e43f71e3ac4f208de` |
| `splits/capsules_seed2.csv` | `07860db9e30f49c4426454681351d373f2d74bfca0b267418fd2125450bfe8db` |
| `splits/pcb1_seed0.csv` | `bfa1010790a82328757612f11e18c0f8983e763f342bfce59f3380730af55eb5` |
| `splits/pcb1_seed1.csv` | `d25234b414a2ecb804961fe95fdeae38189dc95fd430afb02c1229c67ef2a220` |
| `splits/pcb1_seed2.csv` | `6db61310e8a444a734a85784309305767eeb29afca8db4ed919007c5694b3748` |

---

## 4. Duplicate Audit & Confounder Check

A **duplicate audit** checks whether identical or nearly identical photos leaked between train/val and test (which would artificially inflate scores). All **1,806 images** were audited on `seed 0` (`outputs/phase_1/duplicate_report.json`):

| Check | Count | Notes |
|---|---:|---|
| Exact file-byte SHA-256 pairs | **0** | No byte-identical files |
| Exact decoded-pixel SHA-256 pairs | **0** | No pixel-identical RGB images |
| **pHash** (perceptual hash, Hamming ≤ 8) candidates | `230,667` | Coarse visual-fingerprint candidates |
| DINOv2 embedding NN candidates (top-10 per image) | `14,030` | Neural-similarity candidates |
| Merged candidate pairs checked by pixel MAE | `238,849` | Pixel **MAE** (mean absolute error, `0–255` scale) ≤ `2.0` required to flag |
| Verified near-duplicates (MAE ≤ `2.0`) | **0** | Cross-split: `0`; within-test: `0` |
| D04 removals from train/val | **0** | Official splits kept unchanged |

**Visual contact-sheet inspection & alignment caveat:** The 12 generated contact sheets (`20.8 MB` total) were inspected visually during Phase 1 and confirmed that candidates were visually similar parts shot from the same camera rig — not duplicate photographs. *(Note: the raw contact-sheet PNGs are excluded from Git by `.gitignore` under repo-size rule `D16` and remain archived in the local `phase_1_outputs.zip`.)* The closest `pcb1` pair (`0187.JPG` / `0188.JPG`) had pixel MAE `4.63` (above the `2.0` threshold), and the closest `capsules` pairs had pixel MAE `≥ 26.67`. **Important limitation:** Stage-3 pixel verification (`256×256` MAE ≤ `2.0`) performed **no spatial alignment** (no shift/rotation registration), so shifted or rotated near-duplicate copies could be missed.

A **confounder check** checks for accidental shortcuts that separate good from defective images (for example, different image sizes or bright vs. dark cameras) (`outputs/phase_1/confounder_check.json`):

| Product | Feature | Good mean (std) | Defective mean (std) | Diff (defective − good) |
|---|---|---:|---:|---:|
| `pcb1` | Width / Height / Aspect | `1404 / 1070 / 1.3121` | `1404 / 1070 / 1.3121` | **`0.0`** |
| `pcb1` | Mean brightness (`0–255`) | `128.86` (`2.82`) | `130.98` (`5.69`) | **`+2.12`** |
| `pcb1` | Border brightness (`0–255`) | `119.72` (`3.93`) | `121.92` (`7.44`) | `+2.20` |
| `capsules` | Width / Height / Aspect | `1500 / 1000 / 1.5000` | `1500 / 1000 / 1.5000` | **`0.0`** |
| `capsules` | Mean brightness (`0–255`) | `122.45` (`4.35`) | `120.24` (`5.04`) | **`−2.21`** |
| `capsules` | Border brightness (`0–255`) | `144.32` (`4.81`) | `142.48` (`5.76`) | `−1.84` |

No resolution shortcut exists (`0.0` difference). Brightness shifts are small (`~2/255`), though defective images show wider brightness spread (especially `pcb1` std `5.69` vs `2.82` for good).

![Confounder Check Plots](../outputs/phase_1/confounder_plots.png)

---

## 5. Method & Design Rationale

We use a transparent, **PatchCore-style patch nearest-neighbour** detector in pure PyTorch with no model training required:

1. **Backbone (feature extractor):** Frozen `timm` **`vit_small_patch14_dinov2.lvd142m`** (Apache 2.0 licence; **DINOv2** is a self-supervised Vision Transformer pretrained without labels). Frozen means its weights never change. Each `14 × 14` pixel square (**patch**) becomes a `384`-number vector (**embedding**) describing its local texture and shape.
2. **Preprocessing (identical for train, val, and test):** Keep original aspect ratio, resize shorter side to **`672 px`**, round both sides to multiples of `14`, apply ImageNet normalisation, **no centre-crop** (so edge defects are never cut off).
   - `pcb1` patch grid: **`48 × 63` = `3,024` patches/image** (`2,733,696` total good patches cached).
   - `capsules` patch grid: **`48 × 72` = `3,456` patches/image** (`1,873,152` total good patches cached).
3. **Memory bank & coreset:** All embeddings are **L2-normalised** (scaled to unit length so Euclidean distance matches angle/cosine difference). Cached in **`float16`** (half precision, to fit comfortably on a free T4 GPU and in RAM) and cast to **`float32`** before distance computation. Up to `256` random patches per train image are reduced via **greedy k-center coreset** selection (picks diverse normal patches that cover the widest spread) to **`20,000` vectors** of shape `(20000, 384)` per product/seed (`81.22 MB` total across all 6 banks; peak Phase 2 VRAM `920.47 MB`, elapsed `286.01 s`).
4. **Anomaly scoring:** For any test image, compute each patch's Euclidean distance to its single closest normal patch in the memory bank. The **image anomaly score** is the **mean of the top 1%** highest patch distances (`~31` patches for `pcb1`, `~35` patches for `capsules`). Higher score = more anomalous.

---

## 6. Threshold Rule & Config Lock

To decide "reject" vs. "pass" with **zero test leakage**, we used a distribution-free **conformal-style quantile** rule on each product/seed's *normal validation images only*:

- Target false-reject rate (FPR): **`5%`**.
- Sort the `n` validation-good scores from smallest to largest and pick the `k`-th smallest with **`k = ceil((n + 1) × 0.95)`**. Reject if `score > threshold`.
- Secondary targets (`1%` and `10%`) were logged for reference; Phase 2 emitted an explicit **reliability warning** on `capsules` that `1%` FPR at `n = 108` is noisy (only `~1–2` images in the upper tail, `k = 108` equals the single highest validation image).
- Before Phase 3 unsealed the test set, all settings and thresholds were frozen in `config_locked.yaml` with SHA-256:
  `29923e2d9c0fe95ab63d5dade8e30a98fc88e31940dbbd30ec221bef0d2fae49`

| Product | Seed | `n` (val good) | `k` (5% FPR) | Primary threshold (5% FPR) | Secondary 1% FPR (`k=n`) | Secondary 10% FPR |
|---|---:|---:|---:|---:|---:|---:|
| `pcb1` | 0 | 181 | 173 | **`0.4625`** | `0.5644` | `0.4406` |
| `pcb1` | 1 | 181 | 173 | **`0.4445`** | `0.5863` | `0.4345` |
| `pcb1` | 2 | 181 | 173 | **`0.4328`** | `0.5851` | `0.4224` |
| `capsules` | 0 | 108 | 104 | **`0.5386`** | `0.6025` *(noisy)* | `0.4960` |
| `capsules` | 1 | 108 | 104 | **`0.5012`** | `0.5242` *(noisy)* | `0.4890` |
| `capsules` | 2 | 108 | 104 | **`0.5020`** | `0.6090` *(noisy)* | `0.4833` |

![Validation-Good Score Histograms and Thresholds](../outputs/phase_2/val_histograms.png)

---

## 7. Honest Test Results (Phase 3)

Independent recomputation (`src/verify_metrics.py` → `outputs/phase_3/verification.json`) confirmed **`all_matched: true`** across all 6 product/seed groups (tolerance `1e-9`). No sanity alarms fired (`outputs/phase_3/run_stats.json`).

**How to read the two uncertainty ranges:**

- **Seed spread** (`std`, `[min, max]` across seeds `0, 1, 2`) measures how much the result changes when *different normal images* happen to land in train vs. validation (and therefore shift the threshold).
- **Bootstrap 95% CI** (`10,000` random resamples of the test images) measures uncertainty from having a *small test set* for a fixed model and threshold. On **`capsules`**, there are only **`60` good test images**, so **every single false reject shifts the false-reject rate by `1/60 ≈ 1.7` percentage points (pp)**.

### `pcb1` — 100 good + 100 defective test images per seed

| Seed | Threshold | AUROC (95% CI) | TP | FP | TN | FN | Missed defects | False rejects |
|---:|---:|---|---:|---:|---:|---:|---|---|
| 0 | `0.4625` | `0.9683` (`0.9441–0.9866`) | 85 | 6 | 94 | 15 | `15/100` (`15.0%`, CI `8%–22%`) | `6/100` (`6.0%`, CI `2%–11%`) |
| 1 | `0.4445` | `0.9740` (`0.9527–0.9904`) | 92 | 10 | 90 | 8 | `8/100` (`8.0%`, CI `3%–14%`) | `10/100` (`10.0%`, CI `5%–16%`) |
| 2 | `0.4328` | `0.9692` (`0.9465–0.9872`) | 97 | 18 | 82 | 3 | `3/100` (`3.0%`, CI `0%–7%`) | `18/100` (`18.0%`, CI `11%–26%`) |
| **Mean ± std** | — | **`0.9705 ± 0.0031`** | — | — | — | — | **`8.7% ± 6.0%`** | **`11.3% ± 6.1%`** |
| **[Min, Max]** | `[0.4328, 0.4625]` | `[0.9683, 0.9740]` | — | — | — | — | `[3.0%, 15.0%]` | `[6.0%, 18.0%]` |

### `capsules` — 60 good + 100 defective test images per seed

| Seed | Threshold | AUROC (95% CI) | TP | FP | TN | FN | Missed defects | False rejects |
|---:|---:|---|---:|---:|---:|---:|---|---|
| 0 | `0.5386` | `0.9848` (`0.9643–0.9975`) | 62 | 1 | 59 | 38 | `38/100` (`38.0%`, CI `29%–47%`) | `1/60` (`1.7%`, CI `0.0%–5.0%`) |
| 1 | `0.5012` | `0.9827` (`0.9588–0.9983`) | 88 | 2 | 58 | 12 | `12/100` (`12.0%`, CI `6%–19%`) | `2/60` (`3.3%`, CI `0.0%–8.3%`) |
| 2 | `0.5020` | `0.9790` (`0.9553–0.9958`) | 85 | 3 | 57 | 15 | `15/100` (`15.0%`, CI `8%–22%`) | `3/60` (`5.0%`, CI `0.0%–11.7%`) |
| **Mean ± std** | — | **`0.9822 ± 0.0029`** | — | — | — | — | **`21.7% ± 14.2%`** | **`3.3% ± 1.7%`** |
| **[Min, Max]** | `[0.5012, 0.5386]` | `[0.9790, 0.9848]` | — | — | — | — | `[12.0%, 38.0%]` | `[1.7%, 5.0%]` |

**Missed defects by official defect type, product, and seed** (`outputs/followup_assets/missed_by_defect_type.csv`, joined from `pcb1/image_anno.csv`, `capsules/image_anno.csv`, and `outputs/phase_3/per_image_scores.csv`):

> *Multi-label note:* Some defective images carry more than one defect label (e.g., `capsules/039.JPG` is `bubble,discolor`). Each defect type counts every image carrying that label, so totals per product sum above `100`.

| Product | Official defect type | Seed 0 missed / total (%) | Seed 1 missed / total (%) | Seed 2 missed / total (%) |
|---|---|---:|---:|---:|
| `pcb1` | `scratch` | `0/21` (`0.0%`) | `0/21` (`0.0%`) | `0/21` (`0.0%`) |
| `pcb1` | `bent` | `1/15` (`6.7%`) | `0/15` (`0.0%`) | `0/15` (`0.0%`) |
| `pcb1` | `melt` | `10/54` (`18.5%`) | `4/54` (`7.4%`) | `1/54` (`1.9%`) |
| `pcb1` | **`missing`** | **`4/20` (`20.0%`)** | **`4/20` (`20.0%`)** | **`2/20` (`10.0%`)** |
| `capsules` | `leak` | `2/40` (`5.0%`) | `1/40` (`2.5%`) | `2/40` (`5.0%`) |
| `capsules` | `misshape` | `2/28` (`7.1%`) | `1/28` (`3.6%`) | `2/28` (`7.1%`) |
| `capsules` | `scratch` | `12/55` (`21.8%`) | `1/55` (`1.8%`) | `3/55` (`5.5%`) |
| `capsules` | `discolor` | `26/70` (`37.1%`) | `8/70` (`11.4%`) | `10/70` (`14.3%`) |
| `capsules` | **`bubble`** *(all 100 def)* | **`38/100` (`38.0%`)** | **`12/100` (`12.0%`)** | **`15/100` (`15.0%`)** |

*Takeaway & overlap caveat:* On `pcb1`, **`missing`** is consistently the hardest single defect type (`10%–20%` missed across seeds) and **`scratch`** is `0/21` (`0.0%`) missed on every seed. On **`capsules`**, **every single defective image carries `bubble` (`100/100`) and labels overlap heavily** — **zero** `leak`-only or `misshape`-only images exist (every `leak`/`misshape` image carries `4` or `5` simultaneous defects). Therefore per-type `capsules` rates are **not independent** and do **not** prove which individual defect caused detection or missed detection.

**Exact label-combination breakdown (missed / total per seed)** (`outputs/followup_assets/missed_by_exact_combo.csv`):

> *Small-group caveat:* Many exact label combinations have small sample sizes (e.g., `n = 1` on `pcb1` multi-label combos, `n = 12–15` on `capsules`), so individual combo percentages are noisy and limit strong conclusions.

| Product | Exact label combination | Total (`n`) | Seed 0 | Seed 1 | Seed 2 |
|---|---|---:|---:|---:|---:|
| `capsules` | `bubble` | 30 | `12/30` | `4/30` | `5/30` |
| `capsules` | `bubble+discolor` | 15 | `14/15` | `7/15` | `7/15` |
| `capsules` | `bubble+discolor+scratch` | 15 | `10/15` | `0/15` | `1/15` |
| `capsules` | `bubble+discolor+leak+scratch` | 12 | `0/12` | `0/12` | `0/12` |
| `capsules` | `bubble+discolor+leak+misshape+scratch` | 28 | `2/28` | `1/28` | `2/28` |
| `pcb1` | `bent` | 14 | `1/14` | `0/14` | `0/14` |
| `pcb1` | `bent+melt` | 1 | `0/1` | `0/1` | `0/1` |
| `pcb1` | `melt` | 46 | `10/46` | `4/46` | `1/46` |
| `pcb1` | `melt+missing` | 1 | `0/1` | `0/1` | `0/1` |
| `pcb1` | `melt+missing+scratch` | 1 | `0/1` | `0/1` | `0/1` |
| `pcb1` | `melt+scratch` | 5 | `0/5` | `0/5` | `0/5` |
| `pcb1` | `missing` | 17 | `4/17` | `4/17` | `2/17` |
| `pcb1` | `missing+scratch` | 1 | `0/1` | `0/1` | `0/1` |
| `pcb1` | `scratch` | 14 | `0/14` | `0/14` | `0/14` |

**Measured inference speed (single NVIDIA Tesla T4, `outputs/phase_3/run_stats.json`):**

- **`pcb1`:** **`109.54 ms/image`** (`78.70 ms` feature extraction + `30.85 ms` nearest-neighbour scoring) ≈ **`9.1 images/sec`**.
- **`capsules`:** **`119.95 ms/image`** (`85.89 ms` feature extraction + `34.06 ms` nearest-neighbour scoring) ≈ **`8.3 images/sec`**.
- Phase 3 total runtime: `86.37 s` (peak VRAM `920.47 MB`, peak RSS `4,736.84 MB`).

![ROC Curves](../outputs/phase_3/roc_curves.png)
![Score Histograms](../outputs/phase_3/score_histograms.png)
![Confusion Matrices](../outputs/phase_3/confusion_matrices.png)

**Sample Phase 3 anomaly heatmaps (seed 0):**

- `pcb1`: [defective highest](../outputs/phase_3/heatmaps/pcb1_seed0_defective_highest_1.png) · [defective median](../outputs/phase_3/heatmaps/pcb1_seed0_defective_median_1.png) · [good highest](../outputs/phase_3/heatmaps/pcb1_seed0_good_highest_1.png) · [good lowest](../outputs/phase_3/heatmaps/pcb1_seed0_good_lowest_1.png)
- `capsules`: [defective highest](../outputs/phase_3/heatmaps/capsules_seed0_defective_highest_1.png) · [defective median](../outputs/phase_3/heatmaps/capsules_seed0_defective_median_1.png) · [good highest](../outputs/phase_3/heatmaps/capsules_seed0_good_highest_1.png) · [good lowest](../outputs/phase_3/heatmaps/capsules_seed0_good_lowest_1.png)

---

## 8. Robustness & Score Shifts (Phase 4)

In Phase 4 (`outputs/phase_4/robustness_summary.csv`, elapsed `638.2 s`, peak VRAM `1,067.57 MB`), the memory bank and threshold stayed **locked** while test images were perturbed before preprocessing (brightness factors `0.5, 0.7, 1.3, 1.5`; Gaussian blur `σ = 1.0, 2.0, 4.0`).

The flag **`AUROC_HOLDS_THR_FAILS`** fires whenever **AUROC ≥ `0.90`** (ranking still works) **and** at least one seed has **missed-defect rate > `25%` or false-reject rate > `25%`** (the fixed cutoff fails because all scores shifted up or down).

| Product | Condition | AUROC (mean ± std) | Missed defects (mean ± std) | False rejects (mean ± std) | Good score mean | Defective score mean | `AUROC_HOLDS_THR_FAILS` |
|---|---|---:|---:|---:|---:|---:|:---:|
| `pcb1` | `clean` | `0.9705 ± 0.0031` | `8.7% ± 6.0%` | `11.3% ± 6.1%` | `0.4072` | `0.5616` | No |
| `pcb1` | `brightness_0.5` | `0.9687 ± 0.0048` | `7.7% ± 6.7%` | `13.0% ± 7.2%` | `0.4111` | `0.5627` | No |
| `pcb1` | `brightness_0.7` | `0.9717 ± 0.0029` | `7.3% ± 6.8%` | `11.3% ± 5.5%` | `0.4082` | `0.5626` | No |
| `pcb1` | `brightness_1.3` | **`0.9441 ± 0.0021`** | `1.3% ± 2.3%` | **`49.7% ± 19.5%`** | `0.4476` | `0.5718` | **YES** |
| `pcb1` | `brightness_1.5` | `0.8218 ± 0.0206` | `0.0% ± 0.0%` | **`97.0% ± 3.5%`** | `0.5074` | `0.5832` | No *(AUROC < 0.90)* |
| `pcb1` | `blur_1.0` | `0.9674 ± 0.0034` | `7.7% ± 5.7%` | `14.3% ± 6.1%` | `0.4141` | `0.5627` | No |
| `pcb1` | `blur_2.0` | **`0.9323 ± 0.0018`** | `0.0% ± 0.0%` | **`93.0% ± 7.0%`** | `0.5007` | `0.6202` | **YES** |
| `pcb1` | `blur_4.0` | **`0.9071 ± 0.0157`** | `0.0% ± 0.0%` | **`100.0% ± 0.0%`** | `0.5569` | `0.6463` | **YES** |
| `capsules` | `clean` | `0.9822 ± 0.0029` | `21.7% ± 14.2%` | `3.3% ± 1.7%` | `0.4610` | `0.6088` | **YES** *(seed 0 FN 38%)* |
| `capsules` | `brightness_0.5` | `0.9808 ± 0.0046` | `21.0% ± 15.6%` | `3.3% ± 1.7%` | `0.4618` | `0.6093` | **YES** *(seed 0 FN)* |
| `capsules` | `brightness_0.7` | `0.9808 ± 0.0048` | `21.3% ± 14.5%` | `3.3% ± 1.7%` | `0.4613` | `0.6090` | **YES** *(seed 0 FN)* |
| `capsules` | `brightness_1.3` | `0.9755 ± 0.0030` | `21.3% ± 14.5%` | `3.9% ± 1.9%` | `0.4630` | `0.6078` | **YES** *(seed 0 FN)* |
| `capsules` | `brightness_1.5` | `0.9791 ± 0.0016` | `22.3% ± 16.2%` | `2.8% ± 1.0%` | `0.4672` | `0.6075` | **YES** *(seed 0 FN)* |
| `capsules` | `blur_1.0` | `0.9799 ± 0.0065` | `19.0% ± 15.7%` | `4.4% ± 2.5%` | `0.4639` | `0.6121` | **YES** *(seed 0 FN)* |
| `capsules` | `blur_2.0` | `0.9784 ± 0.0038` | `17.3% ± 17.1%` | `5.6% ± 3.5%` | `0.4699` | `0.6166` | **YES** *(seed 0 FN)* |
| `capsules` | `blur_4.0` | **`0.9364 ± 0.0049`** | `1.0% ± 1.7%` | **`80.0% ± 34.6%`** | `0.5416` | `0.6605` | **YES** |

**Key takeaway:** Dimming (`0.5×, 0.7×`) barely moves scores, and `capsules` resists brightness up to `1.5×`. However, **bright glare on `pcb1`** (`1.3×`, `1.5×`) and **defocus (`σ ≥ 2.0`) on both products** shift good images above the locked threshold — causing near-total false-reject storms even while AUROC stays above `0.90`.

![Perturbation Examples](../outputs/phase_4/perturbation_examples.png)
![Score Shift Plots](../outputs/phase_4/score_shift_plots.png)

---

## 9. Eight Visually Inspected Failure Cases

Following pre-locked rule `D14`, we selected the farthest error (`|score − threshold|`) from each of the 8 `(product, FN/FP, clean/perturbed)` buckets (`1,894` total errors across all conditions; zero empty buckets; `outputs/phase_4/failure_cases.json`).

> **Note on mask display & `896 px` diagnostic:** VisA's ground-truth PNG masks store raw `0`/`1` integers (not `0`/`255`), so the archived Phase 4 mask panels appear nearly black visually even though all `>0` pixel/patch counts below are exact. Below we also embed the **binarized white (`255`) masks** exported from Kaggle (`outputs/followup_assets/binarized_masks_grid.png`). All untested causes below are explicitly marked as **hypotheses**. The `896 px` post-hoc diagnostic is **inconclusive** because it is confounded: `896 px` query patches were compared against a **`672 px`-trained** memory bank, and **good images' scores also rose** (`+0.0306` to `+0.0354` on Cases #3, #4, #8).

![Binarized Ground-Truth Masks](../outputs/followup_assets/binarized_masks_grid.png)

| # | Product / Seed / Condition / Type | Image | Score vs. Thr (Margin) | Defect px / patches | Hottest in mask? | `896 px` post-hoc (Δ) — **inconclusive** |
|---:|---|---|---|---|---:|---|
| 1 | `capsules` / s0 / `clean` / **FN** | `039.JPG` | `0.4767` vs `0.5386` (`−0.0620`) | `209 px` / `2` | `False` | `0.5044` (`+0.0278`, inconclusive, still FN) |
| 2 | `capsules` / s0 / `brightness_1.5` / **FN** | `039.JPG` | `0.4659` vs `0.5386` (`−0.0728`) | `209 px` / `2` | **`True`** | `0.5063` (`+0.0405`, inconclusive, still FN) |
| 3 | `capsules` / s1 / `clean` / **FP** | `024.JPG` | `0.5635` vs `0.5012` (`+0.0622`) | — | — | `0.5988` (`+0.0354`, inconclusive, still FP) |
| 4 | `capsules` / s2 / `blur_4.0` / **FP** | `286.JPG` | `0.6551` vs `0.5020` (`+0.1531`) | — | — | `0.6857` (`+0.0306`, inconclusive, still FP) |
| 5 | `pcb1` / s0 / `clean` / **FN** | `057.JPG` | `0.4334` vs `0.4625` (`−0.0291`) | `3,573 px` / `21` | `False` | `0.4531` (`+0.0197`, inconclusive, still FN) |
| 6 | `pcb1` / s0 / `blur_1.0` / **FN** | `048.JPG` | `0.4295` vs `0.4625` (`−0.0330`) | `1,631 px` / `10` | `False` | `0.4503` (`+0.0208`, inconclusive, still FN) |
| 7 | `pcb1` / s1 / `clean` / **FP** | `0694.JPG` | `0.5753` vs `0.4445` (`+0.1308`) | — | — | `0.5513` (`−0.0240`, inconclusive, still FP) |
| 8 | `pcb1` / s1 / `blur_4.0` / **FP** | `0168.JPG` | `0.6571` vs `0.4445` (`+0.2126`) | — | — | `0.6906` (`+0.0335`, inconclusive, still FP) |

- **#1 — `capsules` seed 0 `clean` FN (`039.JPG`, official label: `bubble,discolor`):** Tiny `209 px` (`2 patches`, `0.0139%` of image) speck on the upper-left capsule (`max = 0.684`, from heatmap PNG; small warm spots also appear on a lower capsule and the upper-right cloth edge). *Hypothesis:* top-1% averaging dilutes 2 defect patches across `~35` patches (`top_frac_overlap = 0.0571`), combined with seed 0's high threshold (`0.5386`). The `896 px` post-hoc check moved the score `+0.0278` to `0.5044` (**inconclusive** — confounded by cross-resolution mismatch, still below `0.5386`).
  ![Failure Case 1](../outputs/phase_4/failure_cases/01_capsules_seed0_clean_FN.png)
- **#2 — `capsules` seed 0 `brightness_1.5` FN (`039.JPG`, official label: `bubble,discolor`):** Same tiny `209 px` (`2 patches`) defect. With `mode="F"` mask preservation, `hottest_patch_in_mask = True` (the hottest patch sits on the upper-left capsule defect, `max = 0.662`, from heatmap PNG). *Hypothesis:* top-1% averaging still dilutes the peak (`top_frac_overlap = 0.0286`). The `896 px` check moved it `+0.0405` to `0.5063` (**inconclusive**, still missed).
  ![Failure Case 2](../outputs/phase_4/failure_cases/02_capsules_seed0_brightness_1.5_FN.png)
- **#3 — `capsules` seed 1 `clean` FP (`024.JPG`):** Normal capsules. The heatmap shows diffuse warm red/orange patches along both the left and right cloth borders plus small spots on several capsules (`max = 0.592`, from heatmap PNG). *Hypothesis:* background cloth texture/lighting variance combined with seed 1's lower threshold (`0.5012`) pushed the image over the cutoff. `896 px` also rose (`+0.0354` → `0.5988`, **inconclusive**).
  ![Failure Case 3](../outputs/phase_4/failure_cases/03_capsules_seed1_clean_FP.png)
- **#4 — `capsules` seed 2 `blur_4.0` FP (`286.JPG`):** Heavy Gaussian blur (`σ = 4.0`). The heatmap shows a **large bright red hotspot on the far-left background cloth edge** (`max = 0.775`, from heatmap PNG), while the blurred capsules themselves stay mostly cool green/blue. *Hypothesis:* blur-induced out-of-distribution smooth gradients near the frame edge triggered the spike. `896 px` also rose (`+0.0306` → `0.6857`, **inconclusive**).
  ![Failure Case 4](../outputs/phase_4/failure_cases/04_capsules_seed2_blur_4.0_FP.png)
- **#5 — `pcb1` seed 0 `clean` FN (`057.JPG`, official label: `missing`):** **2 of 4 header pins are missing** (`3,573 px`, `21 patches`). The hottest red dot sits on the grey cloth just to the right of the 2 remaining pins (outside the thin pin mask, `max = 0.574`, from heatmap PNG), with mild warming along the top PCB edge. *Hypothesis:* because empty cloth behind missing pins resembles normal background patches, patch nearest-neighbour matching may be blind to *structural absence*. `896 px` still missed it (`0.4531`, **inconclusive**).
  ![Failure Case 5](../outputs/phase_4/failure_cases/05_pcb1_seed0_clean_FN.png)
- **#6 — `pcb1` seed 0 `blur_1.0` FN (`048.JPG`, official label: `missing`):** **1 of 4 header pins is missing** (`1,631 px`, `10 patches`, `top_frac_overlap = 0.0`). **Important:** **`048.JPG` was also missed on the `clean` image** (`seed 0`: score `0.4341` vs. threshold `0.4625`; `seed 1`: `0.4386` vs. `0.4445`; caught on `seed 2`: `0.4386` vs. `0.4328`), so **blur did not cause this miss**. Warm orange/red hotspots appear along the **top border edge of the blue PCB** and bottom-left PCB corner rather than the missing pin (`max = 0.544`, from heatmap PNG). *Hypothesis:* same structural-absence blind spot as #5. `896 px` still missed it (`0.4503`, **inconclusive**).
  ![Failure Case 6](../outputs/phase_4/failure_cases/06_pcb1_seed0_blur_1.0_FN.png)
- **#7 — `pcb1` seed 1 `clean` FP (`0694.JPG`):** Healthy PCB with a sharp bright crimson-red hotspot directly on a **curved black thread/wire debris** resting on the grey cloth beside the GND pin (`max = 0.753`, from heatmap PNG); the rest of the PCB stays cool blue/purple. Visually consistent with a foreign-object background anomaly rather than a defective PCB.
  ![Failure Case 7](../outputs/phase_4/failure_cases/07_pcb1_seed1_clean_FP.png)
- **#8 — `pcb1` seed 1 `blur_4.0` FP (`0168.JPG`):** Heavy blur (`σ = 4.0`). The heatmap shows **two distinct hotspot regions**: (a) a **large crimson-red background hotspot at the far-left cloth edge** (`xy ≈ [2, 27]` in `failure_cases.json`, `max = 0.698` from heatmap PNG), and (b) warm orange/red hotspots across the blurred silkscreen text (`Vcc/Trig/Echo/Gnd` / `HC-SR04`) and PCB face. The board is also photographed inverted relative to #5–#7 (*hypothesis:* blur-induced OOD smoothing on both the left cloth border and blurred text — possibly compounded by orientation — drives the `+0.2126` margin). `896 px` also rose (`+0.0335` → `0.6906`, **inconclusive**).
  ![Failure Case 8](../outputs/phase_4/failure_cases/08_pcb1_seed1_blur_4.0_FP.png)

---

## 10. Factory-Line Verdict (per Product)

### Plain-English error rates (clean images, mean and seed range)

| Product | Verdict | False rejects per **1,000 good parts** | Missed defects per **100 defective parts** |
|---|---|---:|---:|
| **`pcb1`** | **Only as a supervised trial** *(shadow mode / human re-check, with lighting, focus & pin-count guards)* | **113** (range `60–180`) | **8.7** (range `3–15`) |
| **`capsules`** | **No for unattended deployment today** *(supervised trial only after recalibrating threshold on a larger normal val set)* | **33** (range `17–50`) | **21.7** (range `12–38`) |

### Cost Assumption & Sensitivity Check (`DECISIONS.md` D17)

Because no factory SLA was preset, we state an explicit **baseline cost assumption**:

- **Defect prevalence:** `1%` (`990` good parts and `10` defective parts per `1,000` inspected).
- **Unit cost:** 1 false reject (manual re-check / scrap) = `1` cost unit (`C_FR = 1`).
- **Baseline ratio:** 1 missed defect costs **`20×`** a false reject (`C_missed : C_FR = 20 : 1`, an **illustrative assumption** — no factory cost sheet was provided).
- **Sensitivity ratios:** `5 : 1` (low-cost internal sorting) and `100 : 1` (safety-critical).

Formula per `1,000` inspected parts: `Expected cost = (990 × FRR × 1) + (10 × MDR × R)` (where `FRR` = mean false-reject rate, `MDR` = mean missed-defect rate, `R = C_missed / C_FR`). For comparison, **"no detector / pass everything"** costs `10 × R`.

| Product | Ratio (`C_missed : C_FR`) | Expected false rejects / 1k | Expected missed defects / 1k | Detector cost / 1k | "Pass all" cost / 1k | Operational implication |
|---|---:|---:|---:|---:|---:|---|
| `pcb1` | `5 : 1` | `112.2` | `0.87` | **`116.5`** | `50.0` | **Worse than passing all** — false-reject noise (`11.3%`) overwhelms cheap defects. |
| `pcb1` | **`20 : 1`** *(baseline)* | `112.2` | `0.87` | **`129.5`** | `200.0` | Saves vs. passing all, **but** missing missing-pin boards requires a separate pin check + human review. |
| `pcb1` | `100 : 1` | `112.2` | `0.87` | **`198.9`** | `1,000.0` | Large cost savings vs. passing all, **still** needs human re-check because up to `15/100` defects slip through. |
| `capsules` | `5 : 1` | `33.0` | `2.17` | **`43.8`** | `50.0` | Barely breaks even vs. passing all; not worth deploying unattended. |
| `capsules` | **`20 : 1`** *(baseline)* | `33.0` | `2.17` | **`76.3`** | `200.0` | Looks cheaper on average, **but** seed 0 misses `38/100` defects — unacceptable without threshold recalibration. |
| `capsules` | `100 : 1` | `33.0` | `2.17` | **`249.7`** | `1,000.0` | Unacceptable unattended: `2.17` escaped defects per `1,000` (up to `3.8` on seed 0) is too risky. |

**Practical deployment constraints:**

- **Speed:** `109.5 ms/image` (`pcb1`, ~`9.1 img/s`) and `120.0 ms/image` (`capsules`, ~`8.3 img/s`) on a single Tesla T4 — sufficient for moderate conveyor lines, tight for high-speed pharma lines without batching or distillation.
- **Lab vs. factory camera:** VisA uses controlled studio lighting and a clean cloth background. Real factories have dust, scratches, conveyor vibration, and lens drift.
- **Mandatory guardrails before any pilot:** locked LED lighting (prevent `1.3×+` glare on `pcb1`), continuous focus/blur monitoring (block `σ ≥ 2.0`), clean fixture background (prevent black-thread false alarms), larger normal validation set for threshold stability, and human review of flagged parts during shadow mode.

---

## 11. Prioritised Day-by-Day 2-Week Plan (Days 1–14)

> **Rule:** Never tune models or thresholds on the current VisA test set. Collect a **fresh held-out test set** before declaring any improvement real.

| Days | Priority & Action | Specific Observed Failure Addressed |
|---|---|---|
| **Days 1–2** | **Collect more normal images & build a larger validation split** (`≥ 500` good images per product) + lock a *brand-new* held-out test set. | Eliminates the `12%–38%` seed-0 threshold swing on `capsules` (`n = 108` val) and `6%–18%` FR swing on `pcb1`. |
| **Days 3–4** | **Add an automated camera-health gate** (frame brightness check + Laplacian sharpness/blur check) that stops scoring and alerts an operator when out of spec. | Prevents `pcb1` `brightness_1.3` (`49.7%` FR) and `blur_2.0`/`4.0` (`80%–100%` FR) false-reject storms. |
| **Days 5–6** | **Implement a lightweight pin-presence / structural check for `pcb1`** (template alignment or simple ROI edge/intensity count over the 4 header-pin positions). | Fixes the blind spot in Failure Cases #5 (`057.JPG`, 2 missing pins) and #6 (`048.JPG`, 1 missing pin). |
| **Days 7–8** | **Test region-based / top-`k` scoring** (e.g., max-patch or top-`5` patches instead of top-`1%` mean) **on the new validation set only**, comparing against `top-1%` baseline. | Targets tiny `2-patch` `capsules` defects (#1 & #2, `039.JPG`) where `hottest_patch_in_mask = True` was diluted by `~35` patches. |
| **Days 9–10** | **Add background masking / orientation normalisation** (segment the part from the cloth background, standardise PCB rotation to 0°). | Reduces background-cloth false alarms (#3 `024.JPG`), foreign debris beside pins (#7 `0694.JPG`), and inverted boards (#8 `0168.JPG`). |
| **Days 11–12** | **Benchmark a second backbone (optional `D06` WideResNet-50-2) and/or multi-scale features** strictly on the validation set. | Tests whether CNN local features complement DINOv2 on tiny specks and missing solder/pins. |
| **Days 13–14** | **Run a single locked shadow-mode evaluation** on the fresh held-out test set + record latency, cost curve, and operator re-check workload. | Gives a genuine go/no-go decision without contaminating the benchmark. |

---

## 12. Limitations & How to Reproduce

**Key limitations:**

- Small test sets (`100` good / `100` defective on `pcb1`; `60` good / `100` defective on `capsules` — ~`1.7` pp per good capsule image).
- Both official per-product annotation files (`pcb1/image_anno.csv`, `capsules/image_anno.csv`) and the 3 binarized white ground-truth masks were retrieved via the 0-GPU CPU-only follow-up step (`outputs/followup_assets/`), completing `R1.4` (`1,806` rows matched).
- Near-duplicate pixel verification (`256×256` MAE ≤ `2.0`) performed **no spatial alignment**, so shifted or rotated near-duplicate copies could be missed.
- The `896 px` post-hoc diagnostic is **inconclusive** because query resolution (`896 px`) did not match the memory-bank training resolution (`672 px`), and good-image scores also increased.
- Synthetic brightness/blur perturbations test directional risk, not full real-world optical phenomena (reflections, motion blur, dust, perspective tilt).
- Only one pretrained backbone (`vit_small_patch14_dinov2.lvd142m`) was evaluated; comparison models (`D06`) remain deferred.

**How to reproduce:**

1. Follow the beginner-friendly Kaggle instructions in [README.md](../README.md).
2. Run the four self-contained notebooks in order (each verifies `SMOKE_TEST = True` first, then `False`):
   - `notebooks/01_data_check.ipynb` (Phase 1 — download, SHA-256 verify, splits, duplicate & confounder audit)
   - `notebooks/02_baseline.ipynb` (Phase 2 — DINOv2 feature cache, 20k coreset, val-only thresholds, locks `config_locked.yaml`)
   - `notebooks/03_evaluate.ipynb` (Phase 3 — verifies `config_locked.sha256`, unseals test set, computes metrics/CIs/heatmaps)
   - `notebooks/04_break_it.ipynb` (Phase 4 — brightness/blur shifts, 8 failure cases, `896 px` post-hoc checks)
3. Verify the locked configuration fingerprint against `config_locked.sha256` (`29923e2d9c0fe95ab63d5dade8e30a98fc88e31940dbbd30ec221bef0d2fae49`).
4. Independently recompute Phase 3 metrics from per-image scores using `src/verify_metrics.py`.
