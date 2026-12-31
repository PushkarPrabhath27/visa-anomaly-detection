# Kaggle Guide — Phase 3: Honest Test Evaluation (`03_evaluate.ipynb`)

This step-by-step guide is written for someone who is **new to Kaggle**. Every click is numbered, and every new technical term is explained in plain English the first time it appears.

> **Note about Kaggle's screen:** Websites update their buttons from time to time. If your screen looks different from any step below, take a screenshot and send it back so we can point to the exact button.

---

## 1. What Phase 3 Does (in Plain English)

In Phase 1 we checked the data and created fixed split lists. In Phase 2 we built 6 **memory banks** (saved collections of normal patch features — one per product and seed) and locked our pass/fail thresholds **without ever looking at the test set**.

Now, in **Phase 3**, we unseal the official test set for the very first time and grade our frozen detector honestly.

When you run `notebooks/03_evaluate.ipynb` on Kaggle, it does these steps automatically:

1. **Checks the `config_locked.yaml` fingerprint (SHA-256) first.**
   - Before loading any image, the notebook computes the **SHA-256** (unique digital fingerprint) of the locked settings file `config_locked.yaml` and checks that it matches:
     `29923e2d9c0fe95ab63d5dade8e30a98fc88e31940dbbd30ec221bef0d2fae49` (`29923e2d...ae49`).
   - If even a single character changed, the notebook **stops loudly with an error**. This proves nothing was quietly tweaked before testing.
2. **Loads the 6 saved memory banks from Phase 2.**
   - It reads your completed Phase 2 Kaggle notebook output (`memory_banks/*.npz` — `pcb1` and `capsules`, seeds `0`, `1`, and `2`, each shape `20,000 × 384`) along with the locked thresholds.
   - It **never retrains**, **never rebuilds memory banks**, and **never changes any threshold**.
3. **Unseals the test set and scores every image across all 3 seeds.**
   - **`pcb1`:** `200` test images (`100` good, `100` defective).
   - **`capsules`:** `160` test images (`60` good, `100` defective).
     *(Heads-up: because `capsules` has only `60` good test images, one single good image counts for about `1.7` percentage points of the false-reject rate.)*
   - For every image and seed, it extracts DINOv2 ViT-S/14 patch features using the exact same preprocessing as Phase 2 (no centre-crop, shorter side about `672` px, sides multiples of `14`). Features are cached in compact half-precision (`float16`) just like Phase 2, then upgraded to full precision (`float32`) when computing distances against the memory bank so test scoring matches Phase 2 validation scoring. The image score is the mean of the top `1%` largest patch distances (`score > threshold` → reject).
   - **Never averaged across products:** `pcb1` and `capsules` are always reported separately.
4. **Saves every score, chart, speed measurement, and an independent math check.**
   - **`per_image_scores.csv`:** One row per image, product, and seed with file path, true label, score, threshold, and decision.
   - **Metrics table (with seed spread):** Per product and per seed, plus mean, standard deviation, min, and max across the 3 seeds:
     - **Image AUROC** (how well scores separate good vs. defective images across all possible thresholds; `0.5` = coin flip, `1.0` = perfect separation).
     - **Missed defect rate** (missed defective ÷ all defective test images, shown as both count and percentage).
     - **False reject rate** (wrongly rejected good ÷ all good test images, shown as both count and percentage).
     - **Bootstrap 95% confidence interval (CI):** A range calculated by resampling the test images `10,000` times with replacement and recomputing the metric each time. Think of it as asking: *"If we had a slightly different sample of test photos from the same camera, how much could the score wiggle?"* The **seed spread** measures how sensitive the model is to which good training photos went into the memory bank; the **bootstrap 95% CI** measures uncertainty from having a limited number of test photos.
   - **ROC curve:** A line chart that plots the fraction of real defects caught (true positive rate) against the fraction of good parts wrongly rejected (false positive rate) at every possible threshold. A curve that hugs the top-left corner means strong separation; a diagonal line means guessing.
   - **Score histograms with threshold line:** Bar charts showing the distribution of test scores for good vs. defective images, with a vertical line marking the locked Phase 2 threshold.
   - **Confusion matrix:** A simple `2 × 2` table showing the exact counts of four outcomes: good parts accepted, good parts wrongly rejected, defective parts missed, and defective parts caught.
   - **Sample heatmaps:** Color-coded overlays drawn on top of sample test photos showing where each `14 × 14` pixel patch looked most unusual compared to normal parts. "Hot" (brighter) areas have larger anomaly distances; cooler areas look normal.
   - **Inference speed per image:** Measured time needed to score each image on the Kaggle T4 GPU (`PENDING` until your full run finishes).
   - **`verification.json`:** An independent second script inside the notebook recomputes every single metric from `per_image_scores.csv` from scratch and checks that the numbers match the main run.

---

## 2. Step-by-Step Kaggle Instructions (Numbered Clicks)

### Step A — Import `notebooks/03_evaluate.ipynb`

1. Go to **`https://www.kaggle.com`** and sign in.
2. On the left sidebar, click **Code**.
3. Click **+ New Notebook**.
   - **What you should see:** A blank notebook editor opens.
4. In the top menu bar, click **File** → **Import Notebook**.
5. Upload **`notebooks/03_evaluate.ipynb`** from your project folder (`visa-anomaly-detection/notebooks/03_evaluate.ipynb`).
6. Click **Import**.
   - **What you should see:** Our Phase 3 cells appear, starting with the run-settings cell showing `SMOKE_TEST = True`.
7. *(Optional)* Click the title at the top and rename it to **`visa-phase-3-evaluate`** so it is easy to find later when Phase 4 needs to attach its outputs.

### Step B — Attach Your Completed Phase 2 Notebook Output

> **Why this step matters:** This lets Phase 3 load all 6 saved **`memory_banks/*.npz`** files and locked thresholds directly inside Kaggle — without re-running Phase 2 or uploading large files.

8. Open the **right sidebar** (click the **Session options** / arrow icon on the right edge if collapsed).
9. Click **+ Add Input**.
10. Click the **Your Work** tab, then select **Notebooks** (if shown).
11. Find your completed Phase 2 notebook (**`visa-phase-2-baseline`**) and click the **`+`** button next to it to attach its output.
    - **What you should see:** Your Phase 2 notebook appears under **Input** in the right sidebar.
    - *(If you also saved `visa-raw` from Phase 1, you can attach it too via **+ Add Input → Your Datasets → `visa-raw`**. If you don't attach it, the notebook automatically downloads `VisA_20220922.tar` from Amazon's official S3 link and unpacks only `pcb1` and `capsules`.)*

### Step C — Turn on GPU and Internet

12. Still in the **right sidebar**, under **Settings** → **Accelerator**, choose **`GPU T4 x2`**.
    - We only need one T4 card (`cuda:0`, 16 GB video memory).
13. Under **Settings** → **Internet**, toggle it **On**.
    - **Why?** The notebook needs internet to download the pretrained DINOv2 ViT-S/14 weights (and `VisA_20220922.tar` if `visa-raw` is not attached).

### Step D — Run the Smoke Test First (`SMOKE_TEST = True`)

A **smoke test** runs every cell on a tiny handful of test images (`8` per split, `200` bootstrap resamples) to prove the config hash check, Phase 2 attachment, scoring, charts, and verification all work before running the full evaluation.

14. Confirm the top code cell says:
    ```python
    SMOKE_TEST = True
    ```
15. Click **Run All** at the top of the notebook.
16. Wait for every cell to finish without errors.
    - **Expected duration:** `PENDING (updated after smoke test)`

#### What a successful smoke run looks like

- Every cell finishes with **no red error box**.
- The config lock check prints that `config_locked.yaml` matches `29923e2d...ae49`.
- It confirms the Phase 2 `memory_banks/*.npz` files and thresholds were found and loaded.
- Smoke outputs are written to a **separate `smoke_test/` subfolder** so they can never be confused with real results.
- The last cell writes **`phase_3_smoke_outputs.zip`** (not `phase_3_outputs.zip`).
- `verification.json` reports that the independent math double-check passed.
- **What to send back after the smoke test:** Copy and paste the **full final printed summary** from the last cell (or the **full error traceback** if any cell fails).

### Step E — Run the Full Evaluation (`SMOKE_TEST = False`)

Once the smoke test looks good:

17. In the top code cell, change:
    ```python
    SMOKE_TEST = True
    ```
    to:
    ```python
    SMOKE_TEST = False
    ```
18. Click **Save Version** (top-right corner).
19. Leave version type as **Save & Run All (Commit)**.
20. Optionally enter a short note like `Phase 3 full test evaluation`, then click **Save**.
    - **What you should see:** A status box shows your background run is **Queued** or **Running**. You can safely close your browser tab — Kaggle finishes it in the background.
    - **Expected duration:** `PENDING (updated after smoke test)`
21. When the version shows **Complete** (green checkmark), click **View** (or open the notebook's **Versions** tab → click the completed version) → open the **Output** tab.
22. Click the **Download** icon next to **`phase_3_outputs.zip`**.
23. **Stop the interactive Draft Session** to save your weekly GPU quota: go back to the editor tab, open the right sidebar (or top power icon), click **Stop Session** → confirm **Stop**.

---

## 3. Sanity Alarms (Important Note — Read Before Looking at Scores!)

The notebook automatically checks for two **sanity alarms**:

- **AUROC ≤ `0.60`** (near random guessing)
- **AUROC ≥ `0.999`** (suspiciously near perfect)

These are **not targets or goals**. If either alarm prints a loud warning:

- **Do not celebrate and do not panic.** It means *"stop and audit for a bug or data leakage before trusting the number."*
- For example, an AUROC near `0.5` or below could mean a swapped label or reversed score sign; an AUROC of `0.999+` could mean test images leaked into the memory bank.
- If a sanity alarm fires, send back `phase_3_outputs.zip` as-is — **do not edit or re-tune anything** on Kaggle.

*(Note: `capsules` is expected to be harder than `pcb1` because defects can be small and several capsules appear in varying positions.)*

---

## 4. Common Errors and Fixes

| Error / Problem | Plain-English Cause | How to Fix |
|---|---|---|
| **Phase 2 memory banks not found** (`FileNotFoundError` / missing `memory_banks/*.npz`) | Your completed Phase 2 notebook output is not attached under **Input**. | 1. Open the **right sidebar** → **+ Add Input** → **Your Work** → **Notebooks**.<br>2. Attach your **completed** `visa-phase-2-baseline` version (make sure it is not an empty/failed version or a smoke-only run).<br>3. Re-run from Cell 1. |
| **Config hash mismatch** (`AssertionError` mentioning SHA-256 / `config_locked.yaml`) | The `config_locked.yaml` fingerprint does not match `29923e2d9c0fe95ab63d5dade8e30a98fc88e31940dbbd30ec221bef0d2fae49`. | **Do not edit the hash check.** Check that you attached the correct Phase 2 completed version and imported the latest `notebooks/03_evaluate.ipynb`. Send us the exact printed hash error so we can inspect it. |
| **Download timeout / `timm` or S3 hiccup** | Temporary network glitch while fetching DINOv2 weights or `VisA_20220922.tar`, or **Internet** is toggled **Off**. | 1. Right sidebar → **Settings** → verify **Internet** is **On**.<br>2. Restart session and re-run once.<br>3. If `VisA_20220922.tar` times out repeatedly, attach your `visa-raw` dataset via **+ Add Input → Your Datasets → `visa-raw`**. |
| **Queue wait (`Queued` for a long time)** | Free Kaggle GPUs are busy right now. | Wait a few minutes without closing the **Save & Run All** job — background jobs stay in line automatically. Do **not** start multiple interactive GPU sessions at the same time. |
| **Smoke vs. full confusion** | Accidentally leaving `SMOKE_TEST = True` for **Save & Run All**, or unzipping smoke results into real outputs. | Check the zip filename and `manifest.json`: **smoke** always writes `phase_3_smoke_outputs.zip` (`smoke_test: true`). **Full** always writes `phase_3_outputs.zip` (`smoke_test: false`). Never mix them. |

---

## 5. Exact Files to Send Back and Where to Put Them

1. Place and unzip **`phase_3_outputs.zip`** inside:
   ```text
   visa-anomaly-detection/outputs/phase_3/
   ```
   *(Inside you should see `manifest.json`, `per_image_scores.csv`, metrics tables with spread and 95% bootstrap CIs, `verification.json`, ROC curves, score histograms, confusion matrices, sample heatmaps, and inference timing.)*
2. **Send back:**
   - For the smoke test: the **printed final summary** from the last cell (keep `phase_3_smoke_outputs.zip` separate inside `outputs/phase_3/smoke_test/` if you download it).
   - For the full run: **`phase_3_outputs.zip`** (or the unzipped contents of `outputs/phase_3/`).
3. **IMPORTANT — Keep this Kaggle notebook version saved!**
   - Do **not** delete your completed Phase 3 (or Phase 2) notebook version on Kaggle.
   - **Phase 4 (`04_break_it.ipynb`)** will build directly on your saved Phase 2/Phase 3 Kaggle outputs so nothing needs to be re-uploaded or recomputed.
4. **Do NOT commit or send** raw dataset archives (`VisA_20220922.tar`), raw dataset images, or large memory bank files into Git.

> **Test results status:** All test scores, AUROCs, error counts, confidence intervals, and measured inference times are **`PENDING`** until your completed `phase_3_outputs.zip` is received and verified against `manifest.json` and `verification.json`.
