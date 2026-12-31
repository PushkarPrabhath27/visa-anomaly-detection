# Kaggle Guide — Phase 2: Baseline & Threshold (`02_baseline.ipynb`)

This step-by-step guide is written for someone who is **new to Kaggle**. Every click is numbered, and every new technical term is explained in plain English the first time it appears.

> **Note about Kaggle's screen:** Websites update their buttons from time to time. If your screen looks different from any step below, take a screenshot and send it back so we can point to the exact button.

---

## 1. What Phase 2 Does (in Plain English)

In Phase 1 we checked the data and created fixed split lists. Now, in Phase 2, we build our **baseline defect detector** and pick its **pass/fail threshold** — all *without* ever peeking at the test set.

When you run `notebooks/02_baseline.ipynb` on Kaggle, it does these steps automatically:

1. **Reads ONLY `train` and `val` good images from your fixed Phase 1 splits.**
   - All 6 split files (`splits/*.csv` for `pcb1` and `capsules`, seeds `0`, `1`, and `2`) are **embedded right inside the notebook**. You do **not** need to upload the split CSVs manually.
   - Only **good** training images (`723` `pcb1` / `434` `capsules`) and **good** validation images (`181` `pcb1` / `108` `capsules`) are loaded.
2. **Never touches the test set.**
   - The test images are completely **sealed** in Phase 2. No test image is loaded, scored, or inspected, and no test labels are read.
   - **Why does this matter?** If we chose settings or thresholds after seeing test scores, the test would stop being an honest exam. Keeping it sealed guarantees our Phase 3 grade is fair and trustworthy.
3. **Extracts frozen DINOv2 ViT-S/14 patch features (and caches them).**
   - A **patch feature** is a list of numbers (384 numbers in our model) describing one small square region (a 14×14 pixel "patch") of an image, produced by the frozen pretrained **DINOv2 ViT-S/14** vision model. Instead of one summary for the whole photo, patch features let the model spot tiny local defects like a scratch or missing pin.
   - **Cache** means saving those computed patch features temporarily inside the Kaggle session so the computer does not repeat the same expensive math three times. Because features are cached once per product, running all 3 seeds (`0`, `1`, and `2`) is much faster.
   - Every image keeps its original shape (shorter side about 672 pixels, both sides multiples of 14, ImageNet normalisation, **no centre-cropping**) so small defects near the edges are preserved.
4. **Builds one memory bank per product and seed.**
   - There is no neural-network training here. "Training" means collecting a **memory bank** of normal patch features from good `train` images only.
   - First, features are L2-normalised (scaled to unit length) and randomly subsampled per image (up to `256` patches per image in `config.yaml`).
   - Next, the notebook picks a **coreset** (using the **greedy k-center** algorithm). A **coreset** is a smaller, carefully chosen subset of patches (`20,000` in `config.yaml`) that still spreads out to cover the full variety of normal appearances. Think of it like picking the most diverse sample photos so the bank fits comfortably on Kaggle's free GPU and searches quickly.
5. **Scores validation-good images and picks the pass/fail threshold.**
   - For each good image in `val`, the detector measures the distance from every patch to its nearest neighbor in the memory bank and averages the **top 1%** largest distances. Higher score = more unusual / more likely to be defective.
   - Targeting **5% false rejects** (accidentally rejecting 5 out of 100 good parts), it sorts the `n` validation scores and picks the `k`-th smallest using:
     `k = ceil((n + 1) * 0.95)`
     A part is rejected if `score > threshold`.
   - It also saves **secondary** thresholds for **1%** and **10%** false-reject targets for comparison. *(Important note: for `capsules`, `val` has only `n = 108` good images, so a 1% target is very noisy — one single image shifts it noticeably.)*
6. **Saves all outputs and locks the configuration.**
   - Saves memory banks, validation scores, **score histograms** (bar charts showing the spread of normal validation scores), thresholds, measured timing, GPU memory usage, **`config_locked.yaml`**, and **`config_locked.sha256`**.
   - **Config lock / SHA-256:** At the end of Phase 2, we freeze every setting into `config_locked.yaml` and compute its **SHA-256** (a unique digital fingerprint of the file's exact text). Phase 3 and Phase 4 check that fingerprint before running and **stop immediately** if anything was changed.

---

## 2. Step-by-Step Kaggle Instructions (Numbered Clicks)

### Step A — Import `notebooks/02_baseline.ipynb`

1. Go to **`https://www.kaggle.com`** and sign in.
2. On the left sidebar, click **Code**.
3. Click **+ New Notebook**.
   - **What you should see:** A blank notebook editor opens.
4. In the top menu bar, click **File** → **Import Notebook**.
5. Upload **`notebooks/02_baseline.ipynb`** from your project folder (`visa-anomaly-detection/notebooks/02_baseline.ipynb`).
6. Click **Import**.
   - **What you should see:** Our Phase 2 cells appear, starting with the run-settings cell showing `SMOKE_TEST = True`.
7. *(Optional)* Click the title at the top and rename it to **`visa-phase-2-baseline`** so it is easy to find later when Phase 3 needs to attach its outputs.

### Step B — Turn on GPU and Internet

8. Open the **right sidebar** (click the **Session options** / arrow icon on the right edge if collapsed).
9. Under **Settings** → **Accelerator**, choose **`GPU T4 x2`**.
   - We only need one T4 card (`cuda:0`, 16 GB video memory).
10. Under **Settings** → **Internet**, toggle it **On**.
    - **Why?** The notebook needs internet to download the pretrained DINOv2 model weights (and to download `VisA_20220922.tar` if you are not attaching a saved dataset).

### Step C — Run the Smoke Test First (`SMOKE_TEST = True`)

A **smoke test** runs the whole pipeline on a tiny handful of images (`8` images per split, smaller memory bank of `128` patches) just to prove every cell works cleanly before spending time on the full run.

11. Confirm the top code cell says:
    ```python
    SMOKE_TEST = True
    ```
12. Click **Run All** at the top of the notebook.
13. Wait for every cell to finish without errors.
    - **Expected duration:** `PENDING (updated after smoke test)`

#### What a successful smoke run looks like

- Every cell finishes with **no red error box**.
- Smoke outputs are written to a **separate `smoke_test/` subfolder** so they can never be confused with real results.
- The last cell writes **`phase_2_smoke_outputs.zip`** (not `phase_2_outputs.zip`).
- The final printed summary shows:
  - `SMOKE_TEST = True` clearly labelled
  - Environment versions, GPU model, timing, and peak GPU memory usage
  - Confirmation that **no test images or test labels were loaded**
  - Confirmation that `config_locked.yaml`, `config_locked.sha256`, and `manifest.json` were created inside the smoke output zip
- **What to send back after the smoke test:** Copy and paste the **full final printed summary** from the last cell (or the **full error traceback** if any cell fails).

### Step D — Run the Full Baseline (`SMOKE_TEST = False`)

Once the smoke test looks good:

14. In the top code cell, change:
    ```python
    SMOKE_TEST = True
    ```
    to:
    ```python
    SMOKE_TEST = False
    ```
15. Click **Save Version** (top-right corner).
16. Leave version type as **Save & Run All (Commit)**.
17. Optionally enter a short note like `Phase 2 full baseline & locked config`, then click **Save**.
    - **What you should see:** A status box shows your background run is **Queued** or **Running**. You can close your browser tab safely — Kaggle finishes it in the background.
    - **Expected duration:** `PENDING (updated after smoke test)`
18. When the version shows **Complete** (green checkmark), click **View** (or go to your notebook's **Versions** tab → click the completed version) → open the **Output** tab.
19. Click the **Download** icon next to **`phase_2_outputs.zip`**.
20. **Stop the interactive session** to save your weekly GPU quota: go back to the editor tab, open the right sidebar (or top power icon), click **Stop Session** → confirm **Stop**.

---

## 3. Reusing `VisA_20220922.tar` (Dataset Handling)

You do **not** have to worry about how the raw images reach Phase 2 — the notebook handles **both** options automatically:

- **Option 1 — Direct S3 download (default, zero upload):** If no dataset is attached, the notebook automatically downloads `VisA_20220922.tar` (~1.8 GB) from Amazon's official S3 link and unpacks only `pcb1` and `capsules`.
- **Option 2 — Reuse your saved Phase 1 dataset (`visa-raw`):** If you already uploaded `visa-raw` during Phase 1, click **+ Add Input** → **Your Datasets** → **`visa-raw`** → **+** in the right sidebar before running. The notebook searches Kaggle's input folders for both packed (`.tar`) and already-unpacked files and uses what it finds instead of downloading again.

---

## 4. Common Errors and Fixes

| Error / Problem | Plain-English Cause | How to Fix |
|---|---|---|
| **Out of memory (OOM) / `CUDA out of memory`** | The GPU ran out of video memory while extracting features or computing patch distances. | 1. Confirm **Accelerator** is set to **`GPU T4 x2`** (not CPU).<br>2. Restart the session (`Stop Session` / restart kernel) to clear leftover GPU memory, then re-run **only once**.<br>3. If it still OOMs, send us the **full traceback** — we will lower `distance_chunk_size` or `max_patches_per_image` in `config.yaml`, re-test, and rebuild `02_baseline.ipynb`. |
| **Queue wait (`Queued` for a long time)** | Free Kaggle GPUs are busy right now. | Wait a few minutes without closing the **Save & Run All** job — background jobs stay in line automatically. Do **not** start multiple interactive GPU sessions at the same time. |
| **`timm` download hiccup / Hugging Face timeout** | Temporary network glitch while fetching the DINOv2 ViT-S/14 weights, or **Internet** is toggled **Off**. | 1. Right sidebar → Settings → verify **Internet** is **On**.<br>2. Restart session and re-run the notebook.<br>3. If it repeats, copy the full error message and send it back. |
| **Smoke vs. full confusion** | Accidentally leaving `SMOKE_TEST = True` for **Save & Run All**, or mixing `phase_2_smoke_outputs.zip` with `phase_2_outputs.zip`. | Check the zip filename and the printed summary: **smoke** always writes `phase_2_smoke_outputs.zip` (`smoke_test=true` in `manifest.json`). **Full** always writes `phase_2_outputs.zip` (`smoke_test=false` in `manifest.json`). Never unzip smoke files into `outputs/phase_2/`. |

---

## 5. Exact Files to Send Back and Where to Put Them

1. Unzip **`phase_2_outputs.zip`** into:
   ```text
   visa-anomaly-detection/outputs/phase_2/
   ```
   *(You should see `manifest.json`, `config_locked.yaml`, `config_locked.sha256`, validation scores, thresholds, score histograms, timing/memory summaries, etc.)*
2. **Send back:**
   - For the smoke test: the **printed final summary** (or store `phase_2_smoke_outputs.zip` separately inside `outputs/phase_2/smoke_test/` — never mix it with real outputs).
   - For the full run: **`phase_2_outputs.zip`** (or the unzipped contents of `outputs/phase_2/`).
3. **IMPORTANT — Keep this Kaggle notebook version saved!**
   - Do **not** delete your completed Phase 2 notebook version on Kaggle.
   - In **Phase 3**, you will attach Phase 2's saved output directly on Kaggle via **+ Add Input → Your Work → `visa-phase-2-baseline`**. That way, Phase 3 can load the large **memory banks** directly inside Kaggle without you needing to download or re-upload them.
4. **Do NOT commit or send** raw dataset archives (`VisA_20220922.tar`), raw dataset images, or large memory bank files into Git.

When you send `phase_2_outputs.zip` back, we will verify `manifest.json`, confirm `smoke_test = false`, check `config_locked.sha256`, and have the ML Auditor confirm zero test-set information was touched before we unlock Phase 3.
