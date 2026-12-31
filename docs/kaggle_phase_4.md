# Kaggle Guide — Phase 4: Try to Break It (`04_break_it.ipynb`)

This step-by-step guide is written for someone who is **new to Kaggle**. Every click is numbered, and every new technical term is explained in plain English the first time it appears.

> **Note about Kaggle's screen:** Websites update their buttons from time to time. If your screen looks different from any step below, take a screenshot and send it back so we can point to the exact button.

---

## 1. What Phase 4 Does (in Plain English)

In Phase 3, we tested our detector on normal, clean test photos. On a real factory floor, however, cameras are rarely perfect — a light bulb can dim, a lens can pick up glare, or a camera can drift slightly out of focus.

In **Phase 4**, we deliberately try to **break** our detector using controlled image changes called **perturbations** (artificial edits such as darkening, brightening, or blurring a photo to imitate real-world camera problems).

When you run `notebooks/04_break_it.ipynb` on Kaggle, it does these steps automatically:

1. **Checks the `config_locked.yaml` fingerprint (SHA-256) first.**
   - Before loading any image, the notebook computes the **SHA-256** (unique digital fingerprint) of `config_locked.yaml` and checks that it matches:
     `29923e2d9c0fe95ab63d5dade8e30a98fc88e31940dbbd30ec221bef0d2fae49` (`29923e2d...ae49`).
   - If even one character changed, the notebook **stops loudly with an error**. This proves the rules were not quietly altered.
2. **Loads the frozen Phase 2 memory banks and thresholds.**
   - It reads your completed Phase 2 Kaggle notebook output (`memory_banks/*.npz` — 6 **memory banks**, meaning saved collections of normal patch features, one per product and seed) along with the locked pass/fail **thresholds** (cut-off scores above which a part is rejected).
   - Everything is **frozen**: nothing is retrained, no memory bank is rebuilt, and no threshold is changed.
3. **Stress-tests the test set at original resolution (before model preprocessing).**
   - It applies each perturbation to the raw test images *first*, before resizing them for the model, so the changes behave like real camera conditions rather than resized artifacts.
   - It tests **`8` conditions** for both products (`pcb1` and `capsules`) across all `3` seeds (`0`, `1`, `2`):
     - **`clean`:** Original untouched test photos (baseline for comparison).
     - **Brightness factors:** `0.5` (much darker), `0.7` (slightly darker), `1.3` (slightly brighter), and `1.5` (much brighter). A brightness factor multiplies pixel brightness — `1.0` means unchanged.
     - **Gaussian blur (`sigma`):** `1.0` (mild blur), `2.0` (moderate blur), and `4.0` (heavy blur). **Gaussian blur (sigma)** is a smooth out-of-focus effect where each pixel is averaged with its neighbors using a bell-shaped curve; **sigma** controls the blur strength (a larger sigma means a blurrier photo).
4. **Saves robustness visuals and flags threshold failures.**
   - **`perturbation_examples.png`:** Side-by-side sample images so you can actually *see* what each brightness and blur level looks like.
   - **`robustness_metrics.csv`:** Full scores for every product, seed, and condition (including **image AUROC**, which measures how well scores separate good vs. defective parts from `0.5` = guessing to `1.0` = perfect; missed defect rate; and false reject rate).
   - **`score_shift_plots.png`:** Charts showing how the test score distributions slide left or right when images get darker, brighter, or blurrier compared to the locked Phase 2 threshold line.
   - **High-AUROC / broken-threshold flags:** The notebook explicitly flags any condition where **AUROC stays high, yet the fixed threshold breaks** (meaning the model can still rank defective parts higher than good ones, *but* all scores shifted together so the old cut-off rejects way too many good parts or misses too many defects).
5. **Automatically selects and inspects up to `8` failure cases (minimum `5`).**
   - To avoid cherry-picking, the notebook selects failures using a **pre-locked rule**: it picks the errors farthest from the threshold across `clean` and perturbed conditions, covering both **missed defects** (bad parts that slipped through) and **false rejects** (good parts wrongly thrown away) across both `pcb1` and `capsules`. If any category has zero errors, it says so explicitly.
   - For each selected failure case, it saves:
     - The original/perturbed image, the model's anomaly **heatmap** (color overlay showing which `14 × 14` patches looked most unusual), and the **ground-truth mask** if the part is defective. A **ground-truth mask** is a human-drawn black-and-white outline showing the *exact* pixels where the real defect is located.
     - Exact score, threshold, seed, and condition.
     - Defect size measured in both **pixels** and **model patches**.
     - A check for whether the **hottest patch** (highest-scoring patch) falls inside the ground-truth mask.
     - **One post-hoc higher-resolution diagnostic check (`896 px` shorter side)** per failure case. **Post-hoc** means a quick follow-up check run *after* seeing the failure to test a hypothesis (for example, *"Was this defect simply too tiny at `672 px`?"*). Post-hoc checks are strictly for diagnosis and **never replace our locked baseline scores**.

---

## 2. Step-by-Step Kaggle Instructions (Numbered Clicks)

### Step A — Import `notebooks/04_break_it.ipynb`

1. Go to **`https://www.kaggle.com`** and sign in.
2. On the left sidebar, click **Code**.
3. Click **+ New Notebook**.
   - **What you should see:** A blank notebook editor opens.
4. In the top menu bar, click **File** → **Import Notebook**.
5. Upload **`notebooks/04_break_it.ipynb`** from your project folder (`visa-anomaly-detection/notebooks/04_break_it.ipynb`).
6. Click **Import**.
   - **What you should see:** Our Phase 4 cells appear, starting with the run-settings cell showing `SMOKE_TEST = True`.
7. *(Optional)* Click the title at the top and rename it to **`visa-phase-4-break-it`** so it stays clearly organized beside your earlier notebooks.

### Step B — Attach Your Completed Phase 2 Notebook Output

> **Why this step matters:** Just like Phase 3, Phase 4 needs the **frozen Phase 2 memory banks** (`memory_banks/*.npz`) and locked thresholds. Attaching your Phase 2 output lets Kaggle load them directly — no retraining and no manual uploads needed.

8. Open the **right sidebar** (click the **Session options** / arrow icon on the right edge if collapsed).
9. Click **+ Add Input**.
10. Click the **Your Work** tab, then select **Notebooks** (if shown).
11. Find your completed Phase 2 notebook (**`visa-phase-2-baseline`**) and click the **`+`** button next to it to attach its output.
    - **What you should see:** Your Phase 2 notebook appears under **Input** in the right sidebar.
    - *(Optional: If you also saved `visa-raw` from Phase 1, you can attach it too via **+ Add Input → Your Datasets → `visa-raw`**. If you don't attach it, the notebook automatically downloads `VisA_20220922.tar` from Amazon's official S3 link and extracts only `pcb1` and `capsules`.)*

### Step C — Turn on GPU and Internet

12. Still in the **right sidebar**, under **Settings** → **Accelerator**, choose **`GPU T4 x2`**.
    - We only need one T4 GPU card (`cuda:0`, 16 GB video memory).
13. Under **Settings** → **Internet**, toggle it **On**.
    - **Why?** The notebook needs internet to download the pretrained DINOv2 ViT-S/14 weights (and `VisA_20220922.tar` if `visa-raw` is not attached).

### Step D — Run the Smoke Test First (`SMOKE_TEST = True`)

A **smoke test** runs every step on a tiny subset of images to prove the config hash check, Phase 2 attachment, perturbations, plots, failure-case selection, and `896 px` post-hoc check all work before starting the full run.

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
- It confirms the Phase 2 `memory_banks/*.npz` files and locked thresholds were found and loaded.
- Smoke outputs are written to a **separate `smoke_test/` subfolder** so they can never be mixed up with real results.
- The last cell writes **`phase_4_smoke_outputs.zip`** (not `phase_4_outputs.zip`).
- **What to send back after the smoke test:** Copy and paste the **full final printed summary** from the last cell (or the **full error traceback** if any cell fails).

### Step E — Run the Full Stress Test (`SMOKE_TEST = False`)

Once the smoke test succeeds:

17. In the top code cell, change:
    ```python
    SMOKE_TEST = True
    ```
    to:
    ```python
    SMOKE_TEST = False
    ```
18. Click **Save Version** (top-right corner).
19. Leave the version type as **Save & Run All (Commit)**.
20. Optionally add a short note like `Phase 4 robustness and failure cases`, then click **Save**.
    - **What you should see:** A status box shows your background job is **Queued** or **Running**. You can safely close your browser tab — Kaggle keeps running it in the background.
    - **Expected duration:** `PENDING (updated after smoke test)`
21. When the version shows **Complete** (green checkmark), click **View** (or open **Versions** → click the completed version) → open the **Output** tab.
22. Click the **Download** icon next to **`phase_4_outputs.zip`**.
23. **Stop the interactive Draft Session** to save your weekly GPU quota: return to the editor tab, open the right sidebar (or top power icon), click **Stop Session** → confirm **Stop**.

---

## 3. Common Errors and Fixes

| Error / Problem | Plain-English Cause | How to Fix |
|---|---|---|
| **Phase 2 memory banks not found** (`FileNotFoundError` / missing `memory_banks/*.npz`) | Your completed Phase 2 notebook output is not attached under **Input**. | 1. Open the **right sidebar** → **+ Add Input** → **Your Work** → **Notebooks**.<br>2. Attach your **completed** `visa-phase-2-baseline` version (not an empty, failed, or smoke-only run).<br>3. Re-run from Cell 1. |
| **Config hash mismatch** (`ValueError` mentioning SHA-256 / `config_locked.yaml`) | The `config_locked.yaml` fingerprint does not match `29923e2d9c0fe95ab63d5dade8e30a98fc88e31940dbbd30ec221bef0d2fae49`. | **Do not edit or bypass the hash check.** Confirm you imported the latest `notebooks/04_break_it.ipynb` and attached the correct completed Phase 2 version. Send us the exact printed error message. |
| **Queue wait (`Queued` for a long time)** | Free Kaggle GPUs are busy right now. | Leave the **Save & Run All** background job alone — it keeps your place in line automatically. Do **not** launch multiple interactive GPU sessions at once. |
| **Disk space or download timeout** | Kaggle ran low on temporary disk space or had a temporary network hiccup while downloading `VisA_20220922.tar` or DINOv2 weights (or **Internet** is **Off**). | 1. Right sidebar → **Settings** → verify **Internet** is **On**.<br>2. Restart session and re-run once.<br>3. If `VisA_20220922.tar` times out or fills disk, attach your `visa-raw` dataset via **+ Add Input → Your Datasets → `visa-raw`**. |
| **Smoke vs. full zip confusion** | Leaving `SMOKE_TEST = True` during **Save & Run All**, or unzipping smoke outputs into real results. | Check the zip name and `manifest.json`: **smoke** writes `phase_4_smoke_outputs.zip` (`smoke_test: true`). **Full** writes `phase_4_outputs.zip` (`smoke_test: false`). Keep them separate. |

---

## 4. Exact Files to Send Back and Next Step

1. Place and unzip **`phase_4_outputs.zip`** inside:
   ```text
   visa-anomaly-detection/outputs/phase_4/
   ```
   *(Inside you should see `manifest.json`, `perturbation_examples.png`, `robustness_metrics.csv`, `robustness_summary.csv`, `score_shift_plots.png`, `failure_cases.json`, `run_stats.json`, and the `failure_cases/` images/overlays with their metadata and `896 px` post-hoc diagnostic results.)*
2. **Send back:**
   - After the smoke test: the **printed final summary** from the last cell (if downloaded, keep `phase_4_smoke_outputs.zip` inside `outputs/phase_4/smoke_test/`).
   - After the full run: **`phase_4_outputs.zip`** (or the unzipped contents of `outputs/phase_4/`).
3. **Important reminder before Phase 5:** Once you send back `phase_4_outputs.zip`, we will **visually open and inspect every single failure-case image** (the photo, heatmap, and ground-truth mask overlay) before writing any failure explanation in the Phase 5 report. Any unconfirmed cause will be clearly labeled as a hypothesis.
4. **Do NOT commit or send** raw dataset archives (`VisA_20220922.tar`), full extracted dataset images, or large memory bank files into Git.

> **Robustness & failure-analysis status:** All Phase 4 scores, score shifts, failure cases, explanations, `896 px` post-hoc check results, and runtimes are **`PENDING`** until your completed `phase_4_outputs.zip` is received and inspected.
