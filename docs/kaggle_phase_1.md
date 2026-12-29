# Kaggle Guide — Phase 1: Setup & Data Check (`01_data_check.ipynb`)

This step-by-step guide is written for someone who has **never used Kaggle before**. Every click is numbered, and every technical word is explained the first time it appears.

> **Note about Kaggle's screen:** Websites update their buttons from time to time. If your screen looks different from any step below, just take a screenshot and send it back so we can point to the exact button.

---

## 1. What Phase 1 Does (in Plain English)

Before we build any defect detector, we have to **inspect and verify our data** — just like checking ingredients before cooking.

When you run the notebook `notebooks/01_data_check.ipynb` on Kaggle (a free online computer with a graphics card, called a **GPU**, that makes image math much faster than a normal laptop), it will:

1. **Check the computer environment:** Print the versions of Python and its libraries, plus what GPU, CPU, and memory Kaggle gave you, and save those details next to the results.
2. **Download the VisA dataset** (about **1.8 GB** total) from Amazon's official public storage link, and **unpack only the two products we need**:
   - `pcb1` (printed circuit boards)
   - `capsules` (small capsules grouped together)
   *(If you attach the dataset manually as a backup — see Section 3 — it uses that instead of downloading.)*
3. **Fetch the official one-class split file** (`split_csv/1cls.csv`) from the official repository, plus the defect-type table (`image_anno.csv`) and licence text.
   - A **split file** tells us which images belong to **train** (good images used to teach the system what normal looks like) and **test** (sealed images kept aside for honest grading at the end).
   - We use `1cls.csv` (one-class: **good images only** in training), **never** `2cls_*` (which mix defective images into training).
4. **Verify every image:** Check the real image counts against our expected table (`pcb1`: 904 train good, 100 test good, 100 test defective; `capsules`: 542 train good, 60 test good, 100 test defective), record defect types, image dimensions, and check for any unreadable/broken files.
5. **Create 3 fixed train/validation splits** (using **seeds** `0`, `1`, and `2` — fixed random-number starting points so the exact same split can be recreated later).
   - The official test set is **never changed**.
   - The official good training images are split **80% train / 20% validation**:
     - `pcb1`: **723** train / **181** validation
     - `capsules`: **434** train / **108** validation
   - No defective images ever enter train or validation.
6. **Run a duplicate audit** (checking for identical or nearly identical photos across train, validation, and test, inside each split, and between good and defective):
   - **Exact duplicates:** Compare a digital fingerprint (**SHA-256**, a unique code calculated from a file's raw bytes and from its decoded pixels).
   - **Near-duplicate candidates:** Use **perceptual hashing** (a short visual fingerprint that stays similar if a photo is slightly resized or re-saved) **and** nearest neighbours using **DINOv2 embeddings** (lists of numbers from a frozen pretrained vision model that capture what an image looks like).
   - **Visual check:** Factory parts of the same product look very similar on purpose, so a close score alone does *not* prove a duplicate. The notebook saves **contact sheets** (grids showing the closest pairs side by side) so we can look at them with our own eyes.
   - **Fixed rule:** We never alter the test set. If a train or validation image duplicates a test image, the notebook removes the train/validation copy, logs it, and rebuilds the split lists once.
7. **Check for hidden shortcuts:** Compare brightness, image size, and background between good and defective images so we know if a model could "cheat" using lighting instead of actually spotting defects.
8. **Bundle the small results into one zip file** (no giant raw dataset images — just summaries, CSV tables, contact sheets, environment info, and a `manifest.json` file listing every output file and its SHA-256 fingerprint).

---

## 2. First-Time Kaggle Setup (Numbered Clicks)

### Step A — Create your Kaggle account and verify your phone number

1. Open your web browser and go to **`https://www.kaggle.com`**.
2. Click **Register** in the top-right corner.
3. Sign up using your email address or Google account, and finish creating your account.
4. Click your **profile picture** (top-right corner) → click **Settings**.
5. Scroll down to **Phone verification** and click **Verify**.
6. Enter your mobile phone number, wait for the SMS text code, and type the code in.
   - **Why is this required?** Kaggle requires SMS phone verification to unlock **free GPU access** and **internet access** inside notebooks (our notebook needs internet to download VisA and the pretrained DINOv2 model weights).
   - **What you should see:** A green check or message showing your phone number is verified.

### Step B — Create a new notebook and upload `01_data_check.ipynb`

7. On the left sidebar of Kaggle, click **Code**.
8. Click the **+ New Notebook** button near the top.
   - **What you should see:** A blank notebook editor opens with one empty code cell.
9. In the top menu bar of the notebook editor, click **File** → **Import Notebook**.
10. Click the upload area (or drag and drop) and select the file from your computer:
    `notebooks/01_data_check.ipynb` (inside your `visa-anomaly-detection` project folder).
11. Click **Import**.
    - **What you should see:** The blank notebook is replaced with our Phase 1 cells (title, settings cell with `SMOKE_TEST = True` at the top, and helper/analysis cells).

### Step C — Turn on GPU and Internet

12. Look at the **right sidebar** of the notebook editor. If it is collapsed, click the small **Session options** / arrow icon on the right edge to open it.
13. Find **Settings** → **Accelerator**. Click the dropdown and select **`GPU T4 x2`**.
    - **Why `GPU T4 x2`?** Kaggle retired the older P100 GPU on **September 15, 2026**. `GPU T4 x2` is now Kaggle's standard free GPU option (two separate T4 graphics cards with 16 GB video memory each, about 15 GB usable per card — *not* combined into 32 GB). **We only need one T4 card** (`cuda:0`) for this project.
    - **What you should see:** Accelerator displays **GPU T4 x2**. (When you start a session, Kaggle may ask you to confirm or wait a few seconds while it attaches a machine.)
14. In the same **Settings** panel, find **Internet** and toggle it **On**.
    - **What you should see:** The toggle turns on (usually green/blue) and says **Internet on**.
15. *(Optional but helpful)* At the top of the notebook, click the notebook title and rename it to **`visa-phase-1-data-check`** so it is easy to find later.

---

## 3. Backup Plan: Manual Dataset Upload (`visa-raw`)

**Use this ONLY if the notebook fails to download VisA directly** (for example, download timeouts or network errors). The recommended route is letting the notebook download VisA automatically so you upload nothing.

1. On your own computer, download the official dataset archive (~1.8 GB):
   - Source link: `https://amazon-visual-anomaly.s3.us-west-2.amazonaws.com/VisA_20220922.tar`
2. Go to **`https://www.kaggle.com`** → left sidebar → **Datasets** → click **+ New Dataset**.
3. Drag and drop `VisA_20220922.tar` into the upload box.
4. Set the **Title / Slug** to **`visa-raw`**.
5. Make sure visibility is set to **Private** (click the visibility dropdown if needed and choose **Private**).
6. In the **Description** box, paste this source and licence note:
   - Source: `https://github.com/amazon-science/spot-diff` and `https://amazon-visual-anomaly.s3.us-west-2.amazonaws.com/VisA_20220922.tar`
   - Licence: **CC BY 4.0** (official repository and AWS Open Data registry). *Note: Anomalib's documentation lists VisA as CC BY-NC-SA 4.0; we follow the official repo's licence and record this discrepancy.*
7. Click **Create** and wait for Kaggle to finish uploading and processing.
   - **What you should see:** Your new private dataset page showing `visa-raw`.
8. Go back to your Phase 1 notebook. In the right sidebar, click **+ Add Input** → **Your Datasets** → find **`visa-raw`** → click **+** to attach it.
   - **Good to know:** Kaggle sometimes unpacks `.tar` files automatically and sometimes keeps them packed. **Our notebook handles both** automatically by searching for `split_csv` and `VisA_20220922.tar` under Kaggle's input and working folders, and printing what it finds.
   - **Do NOT** copy or commit the `.tar` file or raw dataset images into your project's Git folder.

---

## 4. Step-by-Step Smoke Test (`SMOKE_TEST = True`)

A **smoke test** is a quick dry run on just a tiny handful of images (`8` images per split, as set in `config.yaml`). It makes sure every step runs without crashing, measures how fast it is and how much memory it uses, and **never** touches or overwrites real results.

### How to run the smoke test

1. Check the **top code cell** of the imported notebook and confirm it says:
   ```python
   SMOKE_TEST = True
   ```
   *(It is `True` by default — leave it that way for this run.)*
2. Click the **Run All** button at the top of the notebook (or press `Shift + Enter` on each cell from top to bottom).
3. Wait for all cells to finish. Each cell shows a running spinner while working and a number like `[1]`, `[2]` when done.
   - **Expected duration:** `PENDING (will be updated from your smoke test)`

### What a successful smoke run looks like

- Every cell finishes with **no red error box**.
- All smoke-test files are written to a **separate `smoke_test/` subfolder** so they cannot be confused with real results.
- The final cell creates a separate zip file named **`phase_1_smoke_outputs.zip`** (not `phase_1_outputs.zip`).
- The printed summary at the end shows:
  - `SMOKE_TEST = True` clearly labelled
  - Environment versions (Python, PyTorch, torchvision, `timm`, etc.) and hardware info (GPU model, CPU count, RAM)
  - Timing and peak memory usage
  - Image counts processed for the tiny smoke subset
  - Confirmation that `manifest.json` was written (listing files, SHA-256 hashes, and config hash)
  - Confirmation that **no real results were overwritten**

### What to send back after the smoke test

- Copy and paste the **entire final printed summary** from the last cell.
- If **any** cell shows a red error, copy and paste the **full error message** (from the first line of the traceback to the last line) — do not shorten it.
- Also note the items in **Section 8** (what you see on your Kaggle screen) so we can update `RESEARCH.md`.

*(Wait for us to confirm the smoke test looks good before running the full run if anything looks unexpected or slow.)*

---

## 5. Step-by-Step Full Run (`SMOKE_TEST = False`)

Once the smoke test passes cleanly, you run the **full Phase 1 data check** in the background using Kaggle's **Save Version** feature. Background runs keep going even if you close your browser tab!

### How to launch the full run

1. In the **top code cell**, change:
   ```python
   SMOKE_TEST = True
   ```
   to:
   ```python
   SMOKE_TEST = False
   ```
2. Look at the top-right corner of the notebook editor and click **Save Version**.
3. In the popup dialog:
   - Leave version type as **Save & Run All (Commit)**.
   - Optionally type a short note like `Phase 1 full data check`.
   - Click **Save**.
   - **What you should see:** A small status indicator appears (bottom-left or top-right) showing the background version is **Queued** or **Running**.
4. You can click that status box to watch the logs live, or come back later when it finishes.
   - **Expected duration:** `PENDING (will be updated from your smoke test)`

### How to download `phase_1_outputs.zip`

5. Once the background version says **Complete** (green checkmark), click **View** (or go to your notebook page → **Versions** tab → click the completed version).
6. Click the **Output** tab (on the right or top navigation of the version viewer).
7. Find **`phase_1_outputs.zip`** in the output file list.
8. Click the **Download** icon (arrow pointing down) next to `phase_1_outputs.zip` to save it to your computer.

### IMPORTANT — Stop the interactive session to save GPU quota

Kaggle's free tier gives roughly **30 GPU hours per week** (exact number/reset time to be confirmed on your screen — see Section 8). An open editor session keeps burning GPU hours even if you are not running code!

9. Go back to the notebook editor tab.
10. Open the **right sidebar** (or look at the top power icon showing the active session timer).
11. Click **Stop Session** (the power/square-stop icon) → confirm **Stop**.
    - **What you should see:** The session status changes to **Draft / Offline** (no green dot or running timer).

---

## 6. Common Errors and Fixes

| Error / Problem | Plain-English Cause | How to Fix |
|---|---|---|
| **Download timeout / `ConnectionError` / `NameResolutionError`** | Internet is turned **Off** in the notebook, or Amazon's server briefly timed out. | 1. Right sidebar → Settings → make sure **Internet** is **On**.<br>2. Restart session and re-run.<br>3. If it keeps timing out, use the **manual `visa-raw` upload** in Section 3. |
| **No `GPU T4 x2` option / GPU greyed out** | Your Kaggle phone number is not verified yet, or you hit the weekly GPU quota. | 1. Go to Kaggle **Settings → Phone verification** and verify your SMS number.<br>2. Refresh the notebook editor.<br>3. Check your remaining weekly GPU quota under **Settings → Quotas** (or the right sidebar). |
| **`No space left on device` (out of disk space)** | Kaggle's temporary working folder ran out of space while storing the `.tar` archive plus extracted files. | 1. Make sure only `pcb1` and `capsules` are extracted (our notebook skips the other 10 products).<br>2. Run **Factory Reset** or start a fresh session so old temporary files are cleared.<br>3. If needed, attach `visa-raw` via **Add Input** so the `.tar` lives in read-only input storage instead of working storage. |
| **`ModuleNotFoundError: No module named 'timm'` (or `imagehash` / model download error)** | A required lightweight package is not preinstalled on Kaggle, or Hugging Face download was blocked by Internet being Off. | 1. Confirm **Internet = On**.<br>2. Do **not** upgrade PyTorch (`torch`/`torchvision`).<br>3. Send us the full error text — we will pin and install only the missing package inside the notebook setup cell. |
| **`1cls.csv` not found / `FileNotFoundError`** | The download step did not complete, the repo commit changed, or your manually uploaded `visa-raw` dataset is not attached. | 1. Check the printed directory listing from the notebook's data-discovery cell.<br>2. Confirm `visa-raw` is listed under **Input** in the right sidebar (if using the manual route).<br>3. Send us that printed listing so we can fix the path lookup in `src/`. |
| **Session disconnected / browser closed** | Interactive sessions disconnect after sitting idle. | Nothing is lost from completed **Save & Run All** background runs. Always use **Save Version → Save & Run All** for the full run (Section 5). |

---

## 7. Exact Files to Send Back and Where to Put Them

1. On your computer, open your project folder:
   `visa-anomaly-detection/`
2. Unzip **`phase_1_outputs.zip`** into:
   ```text
   visa-anomaly-detection/outputs/phase_1/
   ```
   *(You should see `manifest.json`, CSV split/audit tables, summary JSONs, and contact-sheet images inside `outputs/phase_1/`.)*
3. **Also send back:**
   - The unzipped contents of `outputs/phase_1/` (or attach `phase_1_outputs.zip` directly)
   - For the smoke test earlier: the printed final summary from `phase_1_smoke_outputs.zip` (which Kaggle writes inside `/kaggle/working/`). If you download that smoke zip locally, store it inside `outputs/phase_1/smoke_test/` — **do not** mix it into `outputs/phase_1/`.
4. **Do NOT commit or send:**
   - `VisA_20220922.tar`
   - Any raw dataset image folders (`pcb1/`, `capsules/`, or the other 10 VisA categories)
   - We only ever store small tables, summaries, figures, and contact sheets in `outputs/phase_1/`.

When you send the zip/files back, we will **first check `manifest.json`**, confirm it came from a **full run (`SMOKE_TEST = False`)**, inspect the contact sheets visually, and only then record any numbers in the project docs.

---

## 8. What to Check on Your Kaggle Screen

So we can update `RESEARCH.md` with facts confirmed directly from *your* account (instead of relying on third-party summaries), please jot down these 3 quick things when you open Kaggle:

1. **Accelerator dropdown:** Does it show **`GPU T4 x2`** (and are there any other free options listed)?
2. **Weekly GPU quota & reset time:** Look under **Settings** or your notebook's **Session options** / quota bar — how many GPU hours per week do you see (is it **30 hrs/week**?), and what day/time does it say the quota resets?
3. **CPU & RAM shown:** Look at the hardware meter at the top of the notebook editor (and in the notebook's printed summary) — roughly how many CPU cores and how many GB of RAM does Kaggle give your session?
