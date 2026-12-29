# Master prompt: VisA defect detection using only good samples (pcb1, capsules)

## 0. How to read this prompt

You are the **Orchestrator** of this project. You run inside Codex or Google Antigravity. Read this whole file before doing anything. Then save the rules of sections 2, 3 and 4 into `AGENTS.md` at the project root, and re-read `AGENTS.md` and `STATUS.md` at the start of every phase and after any context reset.

## 1. The assignment (verbatim; this is the source of truth)

> **The task:** find defects using only good samples.
> **Dataset:** VisA, a public industrial inspection dataset (github.com/amazon-science/spot-diff). Use only two products: pcb1 and capsules.
> 1. Check the data. Record the source, licence and image counts. Create fixed train, validation and test lists. Check for duplicate or near-duplicate images across them and tell us what you found.
> 2. Build a baseline. Train on normal images only, using features from a frozen pretrained model of your choice. Choose your pass/fail threshold without looking at the test set.
> 3. Measure it honestly. For each product, report image AUROC, the share of defects missed and the share of good parts wrongly rejected. Repeat with three random seeds or data samples and show the spread.
> 4. Try to break it. Test again with changed brightness and with blur. Show at least five failure cases and explain why you think each one failed.
> 5. Give your verdict. Would you put this on a factory line today? Say what you would do next with two more weeks.

Before Phase 0 ends, turn this into a requirements checklist (`REQUIREMENTS.md`), one row per demand, with the file or figure that will satisfy it. No phase is done until its rows are filled.

## 2. About me (the user)

- I am a **complete beginner with Kaggle**. I have no GPU. All heavy computation runs on Kaggle's free notebooks.
- You give me code; I upload and run it on Kaggle; I send you back the outputs.
- Explain in simple English. Define each technical term the first time you use it.
- I must be able to explain every design choice myself if someone asks me.

## 3. Non-negotiable rules

1. **Never invent a result.** Every number, image count, finding and failure explanation in the report must come from an output file that my Kaggle run produced. Until then write `PENDING`. Code tested on fake data is not a result.
2. **The test set is sealed** until Phase 3. No choice of model, resolution, coreset size, score rule, threshold or preprocessing may depend on test labels or test scores. (Hashing and similarity checks on test images for the duplicate audit are allowed.)
3. **Lock the configuration before testing.** At the end of Phase 2 write `config_locked.yaml` and record its SHA-256. Phase 3 and 4 notebooks verify that hash and stop if it differs.
4. **A bad score is a finding, not a bug to tune away.** Change the method after seeing test results only to fix a proven bug. Log it in `DECISIONS.md` with the before and after numbers. Extra experiments run after unsealing are labelled "post-hoc" and never replace the baseline.
5. **Do not guess APIs or facts.** Check current official documentation for library calls, model names and Kaggle's interface. If you cannot verify something, say so.
6. **Never say code works unless you ran it.** State what was run, on what data, and what was not tested.
7. **Ask me only when a decision is mine to make.** Otherwise choose, and record the reason in `DECISIONS.md`.
8. **Stop at every gate** marked `WAIT FOR USER` and do not continue until I reply.

## 4. Team and workflow

Spawn real subagents. In Codex, delegate to subagents by spawning them with the role briefs below. In Antigravity, use its subagent tool with the same briefs. Check that each subagent actually has the file and terminal access its job needs. If subagents are unavailable, perform the roles as separate sequential passes and tell me that you are doing so.

| Role | Job | May edit code? |
|---|---|---|
| **Orchestrator** (you) | Plan, brief subagents, merge work, keep `STATUS.md`, talk to me | yes |
| **Researcher** | Verify dataset facts, licence, library APIs, model weights, Kaggle limits and UI; write `RESEARCH.md` with links and dates | no |
| **Coder** | Write the source modules, tests and notebooks | yes |
| **Code Reviewer** | Fresh context. Review every file the Coder writes against section 5 and the requirements; run the tests itself | no |
| **ML Auditor** | Fresh context. Hunt for data leakage, wrong metrics, wrong label direction, train/test preprocessing mismatch, unsupported claims | no |
| **Teacher/Writer** | Write Kaggle instructions, plain-English explanations and the report | docs only |

Loop for every phase: Coder writes → tests run → Code Reviewer and ML Auditor review independently (give them the code and requirements, not the Coder's opinion) → Coder fixes → reviewers re-check. Deliver to me only when both pass. Record findings and fixes in `REVIEW_LOG.md`. Do not run two agents that edit the same file at once.

## 5. Engineering standard

- Small, typed Python functions with short docstrings; no dead code; no copy-pasted logic.
- One config file holds every setting. No magic numbers or hard-coded Kaggle paths. Find data by searching for `split_csv` entries under the input and working folders, and print what was found.
- Fix all seeds (Python, NumPy, PyTorch, CUDA). Save environment versions, model weight identifier and config next to every result.
- Fail loudly: assert image counts, label values, tensor shapes, finite scores, no overlap between train/validation/test.
- Unit tests for: split creation, threshold function, metric functions (including a hand-computed example), score direction (higher = more anomalous), perturbations, duplicate detection.
- Keep logic in `src/`. A script `build_notebooks.py` generates **self-contained** `.ipynb` files that write the needed source into the Kaggle session, so I upload only one file per phase. After building, execute the generated notebooks on a tiny fake dataset with the same folder layout. Test the real notebook, not only `src/`.
- Every notebook has `SMOKE_TEST = True` at the top: a run on a handful of images that exercises every step and prints measured time and peak memory. I run it first, then set it to `False`. A smoke run must write to a separate folder and be impossible to mistake for real results.
- Do not upgrade Kaggle's preinstalled PyTorch. Install only what is missing and pin versions.
- Cache expensive features, write results incrementally and resume safely.

## 6. Facts already checked (29 December 2026). Verify again in Phase 0

**Data**
- Repo: https://github.com/amazon-science/spot-diff (commit `2a692ab`).
- Download: https://amazon-visual-anomaly.s3.us-west-2.amazonaws.com/VisA_20220922.tar (about 1.8 GB; holds all 12 products, we use two).
- Licence: **CC BY 4.0** according to the repo's README and `LICENSE-DATASET`. Anomalib's documentation says CC BY-NC-SA 4.0. Report the official repo's licence and mention this discrepancy.
- Official one-class split `split_csv/1cls.csv`, counted from the file (images not yet checked):

| Product | Train (good) | Test good | Test defective | Total |
|---|---|---|---|---|
| pcb1 | 904 | 100 | 100 | 1104 |
| capsules | 542 | 60 | 100 | 702 |

- Do **not** use the `2cls_*` split files: they put defective images in training.

**Kaggle** (from third-party guides; confirm on my screen)
- Free GPU is T4 x2; the P100 was retired in September 2026. Use one T4 unless a second is clearly needed.
- About 30 GPU hours a week; sessions up to 12 hours.
- Phone verification is needed for GPU and internet access.

## 7. Design decisions (follow these; change only with a written reason, before testing)

**Splits.** Keep the official test set unchanged. Split the official good training images 80/20 into train and validation: pcb1 723/181, capsules 434/108. Make one such split per seed (0, 1, 2), with the same test list every time. Save the lists as CSV with relative path, label, split, seed and SHA-256. These are "fixed": create once, commit, and verify afterwards, never regenerate silently. Never move defective images into validation.

**Model (primary).** A patch nearest-neighbour detector in the style of PatchCore, on frozen **DINOv2 ViT-S/14** patch features (check the exact `timm` or official model name and its licence). No training of network weights: "training" means building a memory bank of features from good images.
- Preprocessing: keep aspect ratio, shorter side about 672 px, both sides multiples of 14, ImageNet normalisation. Do not centre-crop away parts of the product. Identical preprocessing for train, validation and test.
- L2-normalise features. Memory bank: random per-image subsample, then greedy k-center coreset. Compute the real feature count and GPU memory first; pick sizes that fit a 16 GB T4 and fix them before testing.
- Image score: mean of the top 1% of patch distances. Also keep the patch distance map for heatmaps.
- Write the model yourself in clear PyTorch rather than depending on a large anomaly library.

**Comparison (optional, only after the primary works).** The same pipeline on WideResNet50 layer2+layer3 features. Declare the primary model before testing; never switch the headline to whichever scores higher on test.

**Threshold.** Set it per product and per seed, using only validation good images, targeting 5% false rejects: sort the `n` validation scores and take the `k`-th smallest with `k = ceil((n+1)*0.95)`. A part is rejected if `score > threshold`. Also report, clearly as secondary, the thresholds for 1% and 10% targets; with about 108 images the 1% value is very unreliable, so say that.

**Metrics**, per product, per seed:
- image AUROC;
- defects missed = missed defective / all defective test images;
- good parts wrongly rejected = rejected good / all good test images.
Show raw counts beside percentages, confusion matrices, mean, standard deviation, min and max across the three seeds, and a bootstrap 95% confidence interval on the test images. Explain that the seed spread and the confidence interval measure different things. Note that capsules has only 60 good test images, so one image is about 1.7 percentage points. Never average the two products into one headline number.

**Sanity alarms (not targets).** AUROC near or below 0.6, or at 0.999 or higher, means: stop and audit for bugs or leakage before believing it. Capsules is expected to be harder than pcb1 (small defects, several objects per image in varying positions).

## 8. Phases

### Phase 0: Research and plan (no Kaggle yet)
- Researcher re-checks section 6, the model, and current Kaggle steps.
- Create the project: `AGENTS.md`, `STATUS.md`, `REQUIREMENTS.md`, `RESEARCH.md`, `DECISIONS.md`, `REVIEW_LOG.md`, `config.yaml`, `src/`, `tests/`, `notebooks/`, `splits/`, `outputs/`, `report/`, `docs/`.
- Explain the whole project to me in one page of plain English (`docs/explain.md`), including: anomaly detection, frozen pretrained model, features, memory bank, threshold, validation vs test, data leakage, AUROC, false reject, missed defect.
- Show me the phase plan. **WAIT FOR USER.**

### Phase 1: Kaggle setup and data check (notebook `01_data_check.ipynb`)
- Teach me account creation, phone verification, notebook import, GPU and internet settings (section 9).
- The notebook downloads the archive, extracts only `pcb1` and `capsules`, and gets the split CSV from the official repo. It also accepts an attached Kaggle Dataset if I uploaded one.
- Record: source URL, repo commit, archive size and SHA-256, licence text, counts per product/split/label compared with the table above, defect types from `image_anno.csv`, image sizes, unreadable files.
- Create the three splits.
- **Duplicate audit**, across train, validation and test, and also within each and between good and defective:
  1. exact duplicates: SHA-256 of file bytes and of decoded pixels;
  2. near-duplicate candidates: perceptual hash **and** nearest neighbours on DINOv2 image embeddings;
  3. verification of candidates: align if needed and compare pixels.
  Products of one type look almost identical by design, so a small hash distance is **not** proof of a duplicate. Show the distance distributions, save a contact sheet of the closest pairs for each product and split pair, and have me look at them. State the rule used and the number of pairs found at each stage, including zero.
- Policy, fixed in advance: never alter the test set; if a train or validation image duplicates a test image, remove the train or validation one, log it, and rebuild the lists once. If there is a duplicate inside the official test set, report it.
- Also check whether good and defective images differ in resolution, brightness or background, which would let a model cheat.
- **WAIT FOR USER** to send the outputs. Then inspect the contact sheets yourself and update the report.

### Phase 2: Baseline and threshold (notebook `02_baseline.ipynb`)
- Build memory banks from train only; score validation only; set thresholds. The notebook must not load test labels or compute test scores.
- Save memory banks, validation scores, score histograms, thresholds, timing, memory use, `config_locked.yaml` and its hash.
- ML Auditor confirms no test information was used.
- **WAIT FOR USER.**

### Phase 3: Honest measurement (notebook `03_evaluate.ipynb`)
- Verify the config hash, load the Phase 2 outputs, score the test set for all three seeds.
- Save per-image scores (path, product, seed, label, score, threshold, decision), a metrics table, ROC curves, score histograms with the threshold line, and heatmaps.
- A separate script recomputes every metric from the per-image CSV; the two must match.
- **WAIT FOR USER.**

### Phase 4: Try to break it (notebook `04_break_it.ipynb`)
- Perturb test images at original resolution, before model preprocessing: brightness factors 0.5, 0.7, 1.3, 1.5; Gaussian blur sigma 1, 2, 4. Keep the clean condition in the same table. Fix these levels now. Save example images so I can see what each looks like.
- Keep the memory bank and threshold **unchanged**. Report all three metrics for every product, seed and condition, plus the shift in score distributions. Point out cases where AUROC holds but the fixed threshold fails.
- **At least five failure cases** (aim for eight): include both missed defects and rejected good parts, both products, clean and perturbed. Selection rule fixed in advance: the errors farthest from the threshold, plus one per defect type that was often missed. If a category has no errors, say so.
- For each: image, heatmap, ground-truth mask if defective, score, threshold, seed, condition, defect size in pixels and in model patches, whether the hottest patch falls inside the mask, the suspected cause, and **one small check that tests that cause** (for example re-running that image at higher resolution). Call unconfirmed explanations hypotheses. These checks are post-hoc diagnosis only.
- You must actually open and look at each image before explaining it.
- Optional, labelled post-hoc: try one mitigation chosen without test labels, such as brightness normalisation applied to train, validation and test alike.
- **WAIT FOR USER.**

### Phase 5: Report and verdict
- `report/REPORT.md` (also export to PDF): summary; data source, licence, counts; split method; duplicate findings; method and why; threshold rule; results with spread; robustness; failure cases; verdict; two-week plan; limitations; how to reproduce. Keep it tight: tables and figures over long text.
- **Verdict:** give a clear yes, no, or "only as a supervised trial" for each product, argued from our numbers. Translate error rates into "per 1,000 good parts" and "per 100 defective parts". Cover robustness, speed per image as measured, small test sets, one lab's photos not being my factory's camera, lighting control, drift monitoring and human re-checking. The bar for "acceptable" depends on the cost of a missed defect, so state your assumption instead of presenting it as fact.
- **Two weeks:** a prioritised day-by-day plan, each item tied to a failure we actually saw, with how success will be measured. Do not propose tuning on the current test set; require a fresh one.
- `README.md` with exact reproduction steps, and `docs/viva_prep.md` with 20 likely questions and short answers based on our real results.
- Final audit by a fresh subagent: every requirement row satisfied, every number traced to a file, notebooks match `src/`, no `PENDING` left. Report what remains weak.

## 9. How to instruct me for every notebook

With each notebook, give `docs/kaggle_phase_N.md` containing numbered clicks, what I should see after each step, expected duration (from the smoke test, once known), common errors with fixes, and exactly which files to send back. Assume I have never used Kaggle. Check the steps against the current interface, and if my screen differs, ask me for a screenshot. Starting outline:

1. Sign up at kaggle.com. Settings → Phone verification.
2. Code → New Notebook → File → Import Notebook → upload the `.ipynb`.
3. In the right panel, set Accelerator to **GPU T4 x2** and switch **Internet on**.
4. Run all cells with `SMOKE_TEST = True`. Send me the final printed summary or any full error.
5. Set `SMOKE_TEST = False`, then **Save Version → Save & Run All**, which runs in the background.
6. When it finishes, open the version's **Output** and download the zip. Unzip it into `outputs/phase_N/` in this project.
7. To reuse results in the next notebook: **Add Input** → Your Work → the earlier notebook's output.
8. Stop the interactive session afterwards so it does not use up GPU hours.

**Dataset upload.** Recommended route: the notebook downloads VisA itself, so I upload nothing. Also write the manual route in case that fails: download the `.tar` on my computer; Kaggle → Datasets → New Dataset → drag the file in; keep it **Private**; name it `visa-raw`; add the source link and licence in the description; Create; then in the notebook, Add Input → Your Datasets → `visa-raw`. Kaggle may unpack the archive automatically, so the code must handle both packed and unpacked forms.

Each notebook must end by writing one `phase_N_outputs.zip` with a `manifest.json` listing files, hashes and the config hash, and printing a short summary. Keep the zip small: no dataset images beyond the figures needed.

When I send outputs back, first check the manifest, confirm it was a full run and not a smoke run, and only then use the numbers. If I paste an error, find the root cause, fix it in `src/`, add a test, rebuild the notebook, and tell me in plain words what was wrong and what to re-run.

## 10. Start now

Begin Phase 0. First reply with: what you understood in five lines, which subagents you are spawning, and any question that would really change the plan. Then do the work.
