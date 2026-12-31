# Viva & Interview Prep — 20 Questions

Every answer is plain English, 2–4 sentences, and grounded strictly in the real verified Kaggle outputs from Phases 1–4.

---

### 1. What is normal-only (one-class) anomaly detection, and why use it instead of a normal classifier?
In a factory, good parts are easy to collect, while real defects are rare and come in unpredictable shapes and sizes. Normal-only anomaly detection trains solely on **good** images (`pcb1`: 723 train / 181 val; `capsules`: 434 train / 108 val) and flags anything that looks unfamiliar at test time. This avoids memorizing a handful of known defect types and prevents defective images from ever leaking into training or threshold tuning.

### 2. Why did you use VisA's `1cls.csv` split instead of `2cls`?
VisA's `1cls.csv` is strictly one-class: every training image is good, and defective images appear only in the test set. The `2cls_*` splits put defective images into training, which turns the task into supervised defect classification and breaks the core premise of normal-only anomaly detection. Using `1cls.csv` keeps the benchmark honest and matches our sealed-test design (`D02`).

### 3. In your duplicate audit, why did 230,667 pHash candidates turn out to be 0 actual duplicates?
Perceptual hashing (`pHash`, `hash_size=8`, Hamming distance `<= 8`) compresses an entire image into a tiny 64-bit fingerprint. Because every `pcb1` photo is a similarly framed circuit board and every `capsules` photo is a similar tray of capsules, thousands of distinct good parts naturally share similar coarse layouts (`230,667` pHash candidates, `238,849` merged with `14,030` DINOv2 embedding candidates). Once we verified those candidate pairs at the pixel level (`MAE <= 2.0`) and checked exact file/pixel SHA-256 hashes, **`0` exact duplicates and `0` verified near-duplicates** remained across or within splits.

### 4. What did your confounder check test, and what did it find?
A confounder check asks whether simple shortcuts—like image size, aspect ratio, or background brightness—could separate good from defective images without actually seeing the defect. In Phase 1, both classes had identical dimensions and aspect ratios (`pcb1`: `1404 x 1070`, AR `1.3121`; `capsules`: `1500 x 1000`, AR `1.5`, difference `0.0`). Mean brightness differed only slightly (`+2.12` on `pcb1`, `-2.21` on `capsules` on a 0–255 scale), so image geometry cannot act as a cheating shortcut.

### 5. Why use a frozen DINOv2 ViT-S/14 backbone?
DINOv2 (`vit_small_patch14_dinov2.lvd142m`, Apache 2.0) was self-supervised on 142 million images, so its patch features already capture fine textures and object geometry out of the box without any task-specific training. It produces compact 384-dimensional vectors that run quickly on a single free Kaggle T4 (`~110–120 ms/img` end-to-end, peak VRAM `920.47 MB` in Phases 2–3). Keeping it frozen means zero risk of overfitting on small good-only training sets and fully transparent nearest-neighbour scoring.

### 6. Why did you avoid center cropping and choose a `672 px` shorter side?
Center cropping can literally slice off edge defects on a circuit board or outer capsules in a tray, so we preserved the full image and aspect ratio. ViT-S/14 splits images into `14 x 14` pixel patches, so both dimensions must be multiples of 14. Setting the shorter side to `672 px` (`48 * 14`) gave clean patch grids of `48 x 63` (`3,024` patches) for `pcb1` and `48 x 72` (`3,456` patches) for `capsules`, preserving small defects while staying fast on a T4.

### 7. Why L2-normalize patch features and use Euclidean distance instead of cosine distance?
When two feature vectors are L2-normalized to unit length (`||u|| = ||v|| = 1`), squared Euclidean distance equals `2 - 2 * cosine_similarity`. That means Euclidean distance and cosine distance produce the exact same nearest-neighbour ranking. Normalizing prevents vector magnitude from drowning out directional texture differences and lets us use fast batched L2 distance math cleanly.

### 8. How does greedy k-center coreset selection work, and how big is your memory bank?
Across all good training images, we extracted `2,733,696` patches for `pcb1` and `1,873,152` patches for `capsules`—too large to search cheaply at test time. We randomly subsampled up to `256` patches per image, then ran greedy k-center selection, which repeatedly picks the patch farthest from everything already chosen to cover both common and rare normal appearances. Each of the 6 memory banks (2 products × 3 seeds) has shape `(20000, 384)` stored in `float16`, totaling just `81.22 MiB` across all 6 banks (`~13.5 MiB` / `14.2 MB` each on disk).

### 9. Why score each image by the mean of the top 1% of patch distances instead of the single maximum patch?
A single maximum patch score is fragile: one speck of dust, camera noise, or odd shadow on a good part can trigger a false reject. Averaging the top 1% of patch distances (~30 patches on `pcb1`, ~35 on `capsules`) smooths out isolated noise while still staying sensitive to localized defects. We also keep the full patch distance map to render anomaly heatmaps.

### 10. Explain your conformal threshold formula `k = ceil((n + 1) * 0.95)`.
To pick a reject threshold without ever looking at test images or assuming a bell curve, we sort the `n` anomaly scores from the validation *good* images from lowest to highest and pick the `k`-th score, where `k = ceil((n + 1) * 0.95)`. That targets a 5% false reject rate on unseen good parts drawn from the same distribution. For `pcb1` (`n=181`), `k=173` (thresholds `0.4328`–`0.4625`); for `capsules` (`n=108`), `k=104` (thresholds `0.5012`–`0.5386`).

### 11. Why is the secondary 1% false-reject threshold noisy at `n = 108`?
For `capsules` (`n=108`) at a 1% target, `k = ceil(109 * 0.99) = 108`—which means the threshold is literally just the single highest score in the validation set. One unusually bright or noisy normal image in validation can swing that threshold dramatically: across our 3 seeds, the 1% threshold jumped from `0.5242` (seed 1) to `0.6025` (seed 0) and `0.6090` (seed 2). That is why we logged an explicit reliability warning and kept 5% as the primary target.

### 12. Why does the `config_locked.yaml` SHA-256 hash matter?
In anomaly detection, it is easy to accidentally tweak resolution, coreset size, or threshold rules after peeking at test scores, which inflates results dishonestly. At the end of Phase 2—while the test set was still sealed—we froze every setting in `config_locked.yaml` and recorded its SHA-256 (`29923e2d9c0fe95ab63d5dade8e30a98fc88e31940dbbd30ec221bef0d2fae49`). Both Phase 3 and Phase 4 verify that exact hash before scoring and abort immediately if a single character changes.

### 13. What is the difference between your 3-seed spread and your bootstrap 95% CI?
The **3-seed spread** measures how much results change when we reshuffle which good images go into training versus validation (for example, `capsules` missed defect rate ranged from `12.0%` to `38.0%` across seeds). The **bootstrap 95% CI** (10,000 resamples of the test images) measures sampling uncertainty on the *fixed* test set itself (for example, `capsules` seed 0 AUROC `0.9848` had a 95% CI of `0.9643`–`0.9975`). Keeping both separate prevents mistaking a lucky validation split for a tight statistical guarantee.

### 14. Why did `capsules` have a higher mean AUROC (`0.9822`) than `pcb1` (`0.9705`), yet a much worse seed-0 missed defect rate (`38/100`)?
AUROC measures how well the model *ranks* defective images above good ones across *all possible* thresholds, and `capsules` ranks very cleanly (`0.9790`–`0.9848`). However, the actual pass/fail decision depends on a single threshold calibrated from `108` validation good images. On seed 0, a harsher validation sample pushed the `capsules` threshold up to `0.5386` (versus `0.5012` on seed 1 and `0.5020` on seed 2), which cut false rejects to `1/60` (`1.7%`) but let `38/100` defective capsules slip through.

### 15. Why did `pcb1` break under `brightness_1.3` and `brightness_1.5` while `capsules` barely moved?
On `pcb1`, brightening pushed normal board scores sharply higher: good score mean rose from `0.4072` (clean) to `0.4476` (`brightness_1.3`, `49.7%` false rejects, AUROC `0.9441`) and `0.5074` (`brightness_1.5`, `97.0%` false rejects, AUROC `0.8218`). Likely because printed circuit boards have metallic pads, silkscreen text, and specular solder joints whose patch textures wash out or saturate under higher exposure. By contrast, `capsules` stayed remarkably flat across all brightness factors (`0.5`–`1.5`): AUROC held at `0.9755`–`0.9808` and false rejects stayed at `2.8%`–`3.9%`.

### 16. Why does blur break operating thresholds even when AUROC stays above `0.90`?
Gaussian blur strips out sharp textures from *both* good and defective images, making *every* image look unfamiliar compared to the sharp patches stored in the clean memory bank. On `pcb1` with `blur_2.0`, AUROC still held at `0.9323` because defective boards still scored higher than good ones—yet the mean good score jumped from `0.4072` to `0.5007`, well above the clean threshold (`0.4466`), causing **`93.0%` false rejects** (`blur_4.0`: AUROC `0.9071`, `100.0%` false rejects). On `capsules`, `blur_4.0` kept AUROC at `0.9364` while jumping false rejects to `80.0%`—a classic proof that monitoring AUROC alone hides factory-line threshold collapse.

### 17. Why can a missing component (like missing PCB header pins) fool patch nearest-neighbour matching?
Patch nearest-neighbour scoring compares each small patch independently to the memory bank, with no strict rule saying *which* part belongs at *which* exact board coordinate. If a missing header pin exposes bare solder pads or flat green PCB substrate that look completely normal somewhere else on a good board, those patches find a close match in the memory bank and earn a low anomaly score. Even a real defect covering `21` of `3,024` patches (`pcb1/057.JPG`, score `0.4334` vs threshold `0.4625`) can stay below the threshold if the exposed area looks locally normal.

### 18. Why did the post-hoc `896 px` test raise `capsules/039.JPG`'s score by `+0.0405`, and why is it labeled `post-hoc`?
`capsules/Data/Images/Anomaly/039.JPG` has a tiny defect covering only **`209 px`** (`0.0139%` of the image—just `2` of `3,456` patches at `672 px`). Re-extracting it at `896 px` shorter side gave a denser `64 x 96` patch grid, boosting its score by `+0.0278` on clean (`0.4767` → `0.5044`) and **`+0.0405`** on `brightness_1.5` (`0.4659` → `0.5063`), though still below seed 0's `0.5386` threshold. We strictly label it `post-hoc diagnosis only` because it ran after unsealing the test set and never alters our locked `672 px` baseline metrics.

### 19. Would you deploy this on a real factory line today, and how does the cost ratio change the verdict?
Not blindly as a standalone gate: `pcb1` averaged `8.7%` missed defects and `11.3%` false rejects (and collapsed under bright exposure or `blur_2.0`), while `capsules` averaged `21.7%` missed defects (swinging up to `38.0%` on seed 0) at `3.3%` false rejects. The verdict depends on the business cost ratio (`D17`): if a missed defect is far more expensive than a manual re-check (e.g., our `20:1` baseline assumption, with `5:1` and `100:1` sensitivity checks), you should lower the threshold to catch almost every defect and route flagged parts to a human inspector. In its current form, the system is best suited as a **human-in-the-loop triage tool** paired with strict camera lighting and focus monitoring.

### 20. What would you do in the next 2 weeks without touching the current test set?
First, I would collect more *good* validation images (especially for `capsules`, where `n=108` made thresholds swing) and add automated camera health checks for brightness and focus drift so the line alerts operators before blur or overexposure silently breaks the threshold. Second, using only train/val splits, I would test mild normal-only lighting/exposure normalization or light brightness augmentation inside the memory bank to fix `pcb1`'s sensitivity, plus a **WideResNet-50-2** comparison (`D06`) and a position-aware scoring check for missing PCB components. Third, I would evaluate higher training resolution (`896 px`) properly from scratch in a new pre-locked experiment on a fresh held-out batch—never tuning on the sealed Phase 3 test set.
