# Plain-English Guide to This Project

This page explains the entire project without jargon so you can understand — and explain to anyone else — what we are building and why every rule exists.

## What Are We Building?

We are building a visual inspection system for two factory products from the **VisA** dataset:
- **`pcb1`** — a printed circuit board (flat, consistent layout).
- **`capsules`** — small capsules grouped in varying positions (harder because defects are tiny and parts move around).

The twist: the system learns **only from good (defect-free) parts**. It never gets to study defective examples during training.

---

## Key Terms (in Simple English)

1. **Anomaly detection:** Spotting anything that looks unusual compared to normal examples. Instead of teaching the computer what every possible scratch, crack, or missing piece looks like, we teach it what *normal* looks like and flag anything different.
2. **Frozen pretrained model:** A neural network (`DINOv2 ViT-S/14`) that has already learned how to see shapes, textures, and patterns from millions of general photos. "Frozen" means we do **not** change or retrain its weights — we just use it as a reliable camera-to-numbers translator.
3. **Features:** The lists of numbers the pretrained model outputs for each small square (**patch**) of an image (here, 14×14 pixels per patch). Good patches of similar parts produce similar feature numbers; a scratch or dent produces different numbers.
4. **Memory bank:** A compact collection (subset) of normal patch features saved from our training images. When a new photo arrives, we compare every patch in the new photo to its closest match in the memory bank. If the distance to the closest normal patch is big, that patch looks suspicious. (We shrink the memory bank using a smart subset method called a *coreset* so it fits easily on Kaggle's free GPU.)
5. **Anomaly score:** One number summarizing how unusual a whole image is. We take the average distance of the **top 1% most unusual patches**. Higher score = more likely defective.
6. **Threshold:** The cut-off line between **PASS** and **REJECT**. If an image's score is *above* the threshold, we reject the part.
7. **Validation vs. Test:**
   - **Train (good only):** Builds the memory bank.
   - **Validation (good only):** Helps us pick the threshold (for example, rejecting about 5% of normal parts). We *never* put defective images here.
   - **Test (good + defective):** Stays **sealed** in a locked box until Phase 3. We only open it once at the end to measure honest, real-world performance.
8. **Data leakage:** Accidentally letting information from the test set sneak into training, model choices, or threshold selection (for example, duplicate photos appearing in both train and test, or peeking at test scores to tweak settings). Leakage makes a model look much better on paper than it is in a real factory.
9. **AUROC (Area Under the ROC Curve):** A score from 0.5 (random guessing) to 1.0 (perfect separation) measuring how well the anomaly scores rank defective parts higher than good parts, *across all possible thresholds*. It tells you if the detector can tell them apart, even before choosing a cut-off.
10. **False reject (wrongly rejected good part):** A good part that scores above the threshold and gets thrown out by mistake (costs wasted material / extra human checks).
11. **Missed defect (escaped bad part):** A defective part that scores at or below the threshold and slips through as PASS (costs customer returns, safety issues, or warranty claims).

---

## How the 5 Phases Work

- **Phase 0 (Now):** Verify facts, create rules/docs/config, agree on the plan.
- **Phase 1 (Data Check):** Download VisA on Kaggle, verify counts/licence, build 3 fixed train/val splits, audit for duplicate or near-duplicate photos, and check for hidden shortcuts (like lighting differences between good and bad).
- **Phase 2 (Baseline):** Build the memory bank on train-good only, score validation-good only, pick the threshold, and **lock** `config_locked.yaml` with a fingerprint (SHA-256).
- **Phase 3 (Honest Measurement):** Unseal the test set, score all 3 seeds once, compute AUROC / missed defects / false rejects with spread and confidence intervals, and double-check all math with a second script.
- **Phase 4 (Try to Break It):** Darken, brighten, and blur the test images with the threshold frozen. Inspect 5–8 real failure cases visually and explain why each failed.
- **Phase 5 (Report & Verdict):** Decide whether each product is ready for a factory line today (or only a supervised trial), write a day-by-day 2-week improvement plan, generate the final PDF report, README, and viva prep guide.
