# RESEARCH.md — Verified Facts, Links, and APIs

Verified on: **2026-12-29**

## 1. VisA Dataset

- **Official repository:** https://github.com/amazon-science/spot-diff (commit noted in brief: `2a692ab` — to be double-checked inside Phase 1 when fetching `1cls.csv`).
- **Paper:** *SPot-the-Difference Self-Supervised Pre-training for Anomaly Detection and Segmentation* (ECCV 2022, Zou et al.).
  - arXiv: https://arxiv.org/abs/2207.14315
- **Direct archive download (AWS Open Data):**
  - URL: `https://amazon-visual-anomaly.s3.us-west-2.amazonaws.com/VisA_20220922.tar`
  - Registry listing: https://registry.opendata.aws/amazon-visual-anomaly/ (also `s3://amazon-visual-anomaly/`)
  - Expected size: ~1.8 GB (contains 12 industrial product categories; we extract only `pcb1` and `capsules`).
- **Licence:**
  - **Official repo / AWS Open Data:** **CC BY 4.0** (Creative Commons Attribution 4.0 International — https://creativecommons.org/licenses/by/4.0/). Allows sharing and adaptation with attribution.
  - **Discrepancy noted:** Anomalib's documentation (https://anomalib.readthedocs.io/en/latest/markdown/guides/reference/data/image/visa.html) lists VisA as **CC BY-NC-SA 4.0** (NonCommercial-ShareAlike).
  - **Project policy:** Report the official repository's `LICENSE-DATASET` text in Phase 1 and explicitly note the Anomalib documentation discrepancy in the final report.
- **Official one-class split file:** `split_csv/1cls.csv` (do **not** use `2cls_*`, which put defective images in training).
  - Expected counts (from `1cls.csv`, to be verified against extracted images in Phase 1):
    - `pcb1`: 904 train (good), 100 test (good), 100 test (defective) — total 1,104.
    - `capsules`: 542 train (good), 60 test (good), 100 test (defective) — total 702.

## 2. Pretrained Model: DINOv2 ViT-S/14

- **Identifier in `timm`:** `vit_small_patch14_dinov2.lvd142m`
  - Model card: https://huggingface.co/timm/vit_small_patch14_dinov2.lvd142m
- **Weights / Architecture Licence:** **Apache License 2.0** (permissive; allows commercial and research use with attribution and licence notice).
- **Important `timm` API details verified (2026-12-29):**
  - Default input size is `518 x 518`, but we want rectangular aspect-preserving inputs with shorter side ~672 px and both sides multiples of 14.
  - Pass **`dynamic_img_size=True`** to `timm.create_model("vit_small_patch14_dinov2.lvd142m", pretrained=True, dynamic_img_size=True)` so `timm` interpolates positional embeddings automatically for any H, W divisible by 14.
  - Use **`model.forward_features(x)`** to get unpooled tokens of shape `(B, num_prefix_tokens + H_p * W_p, 384)`.
  - Slice off prefix tokens using **`model.num_prefix_tokens`** (1 for vanilla DINOv2 CLS token; 5 if using a `reg4` register variant).
  - Note: Phase 1/2 notebooks will print the installed `timm` version, actual `model.num_prefix_tokens`, and exact tensor shapes on the first smoke test.
  - Patch size: `14 x 14`. Embedding dimension: `384`.
- **Optional comparison model:** WideResNet-50-2 (`wide_resnet50_2`, ImageNet pretrained, `layer2` + `layer3` features) — deferred until primary DINOv2 baseline completes Phases 2–4 cleanly.

## 3. Kaggle Free Tier & Current Limits (verified 2026-12-29)

- **Official platform docs:** https://www.kaggle.com/docs/notebooks (note: exact weekly quota/reset numbers below come from current web summaries and should be confirmed on the user's Kaggle Settings/Quota screen in Phase 1).
- **Hardware:**
  - **P100 retired:** Kaggle retired the single NVIDIA Tesla P100 on **September 15, 2026**.
  - **Current free GPU:** **`GPU T4 x2`** (two separate NVIDIA T4 cards, 16 GB VRAM each, ~15 GB usable per card; not pooled into 32 GB). We will use a single T4 (`cuda:0`) unless clearly needed.
  - CPU/RAM: ~4 CPU cores and ~29 GB system RAM per session (confirm inside Phase 1 notebook).
- **Quota & Session Limits:**
  - **Weekly GPU quota:** ~**30 GPU hours/week** (reported reset Saturday 00:00 UTC; `T4 x2` counts 1:1 per wall-clock hour).
  - **Max session length:** **12 hours** (interactive or background `Save & Run All`).
- **Verification Requirement:**
  - **SMS phone verification** is required in Kaggle Settings to unlock free GPU access and internet access inside notebooks.
- **Key Kaggle UI workflow (confirm against user's screen in Phase 1):**
  - Code -> New Notebook -> File -> Import Notebook -> upload `.ipynb`
  - Right sidebar Settings -> Accelerator: **GPU T4 x2**; Internet: **On**
  - Test with `SMOKE_TEST = True`, then switch to `False` and use **Save Version -> Save & Run All**
  - Download outputs from version **Output** tab
  - Chain outputs to next notebook via **Add Input -> Your Work**

## 4. Python Environment Policy

- **Verified Kaggle environment (from Phase 1 full run `data_summary.json`, 2026-12-31):**
  - Hardware: `Tesla T4` x 2 (`gpu_count: 2`), `14.56 GB` usable VRAM per card, `4` CPUs, `31.35 GB` system RAM.
  - Python `3.13.16`, `torch 2.11.0+cu130`, `torchvision 0.26.0+cu130`, `timm 1.0.30`, `numpy 2.1.3`, `scipy 1.16.3`, `pandas 2.3.3`, `matplotlib 3.10.0`, `pillow 13.0.0`, `imagehash 4.3.2`, `pyyaml 6.0.3`.
  - Archive verified: `VisA_20220922.tar` (`1,929,840,640` bytes), SHA-256 `2eb8690c803ab37de0324772964100169ec8ba1fa3f7e94291c9ca673f40f362`.
  - `LICENSE-DATASET` confirmed `CC BY 4.0` (Attribution 4.0 International); `image_anno.csv` is **not** included inside the `.tar`.

- Do **not** upgrade Kaggle's preinstalled PyTorch (`torch` / `torchvision`).
- In Phase 1/2 notebooks, print installed versions of `python`, `torch`, `torchvision`, `timm`, `numpy`, `scipy`, `scikit-learn`, `Pillow`, `PyYAML`, `imagehash` (if used) and save them next to every result.
- Install only missing lightweight packages with pinned versions (e.g., `imagehash` for perceptual hashing if not preinstalled on Kaggle).
