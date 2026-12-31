# CPU-Only Follow-Up Steps (No GPU Needed)

Because the raw VisA archive (`VisA_20220922.tar`) is not stored on this PC, run this **single CPU-only Kaggle cell** (uses **0 GPU hours**!) to grab the two per-product annotation files (`pcb1/image_anno.csv` and `capsules/image_anno.csv`) and regenerate **high-contrast binary white ground-truth masks** for failure cases #1, #2, #5, and #6.

## Steps
1. Open Kaggle → **Code** → **New Notebook**.
2. In the right sidebar **Settings**:
   - **Accelerator:** **`None`** (CPU only — zero GPU quota used!)
   - **Internet:** **`On`**
3. Paste and run this single cell:

```python
import shutil
import tarfile
import urllib.request
import zipfile
from pathlib import Path

import numpy as np
from PIL import Image

WORK = Path("/kaggle/working")
TAR_URL = "https://amazon-visual-anomaly.s3.us-west-2.amazonaws.com/VisA_20220922.tar"
TAR_PATH = WORK / "VisA_20220922.tar"
OUT_DIR = WORK / "followup_assets"
OUT_DIR.mkdir(parents=True, exist_ok=True)

TARGET_MEMBERS = {
    "pcb1/image_anno.csv",
    "capsules/image_anno.csv",
    "pcb1/Data/Masks/Anomaly/057.png",
    "pcb1/Data/Masks/Anomaly/048.png",
    "capsules/Data/Masks/Anomaly/039.png",
}

if not TAR_PATH.is_file():
    urllib.request.urlretrieve(TAR_URL, TAR_PATH)

with tarfile.open(TAR_PATH, mode="r:*") as tf:
    for m in tf.getmembers():
        clean = m.name.replace("\\", "/").lstrip("./")
        # Strip optional single top-level folder prefix (e.g., VisA_20220922/)
        parts = clean.split("/")
        suffix = "/".join(parts[1:]) if len(parts) > 2 else clean
        matched = clean if clean in TARGET_MEMBERS else (suffix if suffix in TARGET_MEMBERS else None)
        if matched is None:
            continue
        dst = OUT_DIR / matched.replace("/", "__")
        src_fh = tf.extractfile(m)
        if src_fh is None:
            continue
        if matched.endswith(".png"):
            with src_fh, Image.open(src_fh) as im:
                arr = (np.asarray(im.convert("L")) > 0).astype(np.uint8) * 255
                Image.fromarray(arr, mode="L").save(dst)
        else:
            with src_fh, dst.open("wb") as out_fh:
                shutil.copyfileobj(src_fh, out_fh)
        print("Saved:", dst.name)

zip_path = WORK / "followup_assets.zip"
with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
    for p in sorted(OUT_DIR.iterdir()):
        zf.write(p, arcname=p.name)
print("Ready to download:", zip_path, f"({zip_path.stat().st_size / 1024:.1f} KB)")
```

4. Download **`followup_assets.zip`** from `/kaggle/working/` and place it into `outputs/`.
5. Tell me it's there — I will run `src/defect_breakdown.py` on the real `per_image_scores.csv` and embed the visible binary white masks directly into `report/REPORT.md` / `report/REPORT.pdf` (without retraining or changing any baseline number).
