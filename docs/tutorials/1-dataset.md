# Step 1: Dataset Preparation

The self-contained script below downloads a lightweight subset (~120 real photos, ~35 MB total) from COCO `val2017` covering 7 common indoor/desk objects — making it easy to point your webcam at a cup, bottle, book, phone, laptop, or chair in Step 4 — and builds **both** task datasets from the exact same images:

1. **`data/detection/{train,val}/`** — Full scenes + COCO `annotations.json` (used for **both** multi-class detection and `ignore_dataset_mapping: true` object-only detection without modifying the dataset).
2. **`data/classification/{train,val}/<class>/`** — Cropped object ROI patches in `ImageFolder` layout for image classification (matching the cropped ROIs passed to the classifier during two-stage deployment).

---

## Download & Build Script

Save this script as `prepare_tutorial_dataset.py` inside `tutorial_workspace/`:

```python title="prepare_tutorial_dataset.py"
"""Download a compact (~35 MB) COCO subset and build detection and classification datasets."""

import concurrent.futures
import json
import random
import shutil
import urllib.request
import zipfile
from collections import defaultdict
from pathlib import Path
from typing import Any

from PIL import Image

ROOT = Path("./data")
DOWNLOADS = ROOT / "_downloads"
RAW_IMAGES = DOWNLOADS / "val2017_images"
ANN_JSON = DOWNLOADS / "instances_val2017.json"

TARGET_CLASSES = ["bed", "book", "bottle", "cell phone", "chair", "cup", "laptop"]
HF_ANN_URL = "https://huggingface.co/datasets/pcuenq/coco2017-instances/resolve/main/instances_val2017.json"
COCO_ANN_ZIP_URL = "http://images.cocodataset.org/annotations/annotations_trainval2017.zip"
COCO_IMG_BASE = "http://images.cocodataset.org/val2017"


def download_file(url: str, dest: Path, timeout: int = 60) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".part")
    req = urllib.request.Request(url, headers={"User-Agent": "vision-trains-tutorial/2.0"})
    with urllib.request.urlopen(req, timeout=timeout) as resp, open(tmp, "wb") as out:
        shutil.copyfileobj(resp, out)
    tmp.replace(dest)


def load_coco_annotations() -> dict[str, Any]:
    if not ANN_JSON.is_file():
        try:
            print("Downloading COCO val2017 annotations JSON...")
            download_file(HF_ANN_URL, ANN_JSON, timeout=60)
        except Exception:
            print("Mirror unavailable; downloading official COCO annotations zip...")
            zip_path = DOWNLOADS / "annotations_trainval2017.zip"
            download_file(COCO_ANN_ZIP_URL, zip_path, timeout=300)
            with zipfile.ZipFile(zip_path, "r") as zf:
                with zf.open("annotations/instances_val2017.json") as src, open(ANN_JSON, "wb") as dst:
                    shutil.copyfileobj(src, dst)
            zip_path.unlink(missing_ok=True)
    with open(ANN_JSON, encoding="utf-8") as f:
        return json.load(f)


def select_subset(coco: dict[str, Any], per_class: int = 20) -> dict[str, Any]:
    cat_by_name = {c["name"]: c for c in coco["categories"] if c["name"] in TARGET_CLASSES}
    target_ids = {c["id"] for c in cat_by_name.values()}
    id_to_name = {c["id"]: c["name"] for c in cat_by_name.values()}

    anns_by_img: dict[int, list[dict[str, Any]]] = defaultdict(list)
    imgs_by_cls: dict[str, set[int]] = defaultdict(set)
    for ann in coco["annotations"]:
        if ann.get("iscrowd", 0) or ann["category_id"] not in target_ids:
            continue
        if ann["bbox"][2] < 24 or ann["bbox"][3] < 24:
            continue
        anns_by_img[ann["image_id"]].append(ann)
        imgs_by_cls[id_to_name[ann["category_id"]]].add(ann["image_id"])

    rng = random.Random(42)
    selected: set[int] = set()
    for cls_name in sorted(TARGET_CLASSES, key=lambda name: len(imgs_by_cls[name])):
        candidates = sorted(imgs_by_cls[cls_name])
        rng.shuffle(candidates)
        already = sum(1 for img_id in selected if img_id in imgs_by_cls[cls_name])
        needed = max(0, per_class - already)
        for img_id in candidates:
            if needed <= 0:
                break
            if img_id not in selected:
                selected.add(img_id)
                needed -= 1

    img_lookup = {img["id"]: img for img in coco["images"] if img["id"] in selected}
    return {
        "images": sorted(img_lookup.values(), key=lambda x: x["id"]),
        "annotations": [ann for img_id in selected for ann in anns_by_img[img_id]],
        "categories": sorted(cat_by_name.values(), key=lambda c: c["id"]),
    }


def download_image(img_info: dict[str, Any]) -> bool:
    dest = RAW_IMAGES / img_info["file_name"]
    if dest.is_file() and dest.stat().st_size > 0:
        return True
    try:
        download_file(f"{COCO_IMG_BASE}/{img_info['file_name']}", dest, timeout=30)
        return True
    except Exception as exc:
        print(f"Skipping {img_info['file_name']}: {exc}")
        return False


def main() -> None:
    coco = load_coco_annotations()
    subset = select_subset(coco, per_class=20)

    print(f"Downloading {len(subset['images'])} images...")
    RAW_IMAGES.mkdir(parents=True, exist_ok=True)
    with concurrent.futures.ThreadPoolExecutor(max_workers=12) as pool:
        ok = sum(pool.map(download_image, subset["images"]))
    print(f"Downloaded {ok}/{len(subset['images'])} images.")

    images = [img for img in subset["images"] if (RAW_IMAGES / img["file_name"]).is_file()]
    rng = random.Random(42)
    rng.shuffle(images)
    n_val = max(1, int(len(images) * 0.2))
    splits = {"val": images[:n_val], "train": images[n_val:]}

    id_to_slug = {c["id"]: c["name"].replace(" ", "_") for c in subset["categories"]}
    anns_by_img: dict[int, list[dict[str, Any]]] = defaultdict(list)
    for ann in subset["annotations"]:
        anns_by_img[ann["image_id"]].append(ann)

    for task_dir in ("detection", "classification"):
        if (ROOT / task_dir).exists():
            shutil.rmtree(ROOT / task_dir)

    for split_name, split_imgs in splits.items():
        det_img_dir = ROOT / "detection" / split_name / "images"
        det_img_dir.mkdir(parents=True, exist_ok=True)

        split_anns: list[dict[str, Any]] = []
        for img_info in split_imgs:
            fname = img_info["file_name"]
            src = RAW_IMAGES / fname
            shutil.copy2(src, det_img_dir / fname)

            img_anns = anns_by_img[img_info["id"]]
            split_anns.extend(img_anns)

            # Crop ROI patches (>= 32x32) grouped into ImageFolder for classification
            with Image.open(src) as pil_im:
                rgb = pil_im.convert("RGB")
                im_w, im_h = rgb.size
                for ann in img_anns:
                    x, y, w, h = ann["bbox"]
                    if w < 32 or h < 32:
                        continue
                    x1, y1 = max(0, int(x)), max(0, int(y))
                    x2, y2 = min(im_w, int(x + w)), min(im_h, int(y + h))
                    if x2 - x1 < 24 or y2 - y1 < 24:
                        continue
                    cls_dir = ROOT / "classification" / split_name / id_to_slug[ann["category_id"]]
                    cls_dir.mkdir(parents=True, exist_ok=True)
                    rgb.crop((x1, y1, x2, y2)).save(cls_dir / f"{img_info['id']}_{ann['id']}.jpg", quality=90)

        # Save COCO annotations.json for detection
        with open(ROOT / "detection" / split_name / "annotations.json", "w", encoding="utf-8") as f:
            json.dump({"images": split_imgs, "annotations": split_anns, "categories": subset["categories"]}, f)

    print("Prepared both datasets under ./data/{detection,classification}!")


if __name__ == "__main__":
    main()
```

---

## Run & Inspect Dataset Metadata

Execute the script and verify class mappings and RGB channel statistics via CLI:

```bash
python prepare_tutorial_dataset.py

# Inspect class-to-index mappings
vision-trains get-output-mapping --dir-path ./data/classification/train
vision-trains get-output-mapping --dir-path ./data/detection/train

# Compute exact RGB mean & std (optional — you can paste these into preprocessing)
vision-trains compute-mean-and-std --dir-path ./data/classification/train
vision-trains compute-mean-and-std --dir-path ./data/detection/train
```

!!! tip "Expected label mappings"
    - **Classification** (0-indexed): `{'bed': 0, 'book': 1, 'bottle': 2, 'cell_phone': 3, 'chair': 4, 'cup': 5, 'laptop': 6}`
    - **Detection with class mapping** (1-indexed; `0` is background): `{'bottle': 1, 'cup': 2, 'chair': 3, 'bed': 4, 'laptop': 5, 'cell phone': 6, 'book': 7}`
    - **Detection with `ignore_dataset_mapping: true`**: `{'object': 0}` (every box collapses into a single class-agnostic `"object"` class)

Next: **[Step 2: Training Models](2-training.md)**.
