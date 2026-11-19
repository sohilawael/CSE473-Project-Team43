"""Build the Team T43 ImageNet subset (10 classes, 64x64 RGB) from raw ILSVRC-2012 files.

Usage (Kaggle notebook with the "imagenet-object-localization-challenge" data attached):
    python src/build_subset.py \
        --root /kaggle/input/imagenet-object-localization-challenge \
        --out  /kaggle/working/subset

Expected layout under --root (check with `ls`):
    ILSVRC/Data/CLS-LOC/train/<wnid>/*.JPEG
    ILSVRC/Data/CLS-LOC/val/ILSVRC2012_val_*.JPEG
    LOC_val_solution.csv          (ImageId,PredictionString; first token = wnid)

Pipeline (deterministic):
  1. files of each class are sorted by name
  2. open -> convert to RGB (handles grayscale / CMYK / palette / RGBA)
  3. resize short side to 64 (Lanczos), then centre-crop 64x64
  4. VAL = stratified 10 % of each class's training images (fixed seed), TRAIN = rest
  5. TEST = the 50 official ILSVRC-2012 validation images per class
"""
import argparse
import csv
import hashlib
import json
from collections import Counter
from pathlib import Path

import numpy as np
from PIL import Image

# ---- Team T43 assignment card: WordNet ID -> label number -------------------
CLASSES = {
    "n01498041": 0,  # stingray
    "n01824575": 1,  # coucal
    "n02013706": 2,  # limpkin
    "n02093647": 3,  # Bedlington terrier
    "n02093754": 4,  # Border terrier
    "n02927161": 5,  # butcher shop
    "n03394916": 6,  # French horn
    "n04116512": 7,  # rubber eraser
    "n04507155": 8,  # umbrella
    "n12267677": 9,  # acorn
}
NAMES = ["stingray", "coucal", "limpkin", "Bedlington terrier", "Border terrier",
         "butcher shop", "French horn", "rubber eraser", "umbrella", "acorn"]

# Offensive images found during inspection: add file names here (card disclaimer).
SKIP_FILES: set = set()

SIZE = 64
VAL_FRACTION = 0.10
SEED = 0


def load_64(path: Path, stats: Counter):
    """Open an image, convert to RGB, resize short side to SIZE, centre-crop SIZE x SIZE."""
    with Image.open(path) as im:
        stats[f"mode_{im.mode}"] += 1
        if im.format != "JPEG":
            stats[f"format_{im.format}"] += 1
        im = im.convert("RGB")
        w, h = im.size
        scale = SIZE / min(w, h)
        nw, nh = max(SIZE, round(w * scale)), max(SIZE, round(h * scale))
        im = im.resize((nw, nh), Image.LANCZOS)
        left, top = (nw - SIZE) // 2, (nh - SIZE) // 2
        im = im.crop((left, top, left + SIZE, top + SIZE))
        return np.asarray(im, dtype=np.uint8)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True, type=Path)
    ap.add_argument("--out", required=True, type=Path)
    args = ap.parse_args()

    train_dir = args.root / "ILSVRC" / "Data" / "CLS-LOC" / "train"
    val_dir = args.root / "ILSVRC" / "Data" / "CLS-LOC" / "val"
    val_csv = args.root / "LOC_val_solution.csv"
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "splits").mkdir(exist_ok=True)

    images, labels, names, split_of = [], [], [], []
    stats, rejected = Counter(), []
    per_class = {}

    # ---------- TRAIN + VAL (from training folders) ----------
    rng = np.random.default_rng(SEED)
    for wnid, lab in CLASSES.items():
        files = sorted(p for p in (train_dir / wnid).iterdir()
                       if p.suffix.lower() in (".jpeg", ".jpg") and p.name not in SKIP_FILES)
        good = []
        for p in files:
            try:
                arr = load_64(p, stats)
            except Exception as e:  # corrupted / unreadable file
                rejected.append({"file": p.name, "reason": repr(e)})
                continue
            good.append((p.name, arr))
        n = len(good)
        n_val = int(round(VAL_FRACTION * n))
        val_pos = set(rng.permutation(n)[:n_val].tolist())
        n_tr = 0
        for i, (name, arr) in enumerate(good):
            images.append(arr); labels.append(lab); names.append(f"train/{wnid}/{name}")
            split_of.append(1 if i in val_pos else 0)  # 0 = TRAIN, 1 = VAL
            n_tr += i not in val_pos
        per_class[wnid] = {"label": lab, "name": NAMES[lab], "found": len(files),
                           "train": n_tr, "val": n_val, "test": 0}

    # ---------- TEST (official val images of our classes) ----------
    with open(val_csv, newline="") as f:
        rows = list(csv.DictReader(f))
    test_items = sorted((r["ImageId"], r["PredictionString"].split()[0]) for r in rows
                        if r["PredictionString"].split()[0] in CLASSES)
    for image_id, wnid in test_items:
        p = val_dir / f"{image_id}.JPEG"
        if p.name in SKIP_FILES:
            continue
        try:
            arr = load_64(p, stats)
        except Exception as e:
            rejected.append({"file": p.name, "reason": repr(e)})
            continue
        images.append(arr); labels.append(CLASSES[wnid]); names.append(f"val/{image_id}.JPEG")
        split_of.append(2)  # 2 = TEST
        per_class[wnid]["test"] += 1

    X = np.stack(images)
    y = np.array(labels, dtype=np.int64)
    s = np.array(split_of, dtype=np.int8)
    np.savez_compressed(args.out / "subset_64.npz", images=X, labels=y, split=s,
                        names=np.array(names))
    for nm, code in (("train", 0), ("val", 1), ("test", 2)):
        np.save(args.out / "splits" / f"{nm}_idx.npy", np.where(s == code)[0])

    sha = hashlib.sha256((args.out / "subset_64.npz").read_bytes()).hexdigest()
    # hash of the pixel content itself (independent of npz compression details)
    content_sha = hashlib.sha256(X.tobytes() + y.tobytes() + s.tobytes()).hexdigest()
    report = {"per_class": per_class, "mode_stats": dict(stats), "rejected": rejected,
              "totals": {k: int((s == v).sum()) for k, v in
                         (("train", 0), ("val", 1), ("test", 2))},
              "resize": f"short side -> {SIZE} (Lanczos), centre crop {SIZE}x{SIZE}",
              "seed": SEED, "npz_sha256": sha, "content_sha256": content_sha}
    (args.out / "dataset_report.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report["totals"]), "content_sha256:", content_sha)
    print("rejected:", len(rejected), "| modes:", dict(stats))


if __name__ == "__main__":
    main()
