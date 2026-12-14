"""Find exact RGB duplicates and rescore saved predictions without fitting."""
import argparse
import csv
import hashlib
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from PIL import Image

ROOT = Path(__file__).resolve().parents[1]


def pixel_key(path):
    with Image.open(path) as source:
        image = source.convert("RGB")
        return image.size, hashlib.sha256(image.tobytes()).digest()


def redundant_test_ids(groups):
    removed = set()
    for group in groups:
        test = sorted(row["image_id"] for row in group if row["split"] == "test")
        # A development copy excludes every test copy. Otherwise retain the first.
        removed.update(test if len(group) > len(test) else test[1:])
    return removed


def read_csv(path):
    with path.open(newline="") as stream:
        return list(csv.DictReader(stream))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--images", type=Path, default=ROOT / "local-data/food-101/images")
    args = parser.parse_args()
    rows = read_csv(ROOT / "splits/manifest.csv")
    if len({r["image_id"] for r in rows}) != len(rows):
        raise ValueError("Duplicate manifest ID.")
    paths = [args.images / (row["image_id"] + ".jpg") for row in rows]
    groups = defaultdict(list)
    with ThreadPoolExecutor(max_workers=4) as pool:
        for row, key in zip(rows, pool.map(pixel_key, paths), strict=True):
            groups[key].append(row)
    repeated = [group for group in groups.values() if len(group) > 1]
    print(f"{len(rows):,} distinct IDs, {len(groups):,} distinct decoded RGB images.")
    counts = Counter()
    for group in repeated:
        signature = tuple(sorted(r["split"] for r in group))
        counts[signature] += 1
        print(" = ".join(f"{r['split']} {r['image_id']}" for r in group))
    print("Repeated groups by split:", dict(counts))
    removed = redundant_test_ids(repeated)
    test = [r for r in rows if r["split"] == "test"]
    saved = read_csv(ROOT / "local-data/test_predictions.csv")
    for image, row in zip(test, saved, strict=True):
        if (image["image_id"], image["label"]) != (row["image_id"], row["true_label"]):
            raise ValueError("Prediction and manifest disagree.")
    retained = [r for r in saved if r["image_id"] not in removed]
    for subset, records in (("Official", saved), ("Filtered", retained)):
        for name in ("deit_tiny_patch16_224.fb_in1k", "resnet18"):
            correct = sum(row[name] == row["true_label"] for row in records)
            print(f"{subset} {name}: {correct}/{len(records)}")
    print("Scoring sensitivity only. Both heads are unchanged.")


if __name__ == "__main__":
    main()
