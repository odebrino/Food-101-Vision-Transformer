"""Reproduce the per-dish comparison from the paired CPU predictions."""

import csv
import json
from collections import Counter
from pathlib import Path

from metrics import classification_scores


ROOT = Path(__file__).resolve().parent


def main():
    classes = json.loads((ROOT / "splits/classes.json").read_text(encoding="utf-8"))
    with (ROOT / "splits/manifest.csv").open(newline="", encoding="utf-8") as stream:
        test = [row for row in csv.DictReader(stream) if row["split"] == "test"]
    with (ROOT / "local-data/test_predictions.csv").open(newline="", encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))

    labels = [int(row["label"]) for row in test]
    if Counter(labels) != {label: 250 for label in range(10)}:
        raise ValueError("Expected 250 test photos for each of ten labels.")
    for image, row in zip(test, rows, strict=True):
        if image["image_id"] != row["image_id"] or image["label"] != row["true_label"]:
            raise ValueError(f"Prediction and manifest disagree at {image['image_id']}.")

    deit = [int(row["deit_tiny_patch16_224.fb_in1k"]) for row in rows]
    resnet = [int(row["resnet18"]) for row in rows]
    for name, guesses in (("DeiT-Tiny", deit), ("ResNet-18", resnet)):
        scores = classification_scores(labels, guesses)
        print(f"{name}: accuracy {scores['accuracy']:.2%}, macro F1 {scores['macro_f1']:.2%}")

    # The two single-model wins determine the paired accuracy difference.
    by_label = [Counter() for _ in classes]
    for label, transformer, cnn in zip(labels, deit, resnet, strict=True):
        by_label[label][transformer == label, cnn == label] += 1

    print(f"{'Dish':20} {'DeiT':>6} {'ResNet':>7} {'Gap':>6} {'DeiT only':>10} {'ResNet only':>12}")
    total = sum(by_label, Counter())
    names = [entry["class_name"].replace("_", " ") for entry in classes]
    for name, counts in zip(names + ["Total"], by_label + [total], strict=True):
        both = counts[True, True]
        left = counts[True, False]
        right = counts[False, True]
        print(f"{name:20} {both + left:6} {both + right:7} {left - right:+6} {left:10} {right:12}")
    print(f"Both correct: {total[True, True]}. Both wrong: {total[False, False]}.")


if __name__ == "__main__":
    main()
