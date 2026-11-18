"""Validate cached Food-101 features and train linear classifiers."""

import argparse
import csv
import hashlib
import json
from collections import Counter
from pathlib import Path

import torch

from models import DEIT, RESNET

WIDTHS = {DEIT: 192, RESNET: 512}
PER_CLASS = {"train": 100, "validation": 25}


def validate_cache(cache, name, rows, digest):
    if cache["manifest_sha256"] != digest or cache["model"] != name:
        raise ValueError(f"{name}: unexpected model or manifest fingerprint.")
    for split, per_class in PER_CLASS.items():
        records = [row for row in rows if row["split"] == split]
        ids = [row["image_id"] for row in records]
        labels = [int(row["label"]) for row in records]
        if Counter(labels) != {label: per_class for label in range(10)}:
            raise ValueError(f"{split}: unexpected per-class counts.")
        data = cache[split]
        if data["image_ids"] != ids or data["labels"].dtype != torch.long or data["labels"].tolist() != labels:
            raise ValueError(f"{name}/{split}: image IDs or labels differ from manifest order.")
        features = data["features"]
        if features.shape != (len(ids), WIDTHS[name]) or features.dtype != torch.float32:
            raise ValueError(f"{name}/{split}: unexpected feature shape or dtype.")
        if not torch.isfinite(features).all():
            raise ValueError(f"{name}/{split}: non-finite features.")


def preflight():
    manifest = Path("splits/manifest.csv")
    digest = hashlib.sha256(manifest.read_bytes()).hexdigest()
    with manifest.open() as stream:
        rows = list(csv.DictReader(stream))
    classes = json.loads(Path("splits/classes.json").read_text())
    if [entry["label"] for entry in classes] != list(range(10)):
        raise ValueError("Expected ten ordered labels.")
    if len({row["image_id"] for row in rows}) != len(rows):
        raise ValueError("Duplicate image ID in the split manifest.")
    for row in rows:
        label = int(row["label"])
        if not 0 <= label < 10 or row["class_name"] != classes[label]["class_name"]:
            raise ValueError(f"Manifest class mismatch for {row['image_id']}.")
    caches = {}
    for name in WIDTHS:
        path = Path("local-data/features") / f"{name}.pt"
        cache = torch.load(path, map_location="cpu", weights_only=True)
        validate_cache(cache, name, rows, digest)
        caches[name] = cache
        print(f"{name}: verified 1,000 training and 250 validation vectors ({WIDTHS[name]} features).")
    return caches, classes
