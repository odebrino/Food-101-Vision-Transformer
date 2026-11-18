"""Validate cached Food-101 features and train linear classifiers."""

import argparse
import csv
import hashlib
import json
import tempfile
from collections import Counter
from pathlib import Path
from time import perf_counter

import torch

from metrics import classification_scores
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


def train_head(name, cache, classes):
    torch.manual_seed(42)
    shuffle = torch.Generator().manual_seed(42)
    head = torch.nn.Linear(WIDTHS[name], len(classes))
    optimizer = torch.optim.AdamW(head.parameters(), lr=0.001, weight_decay=0.01)
    train = cache["train"]
    validation = cache["validation"]
    history = []
    best_accuracy = -1.0
    start = perf_counter()
    for epoch in range(1, 6):
        head.train()
        indices = torch.randperm(len(train["labels"]), generator=shuffle)
        for batch in indices.split(16):
            optimizer.zero_grad()
            scores = head(train["features"][batch])
            loss = torch.nn.functional.cross_entropy(scores, train["labels"][batch])
            if not torch.isfinite(loss):
                raise ValueError(f"{name}: non-finite training loss at epoch {epoch}.")
            loss.backward()
            optimizer.step()

        head.eval()
        with torch.no_grad():
            predictions = head(validation["features"]).argmax(1)
            metrics = classification_scores(validation["labels"].tolist(), predictions.tolist())
        history.append({"epoch": epoch, **metrics})
        if metrics["accuracy"] > best_accuracy:
            best_accuracy = metrics["accuracy"]
            best_epoch = epoch
            best_weights = {key: tensor.clone() for key, tensor in head.state_dict().items()}
        print(f"{name} epoch {epoch}: validation accuracy {metrics['accuracy']:.1%}")

    return {
        "model": name,
        "manifest_sha256": cache["manifest_sha256"],
        "classes": classes,
        "head_state_dict": best_weights,
        "selected_epoch": best_epoch,
        "validation_accuracy": best_accuracy,
        "validation_history": history,
        "training_seconds": perf_counter() - start,
        "device": "cpu",
        "torch_version": str(torch.__version__),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check-only", action="store_true", help="Validate both caches and exit before training.")
    args = parser.parse_args()
    torch.set_num_threads(min(4, torch.get_num_threads()))
    caches, classes = preflight()
    if args.check_only:
        print("Preflight passed. No training steps performed.")
        return

    output = Path("local-data/checkpoints")
    output.mkdir(parents=True, exist_ok=True)
    for name, cache in caches.items():
        checkpoint = train_head(name, cache, classes)
        with tempfile.TemporaryDirectory(dir=output) as staging:
            path = Path(staging) / f"{name}.pt"
            torch.save(checkpoint, path)
            path.replace(output / path.name)
        print(f"{name}: saved epoch {checkpoint['selected_epoch']} to {output / path.name}")


if __name__ == "__main__":
    main()
