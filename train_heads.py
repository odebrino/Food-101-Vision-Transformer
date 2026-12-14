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

from artifacts import FEATURES, HEADS, new_run, verify_reference
from cache_features import cache_digest, fingerprint, image_digest
from metrics import classification_scores
from models import DEIT, RESNET, image_transform

WIDTHS = {DEIT: 192, RESNET: 512}
PER_CLASS = {"train": 100, "validation": 25}


def validate_cache(cache, name, rows, digest):
    if cache["manifest_sha256"] != digest or cache["model"] != name:
        raise ValueError(f"{name}: unexpected model or manifest fingerprint.")
    if cache.get("feature_device") not in {"cpu", "cuda"}:
        raise ValueError(f"{name}: rebuild legacy features with cache_features.py.")
    if cache.get("provenance") != fingerprint(name, image_transform()):
        raise ValueError(f"{name}: weights, software or preprocessing changed. Rebuild the cache.")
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
        if data.get("images_sha256") != image_digest(records):
            raise ValueError(f"{name}/{split}: source images changed.")
    if cache.get("cache_sha256") != cache_digest(cache):
        raise ValueError(f"{name}: cached rows or metadata changed.")


def preflight(cache_dir=FEATURES):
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
        path = cache_dir / f"{name}.pt"
        cache = torch.load(path, map_location="cpu", weights_only=True)
        validate_cache(cache, name, rows, digest)
        caches[name] = cache
        print(f"{name}: verified 1,000 training and 250 validation vectors ({WIDTHS[name]} features).")
    if len({c["feature_device"] for c in caches.values()}) != 1:
        raise ValueError("Both feature caches must use the same device.")
    return caches, classes


def fit_epochs(train_x, train_y, held_x, seed, epochs):
    """Yield the live head and its held-out predictions after each epoch."""
    torch.manual_seed(seed)
    # Head widths differ, so use a separate generator for the common batch order.
    shuffle = torch.Generator().manual_seed(seed)
    head = torch.nn.Linear(train_x.shape[1], 10)
    optimizer = torch.optim.AdamW(head.parameters(), lr=0.001, weight_decay=0.01)
    for epoch in range(1, epochs + 1):
        head.train()
        for batch in torch.randperm(len(train_y), generator=shuffle).split(16):
            optimizer.zero_grad()
            loss = torch.nn.functional.cross_entropy(head(train_x[batch]), train_y[batch])
            if not torch.isfinite(loss):
                raise ValueError(f"Non-finite training loss at epoch {epoch}.")
            loss.backward()
            optimizer.step()

        head.eval()
        with torch.no_grad():
            predictions = head(held_x).argmax(1)
        yield head, predictions


def train_head(name, cache, classes, seed=42, *, verbose=True):
    train = cache["train"]
    validation = cache["validation"]
    history = []
    best_accuracy = -1.0
    start = perf_counter()
    steps = fit_epochs(train["features"], train["labels"], validation["features"], seed, 5)
    for epoch, (head, predictions) in enumerate(steps, start=1):
        metrics = classification_scores(validation["labels"].tolist(), predictions.tolist())
        history.append({"epoch": epoch, **metrics})
        # Retain the earlier epoch on a validation tie.
        if metrics["accuracy"] > best_accuracy:
            best_accuracy = metrics["accuracy"]
            best_epoch = epoch
            best_weights = {key: tensor.clone() for key, tensor in head.state_dict().items()}
        if verbose:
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
        "seed": seed,
        "cache_sha256": cache["cache_sha256"],
        "feature_device": cache["feature_device"],
        "provenance": cache["provenance"],
        "torch_version": str(torch.__version__),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check-only", action="store_true", help="Validate both caches and exit before training.")
    parser.add_argument("--cache-dir", type=Path, default=FEATURES)
    parser.add_argument("--run-dir", type=Path, help="New directory for this training run.")
    args = parser.parse_args()
    torch.set_num_threads(min(4, torch.get_num_threads()))
    if HEADS.exists():
        verify_reference()
    caches, classes = preflight(args.cache_dir)
    if args.check_only:
        print("Preflight passed. No training steps performed.")
        return

    output = new_run(args.run_dir, "train") / "checkpoints"
    output.mkdir()
    print(f"New checkpoints: {output}")
    for name, cache in caches.items():
        checkpoint = train_head(name, cache, classes)
        with tempfile.TemporaryDirectory(dir=output) as staging:
            path = Path(staging) / f"{name}.pt"
            torch.save(checkpoint, path)
            path.replace(output / path.name)
        print(f"{name}: saved epoch {checkpoint['selected_epoch']} to {output / path.name}")


if __name__ == "__main__":
    main()
