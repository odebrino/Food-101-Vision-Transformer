"""Evaluate the two selected Food-101 classifiers on the shared test split."""

import argparse
import csv
import hashlib
import json
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory

import torch

from artifacts import HEADS, new_output, sha256, verify_reference
from cache_features import fingerprint
from image_batches import load_batch
from metrics import classification_scores
from models import DEIT, RESNET, build_classifier, image_transform


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto",
                        help="Evaluation device. Auto uses CUDA when available.")
    parser.add_argument("--output", type=Path, help="New CSV path. Existing files are protected.")
    parser.add_argument("--checkpoint-dir", type=Path, default=HEADS,
                        help="Use the supplied heads or a training run’s checkpoints directory.")
    args = parser.parse_args()
    if args.checkpoint_dir.resolve() == HEADS.resolve():
        verify_reference()
    output = new_output(args.output, "evaluate", "test_predictions.csv")
    device_name = args.device
    if device_name == "auto":
        device_name = "cuda" if torch.cuda.is_available() else "cpu"
    elif device_name == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA was requested but is unavailable.")
    device = torch.device(device_name)

    manifest = Path("splits/manifest.csv")
    digest = hashlib.sha256(manifest.read_bytes()).hexdigest()
    classes = json.loads(Path("splits/classes.json").read_text())
    with manifest.open() as stream:
        rows = [row for row in csv.DictReader(stream) if row["split"] == "test"]
    labels = [int(row["label"]) for row in rows]
    if Counter(labels) != {label: 250 for label in range(10)}:
        raise ValueError("Expected 250 test images in each of the ten classes.")

    torch.set_num_threads(min(4, torch.get_num_threads()))
    transform = image_transform()
    models = {}
    for name in (DEIT, RESNET):
        path = args.checkpoint_dir / f"{name}.pt"
        saved = torch.load(path, map_location="cpu", weights_only=True)
        if saved["manifest_sha256"] != digest or saved["classes"] != classes or saved["model"] != name:
            raise ValueError(f"{name}: checkpoint and test manifest must match.")
        if "provenance" in saved and saved["provenance"] != fingerprint(name, transform):
            raise ValueError(f"{name}: checkpoint provenance differs from current settings.")
        print(f"Head {path} (SHA-256 {sha256(path)})")
        model = build_classifier(name, len(classes))
        model.head.load_state_dict(saved["head_state_dict"])
        models[name] = model.to(device).eval()
        print(f"Loaded {name} epoch {saved['selected_epoch']} on {device}.")

    predictions = {name: [] for name in models}
    for start in range(0, len(rows), 16):
        batch = rows[start:start + 16]
        images, _ = load_batch(batch, transform, device)
        # Give both models the same batch of test images.
        for name, model in models.items():
            scores = model(images)
            if scores.shape != (len(batch), len(classes)) or not torch.isfinite(scores).all():
                raise ValueError(f"{name}: invalid scores for batch starting at {start}.")
            predictions[name].extend(scores.argmax(1).tolist())

    for name, guesses in predictions.items():
        metrics = classification_scores(labels, guesses)
        correct = sum(actual == guess for actual, guess in zip(labels, guesses, strict=True))
        print(f"{name}: {correct}/{len(rows)}, accuracy {metrics['accuracy']:.2%}, "
              f"macro F1 {metrics['macro_f1']:.2%}")

    with TemporaryDirectory(dir=output.parent) as staging:
        path = Path(staging) / output.name
        with path.open("w", newline="") as stream:
            writer = csv.writer(stream)
            writer.writerow(["image_id", "true_label", *models])
            writer.writerows(zip((row["image_id"] for row in rows), labels,
                                 *predictions.values(), strict=True))
        output.hardlink_to(path)
    print(f"Predictions: {output}")


if __name__ == "__main__":
    main()
