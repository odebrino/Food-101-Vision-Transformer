"""Cross two frozen encoders with two resize recipes on development photos only."""
import argparse
import csv
import sys
from pathlib import Path

import torch
from timm.data import create_transform, resolve_model_data_config

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from artifacts import FEATURES
from cache_features import extract
from checks.validation_checks import fold_hits
from models import DEIT, RESNET, build_classifier
from train_heads import preflight


def paired_counts(first, second):
    if first.shape != second.shape or first.dtype != torch.bool or second.dtype != torch.bool:
        raise ValueError("Expected paired correctness masks of the same shape.")
    return int((first & ~second).sum()), int((second & ~first).sum())


def report(label, first, second):
    left, right = paired_counts(first, second)
    print(f"{label} | first only {left}, second only {right}, net {left - right:+d}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache-dir", type=Path, default=FEATURES)
    args = parser.parse_args()
    torch.set_num_threads(1)
    base, _ = preflight(args.cache_dir)
    device = torch.device(base[DEIT]["feature_device"])
    if device.type == "cuda" and not torch.cuda.is_available():
        parser.error("Build a CPU cache to compare both recipes on CPU.")
    with Path("splits/manifest.csv").open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    models = {name: build_classifier(name, 10).to(device).eval() for name in base}
    config = resolve_model_data_config(models[DEIT].backbone)
    transform = create_transform(**config, is_training=False)
    print("Feature device", device, "| DeiT recipe", config)
    outcomes = {}
    for name, model in models.items():
        alternate = {}
        for split in ("train", "validation"):
            selected = [r for r in rows if r["split"] == split]
            data = extract(model, selected, transform, device)
            original = base[name][split]
            if (data["image_ids"] != original["image_ids"]
                    or not torch.equal(data["labels"], original["labels"])
                    or data["images_sha256"] != original["images_sha256"]):
                raise ValueError(f"{split} inputs changed between recipes.")
            alternate[split] = data
        for recipe, cache in (("ResNet", base[name]), ("DeiT", alternate)):
            hits = fold_hits(cache)
            outcomes[name, recipe] = hits
            print(f"{name} | {recipe} recipe | folds {hits.sum((1, 2)).tolist()} | "
                  f"{int(hits.sum())}/{hits.numel()} | {hits.sum().item()/hits.numel():.2%}")
        report(f"{name}, DeiT vs ResNet recipe", outcomes[name, "DeiT"], outcomes[name, "ResNet"])
    for recipe in ("ResNet", "DeiT"):
        report(f"{recipe} recipe, DeiT vs ResNet encoder", outcomes[DEIT, recipe], outcomes[RESNET, recipe])
    report("Each with its own recipe, DeiT vs ResNet", outcomes[DEIT, "DeiT"], outcomes[RESNET, "ResNet"])


if __name__ == "__main__":
    main()
