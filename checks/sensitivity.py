"""Refit the same two heads across ten seeds and compare with frozen evidence."""
import argparse
import csv
import os
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from artifacts import FEATURES, HEADS, PREDICTIONS, new_output, verify_reference
from image_batches import load_batch
from metrics import classification_scores
from models import DEIT, build_classifier, image_transform
from train_heads import WIDTHS, preflight, train_head

SEEDS = range(42, 52)
PORTABLE_ATOL = 0.0002


def check_head(saved, fitted, mode):
    for field in ("model", "classes", "manifest_sha256", "selected_epoch"):
        if fitted[field] != saved[field]:
            raise ValueError(f"Seed 42 differs from the original {field}.")
    expected = saved["head_state_dict"]
    actual = fitted["head_state_dict"]
    if expected.keys() != actual.keys():
        raise ValueError("Unexpected head parameters.")
    differences = []
    for key, tensor in actual.items():
        ref = expected[key]
        if tensor.shape != ref.shape or tensor.dtype != ref.dtype:
            raise ValueError(f"Invalid parameter layout: {key}")
        delta = (tensor - ref).abs()
        if not torch.isfinite(delta).all():
            raise ValueError(f"Nonfinite difference for {key}")
        differences.append(delta.max().item())
    error = max(differences)
    limit = 0 if mode == "exact" else PORTABLE_ATOL
    print(f"{saved['model']} seed 42, epoch {fitted['selected_epoch']}, "
          f"max absolute parameter difference {error:.9g}, limit {limit}")
    if error > limit:
        raise ValueError(f"Head differs beyond {mode} tolerance.")
    return error


def read_rows(path):
    with path.open(newline="") as stream:
        return list(csv.DictReader(stream))


@torch.inference_mode()
def test_features(name, rows):
    model = build_classifier(name, 10).eval()
    transform = image_transform()
    vectors = []
    for start in range(0, len(rows), 16):
        batch, _ = load_batch(rows[start:start + 16], transform, "cpu")
        vectors.append(model.extract_features(batch))
    return vectors


def run(cache_dir, mode, output):
    verify_reference()
    caches, classes = preflight(cache_dir)
    device = caches[DEIT]["feature_device"]
    if mode == "auto":
        mode = "exact" if device == "cuda" else "portable"
    print(f"Feature device {device}, evaluation on CPU, verification {mode}")
    rows = [r for r in read_rows(Path("splits/manifest.csv")) if r["split"] == "test"]
    reference = read_rows(PREDICTIONS)
    for row, saved in zip(rows, reference, strict=True):
        if row["image_id"] != saved["image_id"] or row["label"] != saved["true_label"]:
            raise ValueError("Reference predictions do not match the test manifest.")
    truth = torch.tensor([int(row["label"]) for row in rows])
    result = {s: {"seed": s} for s in SEEDS}

    for name in WIDTHS:
        baseline = torch.load(HEADS / f"{name}.pt", map_location="cpu", weights_only=True)
        fitted = {seed: train_head(name, caches[name], classes, seed, verbose=False) for seed in SEEDS}
        check_head(baseline, fitted[42], mode)
        vectors = test_features(name, rows)
        prefix = "deit" if name == DEIT else "resnet"
        head = torch.nn.Linear(WIDTHS[name], len(classes)).eval()
        with torch.no_grad():
            for seed, checkpoint in fitted.items():
                head.load_state_dict(checkpoint["head_state_dict"])
                guesses = torch.cat([head(x).argmax(1) for x in vectors])
                if seed == 42:
                    changes = sum(int(r[name]) != g for r, g in zip(reference, guesses.tolist(), strict=True))
                    print(f"{name} seed 42 prediction differences: {changes}/{len(rows)}")
                    if changes:
                        raise ValueError("CPU labels changed. Inspect the cache and reference files.")
                correct = guesses == truth
                scores = classification_scores(truth.tolist(), guesses.tolist())
                result[seed].update({
                    prefix + "_epoch": checkpoint["selected_epoch"],
                    prefix + "_correct": int(correct.sum()),
                    prefix + "_bread": int(correct[truth == 8].sum()),
                    prefix + "_macro_f1": round(100 * scores["macro_f1"], 4),
                })

    for row in result.values():
        row["gap_pp"] = round(100 * (row["deit_correct"] - row["resnet_correct"]) / len(rows), 2)
        row["bread_gap_count"] = row["deit_bread"] - row["resnet_bread"]
    with output.open("x", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(result[42]))
        writer.writeheader()
        writer.writerows(result.values())
    print(f"Seed table: {output}")
    compare_tables(read_rows(output), mode, device)


def compare_tables(rows, mode, device):
    original = read_rows(Path("checks/seed_check.csv"))
    for ref, observed in zip(original, rows, strict=True):
        changes = [f"{k} {v} -> {observed[k]}" for k, v in ref.items() if observed[k] != v]
        if changes:
            print(f"Seed {ref['seed']} differs from the original table: " + ", ".join(changes))
    target = "seed_check_cpu.csv" if mode == "portable" and device == "cpu" else "seed_check.csv"
    expected = read_rows(Path("checks") / target)
    differences = [a["seed"] for a, b in zip(expected, rows, strict=True) if a != b]
    if differences:
        raise ValueError(f"Unexpected differences vs {target} for seeds {differences}.")
    print(f"All ten rows match {target}.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("project", nargs="?", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--cache-dir", type=Path, default=FEATURES)
    parser.add_argument("--mode", choices=("auto", "exact", "portable"), default="auto")
    parser.add_argument("--output", type=Path, help="New CSV path relative to the project root.")
    args = parser.parse_args()
    os.chdir(args.project.resolve())
    torch.set_num_threads(min(4, torch.get_num_threads()))
    output = new_output(args.output, "seeds", "seed_check.csv")
    run(args.cache_dir, args.mode, output)


if __name__ == "__main__":
    main()
