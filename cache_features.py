"""Cache frozen features and verify row alignment on a second pass."""

import argparse
import csv
import hashlib
import json
import platform
import tempfile
from pathlib import Path

import PIL
import timm
import torch
import torchvision

from artifacts import FEATURES, HEADS, sha256
from image_batches import IMAGE_ROOT, load_batch
from models import DEIT, DEIT_WEIGHTS, RESNET, RESNET_WEIGHTS, build_classifier, image_transform

WEIGHTS = {DEIT: DEIT_WEIGHTS, RESNET: RESNET_WEIGHTS}


def fingerprint(name, transform):
    path = WEIGHTS[name]
    if not path.is_file():
        raise FileNotFoundError(f"Install the local backbone weights before caching: {path}")
    return {
        "weights_sha256": sha256(path),
        "transform": repr(transform),
        "python": platform.python_version(),
        "torch": str(torch.__version__),
        "torchvision": str(torchvision.__version__),
        "timm": timm.__version__,
        "pillow": PIL.__version__,
    }


def image_digest(rows):
    digest = hashlib.sha256()
    for row in rows:
        digest.update(bytes.fromhex(sha256(IMAGE_ROOT / (row["image_id"] + ".jpg"))))
    return digest.hexdigest()


def cache_digest(cache):
    digest = hashlib.sha256()
    for key in ("model", "manifest_sha256", "feature_device", "provenance"):
        digest.update(json.dumps(cache[key], sort_keys=True).encode())
    for split in ("train", "validation"):
        data = cache[split]
        digest.update(data["images_sha256"].encode())
        digest.update(json.dumps(data["image_ids"]).encode())
        for field in ("labels", "features"):
            digest.update(data[field].contiguous().numpy().tobytes())
    return digest.hexdigest()


@torch.inference_mode()
def extract(model, rows, transform, device):
    features, labels = [], []
    for start in range(0, len(rows), 16):
        images, targets = load_batch(rows[start:start + 16], transform, device)
        features.append(model.extract_features(images).cpu())
        labels.append(targets.cpu())
    vectors = torch.cat(features)
    if vectors.shape != (len(rows), model.head.in_features) or not torch.isfinite(vectors).all():
        raise ValueError("Unexpected feature shape or non-finite values.")
    # Reopen three batches and compare the selected rows with their source images.
    for index in (0, len(rows) // 2, len(rows) - 1):
        start = index // 16 * 16
        images, _ = load_batch(rows[start:start + 16], transform, device)
        actual = model.extract_features(images)[index - start].cpu()
        torch.testing.assert_close(actual, vectors[index], rtol=1e-5, atol=1e-6)
    return {
        "image_ids": [row["image_id"] for row in rows],
        "labels": torch.cat(labels),
        "features": vectors,
        "images_sha256": image_digest(rows),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--cache-dir", type=Path, default=FEATURES)
    args = parser.parse_args()
    manifest = Path("splits/manifest.csv")
    with manifest.open() as stream:
        rows = list(csv.DictReader(stream))
    output = args.cache_dir
    if output.resolve() == HEADS.resolve():
        parser.error("The reference checkpoints directory cannot store features.")
    output.mkdir(parents=True, exist_ok=True)
    auto = "cuda" if torch.cuda.is_available() else "cpu"
    device = torch.device(auto if args.device == "auto" else args.device)
    if device.type == "cuda" and auto == "cpu":
        parser.error("CUDA is unavailable.")
    torch.set_num_threads(min(torch.get_num_threads(), 4))
    transform = image_transform()
    for name in WEIGHTS:
        cache = {"model": name, "manifest_sha256": sha256(manifest),
                 "feature_device": device.type, "provenance": fingerprint(name, transform)}
        model = build_classifier(name, 10).to(device).eval()
        for split in ("train", "validation"):
            selected = [row for row in rows if row["split"] == split]
            cache[split] = extract(model, selected, transform, device)
            print(name, device, split, tuple(cache[split]["features"].shape), flush=True)
        cache["cache_sha256"] = cache_digest(cache)
        with tempfile.TemporaryDirectory(dir=output) as staging:
            path = Path(staging) / f"{name}.pt"
            torch.save(cache, path)
            path.replace(output / path.name)


if __name__ == "__main__":
    main()
