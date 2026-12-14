"""Isolate the effect of feature extraction on paired CPU predictions."""
import argparse
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from checks.sensitivity import SEEDS, read_rows, test_features
from train_heads import WIDTHS, preflight, train_head


def predictions(name, cache, classes, seed, vectors):
    state = train_head(name, cache, classes, seed, verbose=False)
    head = torch.nn.Linear(WIDTHS[name], len(classes))
    head.load_state_dict(state["head_state_dict"])
    with torch.no_grad():
        return torch.cat([head(batch).argmax(1) for batch in vectors])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cuda_cache", type=Path)
    parser.add_argument("cpu_cache", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(min(4, torch.get_num_threads()))
    gpu, classes = preflight(args.cuda_cache)
    cpu, _ = preflight(args.cpu_cache)
    rows = [r for r in read_rows(Path("splits/manifest.csv")) if r["split"] == "test"]
    print("model,seed,image_id,truth,cuda_features,cpu_features")
    for name in WIDTHS:
        if gpu[name]["feature_device"] != "cuda" or cpu[name]["feature_device"] != "cpu":
            parser.error("Pass the CUDA feature cache first and CPU feature cache second.")
        vectors = test_features(name, rows)
        for seed in SEEDS:
            a = predictions(name, gpu[name], classes, seed, vectors)
            b = predictions(name, cpu[name], classes, seed, vectors)
            for i in (a != b).nonzero().flatten().tolist():
                print(name, seed, rows[i]["image_id"], rows[i]["label"], a[i].item(), b[i].item(), sep=",")


if __name__ == "__main__":
    main()
