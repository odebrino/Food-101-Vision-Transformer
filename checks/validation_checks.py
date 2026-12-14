"""Reproduce the two exploratory checks using only frozen training and validation features."""
import argparse
import os
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from artifacts import FEATURES
from train_heads import preflight


def fit(train_x, train_y, held_x, held_y, seed, epochs):
    torch.manual_seed(seed)
    shuffle = torch.Generator().manual_seed(seed)
    head = torch.nn.Linear(train_x.shape[1], 10)
    optimizer = torch.optim.AdamW(head.parameters(), lr=0.001, weight_decay=0.01)
    hits = []
    for _ in range(epochs):
        for batch in torch.randperm(len(train_y), generator=shuffle).split(16):
            optimizer.zero_grad()
            loss = torch.nn.functional.cross_entropy(head(train_x[batch]), train_y[batch])
            loss.backward()
            optimizer.step()
        with torch.no_grad():
            correct = head(held_x).argmax(1) == held_y
            hits.append(correct)
    return torch.stack(hits)


def check(name, cache):
    train = cache["train"]
    val = cache["validation"]
    runs = [
        fit(train["features"], train["labels"], val["features"], val["labels"], seed, 20)
        for seed in range(42, 52)
    ]
    validation = torch.stack(runs).sum(2)
    print(name)
    for budget in (5, 10, 20):
        best, selected = validation[:, :budget].max(1)
        print(f"{budget:2} epochs, mean best validation accuracy {best.sum().item()/25:.2f}%, "
              f"selected epochs {(selected + 1).tolist()}")

    x, y = [torch.cat((train[k], val[k])) for k in ("features", "labels")]
    # Preserve the seeded order within each dish. The fifth fold is the original validation set.
    idx = torch.cat((torch.arange(1000).view(10, 100), torch.arange(1000, 1250).view(10, 25)), dim=1)
    if not (y[idx] == torch.arange(10)[:, None]).all():
        raise ValueError("This audit expects 100 training and 25 validation rows per dish in class order.")
    counts = []
    for fold in range(5):
        lo, hi = fold * 25, (fold + 1) * 25
        used = torch.cat((idx[:, :lo], idx[:, hi:]), dim=1).flatten()
        held = idx[:, lo:hi].flatten()
        # Fix epoch five before scoring, so the held fold never selects a checkpoint.
        hits = fit(x[used], y[used], x[held], y[held], 42, 5)[-1]
        counts.append(hits.view(10, 25).sum(1))
    by_dish = torch.stack(counts)
    print(f"Correct by fold {by_dish.sum(1).tolist()} out of 250 each")
    print(f"Correct by dish {by_dish.sum(0).tolist()} out of 125 each")
    print(f"Overall {by_dish.sum().item()}/1250 = {by_dish.sum().item()/12.5:.2f}%")
    return by_dish


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("project", type=Path, nargs="?", default=Path(__file__).resolve().parents[1])
    parser.add_argument("--cache-dir", type=Path, default=FEATURES)
    args = parser.parse_args()
    os.chdir(args.project.resolve())
    torch.set_num_threads(1)
    caches, _ = preflight(args.cache_dir)
    results = [check(name, cache) for name, cache in caches.items()]
    gap = results[0] - results[1]
    print(f"DeiT minus ResNet by fold {gap.sum(1).tolist()}")
    print(f"DeiT minus ResNet by dish {gap.sum(0).tolist()}")


if __name__ == "__main__":
    main()
