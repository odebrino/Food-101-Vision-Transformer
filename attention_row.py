"""Show the weights for the first test photo in the two-model demo."""
import argparse
from pathlib import Path

import torch
from PIL import Image

from models import DEIT, DEIT_WEIGHTS, build_classifier, image_transform


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--photo", type=Path, default=Path("local-data/food-101/images/apple_pie/3779150.jpg"))
    args = parser.parse_args()
    torch.set_num_threads(4)
    if not DEIT_WEIGHTS.exists():
        raise FileNotFoundError(DEIT_WEIGHTS)
    net = build_classifier(DEIT, 10).eval().backbone
    with Image.open(args.photo) as im:
        batch = image_transform()(im.convert("RGB")).unsqueeze(0)
    captured = {}

    def record(module, inputs, output):
        captured.update(tokens=inputs[0], output=output)

    layer = net.blocks[-1].attn
    handle = layer.register_forward_hook(record)
    try:
        net(batch)
    finally:
        handle.remove()
    tokens = captured["tokens"]
    if tokens.shape != (1, 197, 192):
        raise ValueError(f"Unexpected token shape {tokens.shape}")
    qkv = layer.qkv(tokens).reshape(1, 197, 3, 3, 64)
    q, k, v = qkv.permute(2, 0, 3, 1, 4).unbind()
    weights = (layer.q_norm(q) @ layer.k_norm(k).transpose(-1, -2) / 8).softmax(-1)
    mixed = (weights @ v).transpose(1, 2).reshape(1, 197, 192)
    torch.testing.assert_close(layer.proj(layer.norm(mixed)), captured["output"], rtol=1e-4, atol=1e-5)
    row = weights[0, 0, 0]
    torch.testing.assert_close(row.sum(), torch.tensor(1.0))
    print("Block 12, head 1, class query. Patch IDs start at 1 in row-major order.")
    print("Class token", float(row[0]))
    best = row[1:].topk(3).indices + 1
    for i in best:
        print("Patch", int(i), float(row[i]))
    print("Other 193 patches", float(row.sum() - row[0] - row[best].sum()))
    print("All 197 weights", float(row.sum()))


if __name__ == "__main__":
    main()
