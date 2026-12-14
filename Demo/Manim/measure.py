"""Measure intermediate tensors and check each reconstructed block."""

from pathlib import Path
import csv, sys, os, json
import numpy as np
from PIL import Image
import torch
from torch.nn.functional import unfold, linear

target = Path(__file__).resolve().parent / "assets"
target.mkdir(exist_ok=True)
sys.path.insert(0, str(Path(sys.argv[1]).resolve()))
os.chdir(sys.argv[1])
from models import build_classifier, image_transform, DEIT, RESNET

torch.set_num_threads(3)
torch.set_grad_enabled(False)


def close(a, b):
    torch.testing.assert_close(a, b, rtol=0.0002, atol=0.00005)


def model(name):
    net = build_classifier(name, 10).eval()
    state = torch.load(f"local-data/checkpoints/{name}.pt", map_location="cpu", weights_only=True)
    net.head.load_state_dict(state["head_state_dict"])
    return net


case = "apple_pie/3779150"
labels = [x["class_name"].replace("_", " ") for x in json.load(open("splits/classes.json"))]
row = next(
    r for r in csv.DictReader(open("local-data/test_predictions.csv")) if r["image_id"] == case
)
photo = Image.open("local-data/food-101/images/" + case + ".jpg").convert("RGB")
prep = image_transform()
x = prep(photo).unsqueeze(0)
rgb = (
    ((x[0] * torch.tensor(prep.std)[:, None, None] + torch.tensor(prep.mean)[:, None, None]) * 255)
    .round()
    .byte()
    .permute(1, 2, 0)
)
Image.fromarray(rgb.numpy()).save(target / "pie.png")
photo.save(target / "input.png")
vit, cnn = model(DEIT), model(RESNET)
n = vit.backbone
patches = unfold(x, 16, stride=16).transpose(1, 2)
W = n.patch_embed.proj.weight.flatten(1)
bias = n.patch_embed.proj.bias
p = linear(patches, W, bias)
close(p, n.patch_embed(x))
raw = torch.cat([n.cls_token, p], 1)
z = raw + n.pos_embed
close(z, n._pos_embed(n.patch_embed(x)))
D = dict(rgb=rgb, patches=patches[0], W=W, bias=bias, raw=raw[0], pos=n.pos_embed[0], z=z[0])
blocks = [z[0]]
att = []
for j, block in enumerate(n.blocks):
    mod = block.attn
    x0 = block.norm1(z)
    q, k, v = mod.qkv(x0).reshape(1, 197, 3, 3, 64).permute(2, 0, 3, 1, 4)
    q, k = mod.q_norm(q), mod.k_norm(k)
    s = q @ k.transpose(-1, -2) / 8
    w = s.softmax(-1)
    close(w.sum(-1), torch.ones_like(w.sum(-1)))
    mix = w @ v
    y = mod.proj(mod.norm(mix.transpose(1, 2).reshape(1, 197, 192)))
    close(y, mod(x0))
    mid = z + block.drop_path1(block.ls1(y))
    out = mid + block.drop_path2(block.ls2(block.mlp(block.norm2(mid))))
    close(out, block(z))
    if not j:
        D.update(
            norm=x0[0], q=q[0], k=k[0], v=v[0], s=s[0], w=w[0], mix=mix[0], proj=y[0], mid=mid[0]
        )
    att.append(w[0, :, 0])
    z = out
    blocks.append(z[0])
d = n.norm(z)[0, 0]
close(d, n(x)[0])
D.update(blocks=torch.stack(blocks), att=torch.stack(att), d=d)
r = cnn.backbone
f = r.conv1(x)
D["stem"] = f[0, 28].clone()
f = r.maxpool(r.relu(r.bn1(f)))
for i, l in enumerate([r.layer1, r.layer2, r.layer3, r.layer4]):
    f = l(f)
    D["map" + str(i)] = f[0].mean(0)
pooled = f.mean((2, 3))[0]
close(pooled, r(x)[0])
D["pool"] = pooled
for key, name, net, vec in [("vit", DEIT, vit, d), ("cnn", RESNET, cnn, pooled)]:
    scores = net.head(vec)
    close(scores, net(x)[0])
    if scores.argmax() != int(row[name]):
        raise ValueError(f"Prediction mismatch for {name}")
    D[key] = scores
    D[key + "prob"] = scores.softmax(0)
    print(key, labels[scores.argmax()], scores.softmax(0))
# Mask one remote tile and measure which spatial features change.
masked = x.clone()
masked[:, :, 176:192, :16] = (
    -torch.tensor(prep.mean)[None, :, None, None] / torch.tensor(prep.std)[None, :, None, None]
)
if (x != masked).any(1).sum() != 256:
    raise ValueError("The mask must change one 16 by 16 patch.")


def traces(image):
    stem = r.conv1(image)
    z = n._pos_embed(n.patch_embed(image))
    layers = [stem]
    features = r.maxpool(r.relu(r.bn1(stem)))
    for layer in (r.layer1, r.layer2, r.layer3, r.layer4):
        features = layer(features)
        layers.append(features)
    z = n.blocks[0](z)
    return layers + [z[:, 1:].transpose(1, 2).reshape(1, 192, 14, 14)]


base = traces(x)
edit = traces(masked)
close(base[-1][0, :, 7, 6], D["blocks"][1, 105])
rows = []
for i, (before, after) in enumerate(zip(base, edit)):
    delta = (before[0] - after[0]).abs().amax(0)
    # Probe the nearest output location to pixel (104,120) in patch 105.
    y, xpos = [(60, 52), (30, 26), (15, 13), (7, 6), (4, 3), (7, 6)][i]
    rows.append(delta[y, xpos])
    D[f"change{i}"] = delta
    print(
        i,
        tuple(delta.shape),
        float(delta[y, xpos]),
        "sites",
        int((delta > 1e-6).sum()),
        "max",
        float(delta.max()),
    )
D["probe"] = torch.stack(rows)
if any(float(v) != 0 for v in rows[:3]) or any(float(v) <= 1e-6 for v in rows[3:]):
    raise ValueError("Unexpected change at the probe location.")
products = D["q"][1, 105] * D["k"][1, 155]
close(products.sum() / 8, D["s"][1, 105, 155])
close((D["w"][1, 105, :, None] * D["v"][1]).sum(0), D["mix"][1, 105])
print("Coordinate 1", D["mix"][1, 105, 0].item())
np.savez(target / "trace.npz", **{k: v.numpy() for k, v in D.items()}, labels=labels)
print("Verified all 12 blocks and both classifiers.")
print("Block 12 head 1 class row", D["att"][11, 0].topk(4))
print("Patch 105 head 2", D["w"][1, 105].topk(6), D["s"][1, 105, 107])
