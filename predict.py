"""Run the two classifiers one stage at a time and verify the traced outputs."""

from pathlib import Path
import os, sys, json, torch
from PIL import Image

sys.path.insert(0, str(Path(sys.argv[1]).resolve()))
os.chdir(sys.argv[1])
from models import build_classifier, image_transform, RESNET, DEIT

torch.set_num_threads(4)
torch.set_grad_enabled(False)


def load(name):
    model = build_classifier(name, 10).eval()
    state = torch.load(f"local-data/checkpoints/{name}.pt", map_location="cpu", weights_only=True)
    model.head.load_state_dict(state["head_state_dict"])
    return model


def open_photo(filename):
    return Image.open("local-data/food-101/images/apple_pie/" + filename).convert("RGB")


# Input
photo = open_photo("3779150.jpg")
prep = image_transform()
x = prep(photo).unsqueeze(0)
cnn = load(RESNET)
vit = load(DEIT)
# Convolution
net = cnn.backbone
f = net.conv1(x)
f = net.relu(net.bn1(f))
f = net.maxpool(f)
f = net.layer1(f)
f = net.layer2(f)
f = net.layer3(f)
f = net.layer4(f)
r = net.avgpool(f).flatten(1)
# Patches
net = vit.backbone
p = net.patch_embed(x)
z = net._pos_embed(p)
z = net.norm_pre(net.patch_drop(z))
# Inspect the first block’s attention mixture separately from the forward pass.
block = net.blocks[0]
a = block.attn
qkv = a.qkv(block.norm1(z))
parts = qkv.view(1, 197, 3, 3, 64)
q, k, v = parts.permute(2, 0, 3, 1, 4)
s = q @ k.transpose(-1, -2) / 8
w = s.softmax(dim=-1)
mixed = w @ v
# Run the actual blocks from their original input.
for block in net.blocks:
    z = block(z)
z = net.norm(z)
d = z[:, 0]
# Predictions
u = cnn.head(r)
v = vit.head(d)
res = u.softmax(dim=1)
deit = v.softmax(dim=1)
# Check
torch.testing.assert_close(u, cnn(x))
torch.testing.assert_close(v, vit(x))
names = [
    r["class_name"].replace("_", " ").capitalize() for r in json.load(open("splits/classes.json"))
]
for model, prob in [("ResNet-18", res), ("DeiT-Tiny", deit)]:
    label = names[prob.argmax().item()]
    print(f"{model:<13}{label:<13}{prob.max().item():.1%}")
