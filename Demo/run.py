"""Compare two local classifiers live or export their results for an offline browser."""
import argparse
import base64
import csv
import hashlib
import io
import json
import os
import sys
import webbrowser
from collections import Counter
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

import torch
from PIL import Image
from torchvision.transforms.functional import to_pil_image

HERE = Path(__file__).resolve().parent
PROJECT = HERE.parent / "Food-101-Vision-Transformer"
if not PROJECT.exists():
    PROJECT = HERE.parent
sys.path.insert(0, str(PROJECT))
from models import DEIT, DEIT_WEIGHTS, RESNET, RESNET_WEIGHTS, build_classifier, image_transform

CASES = ("apple_pie/3779150", "bread_pudding/1084705")
NAMES = (DEIT, RESNET)


def read_csv(path):
    with open(path, newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def encoded(data, kind):
    return f"data:image/{kind};base64," + base64.b64encode(data).decode()


def prepare():
    manifest = Path("splits/manifest.csv")
    digest = hashlib.sha256(manifest.read_bytes()).hexdigest()
    classes = json.loads(Path("splits/classes.json").read_text())
    labels = [row["class_name"].replace("_", " ") for row in classes]
    tests = [row for row in read_csv(manifest) if row["split"] == "test"]
    results = read_csv("local-data/test_predictions.csv")
    paired, lookup = [], {}
    for test, row in zip(tests, results, strict=True):
        key = test["image_id"]
        if key in lookup or key != row["image_id"] or test["label"] != row["true_label"]:
            raise ValueError(f"Test data mismatch at {key}")
        values = [int(row[field]) for field in ("true_label", *NAMES)]
        if any(not 0 <= v < 10 for v in values):
            raise ValueError(f"Invalid prediction at {key}")
        paired.append(values)
        lookup[key] = values
    if Counter(r[0] for r in paired) != {i: 250 for i in range(10)}:
        raise ValueError("Expected 250 test photos per dish.")

    networks = []
    for name, weights in zip(NAMES, (DEIT_WEIGHTS, RESNET_WEIGHTS), strict=True):
        if not weights.is_file():
            raise FileNotFoundError(weights)
        saved = torch.load(f"local-data/checkpoints/{name}.pt", map_location="cpu", weights_only=True)
        if (saved["model"], saved["classes"], saved["manifest_sha256"]) != (name, classes, digest):
            raise ValueError(f"Wrong checkpoint or split for {name}")
        net = build_classifier(name, len(classes)).eval()
        net.head.load_state_dict(saved["head_state_dict"])
        networks.append(net)

    transform = image_transform()
    cases, tensors = [], []
    for key in CASES:
        raw = Path(f"local-data/food-101/images/{key}.jpg").read_bytes()
        with Image.open(io.BytesIO(raw)) as photo:
            tensor = transform(photo.convert("RGB"))
        # Reverse normalization for display, preserving the actual input crop.
        pixels = tensor * torch.tensor(transform.std)[:, None, None] + torch.tensor(transform.mean)[:, None, None]
        crop = io.BytesIO()
        to_pil_image((pixels * 255).round().byte()).save(crop, format="PNG")
        tensors.append(tensor.unsqueeze(0))
        cases.append(dict(original=encoded(raw, "jpeg"), crop=encoded(crop.getvalue(), "png"),
                          truth=lookup[key][0], expected=lookup[key][1:], id=key))
    return dict(labels=labels, rows=paired, cases=cases), networks, tensors, lookup


@torch.inference_mode()
def classify(index, networks, tensors, lookup):
    logits = []
    for network in networks:
        scores = network(tensors[index])
        if scores.shape != (1, 10) or not torch.isfinite(scores).all():
            raise ValueError("Invalid classifier output")
        logits.append(scores[0].tolist())
    winners = [max(range(10), key=row.__getitem__) for row in logits]
    print(CASES[index], "CPU predictions", winners, flush=True)
    if winners != lookup[CASES[index]][1:]:
        print("Warning: local predictions differ from the saved CPU run.", flush=True)
    return logits


def serve(page, infer, launch):
    class Demo(BaseHTTPRequestHandler):
        def do_GET(self):
            if self.path == "/":
                payload, kind = page, "text/html"
            elif self.path in ("/predict/0", "/predict/1"):
                payload = json.dumps(infer(int(self.path[-1]))).encode()
                kind = "application/json"
            else:
                self.send_error(404)
                return
            self.send_response(200)
            self.send_header("Content-Type", kind + "; charset=utf-8")
            self.send_header("Cache-Control", "no-store")
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)

    with HTTPServer(("127.0.0.1", 0), Demo) as server:
        url = f"http://127.0.0.1:{server.server_port}/"
        print(url, flush=True)
        if launch:
            webbrowser.open(url)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--export", type=Path, help="Write a standalone replay and exit.")
    parser.add_argument("--no-browser", action="store_true")
    parser.add_argument("--check", action="store_true", help="Compare both cases against saved winners.")
    args = parser.parse_args()
    output = args.export.resolve() if args.export else None
    os.chdir(PROJECT)
    torch.set_num_threads(min(4, torch.get_num_threads()))
    data, networks, tensors, lookup = prepare()

    def infer(index):
        return classify(index, networks, tensors, lookup)

    if output or args.check:
        data["saved"] = [infer(i) for i in range(len(CASES))]
        for case, pair in zip(data["cases"], data["saved"], strict=True):
            if [scores.index(max(scores)) for scores in pair] != case["expected"]:
                raise SystemExit("Local predictions differ from the reference. Check the weights and inputs.")
        if args.check and not output:
            print("Both cases match both saved classifiers.")
            return
    template = (HERE / "interface.html").read_text(encoding="utf-8")
    page = template.replace("/*DATA*/null", json.dumps(data, separators=(",", ":"))).encode()
    if output:
        output.write_bytes(page)
    else:
        serve(page, infer, not args.no_browser)


if __name__ == "__main__":
    main()
