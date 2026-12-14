"""Classify one labeled Food-101 test image with the saved DeiT-Tiny model."""

import argparse
import csv
import hashlib
import io
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import torch
from PIL import Image, ImageDraw, ImageFont, ImageOps

from image_batches import IMAGE_ROOT
from models import DEIT, DEIT_WEIGHTS, build_classifier, image_transform

PROJECT_ROOT = Path(__file__).resolve().parent
PREVIEW_BACKGROUND = "#141b23"


def save_preview(photo, true_dish, predicted_dish, output):
    preview = Image.new("RGB", (960, 680), PREVIEW_BACKGROUND)
    thumbnail = ImageOps.contain(photo, (912, 550), Image.Resampling.LANCZOS)
    preview.paste(thumbnail, ((preview.width - thumbnail.width) // 2, 110 + (550 - thumbnail.height) // 2))
    draw = ImageDraw.Draw(preview)
    label_font = ImageFont.load_default(size=20)
    dish_font = ImageFont.load_default(size=36)
    for left, label, dish in (
        (24, "True label", true_dish),
        (504, "DeiT-Tiny prediction", predicted_dish),
    ):
        draw.text((left, 22), label, font=label_font, fill="#acc0d2")
        draw.text((left, 49), dish, font=dish_font, fill="#ffffff")

    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as staging:
        path = Path(staging) / output.name
        preview.save(path, format="PNG")
        path.replace(output)


def show_preview(output):
    import tkinter as tk

    from PIL import ImageTk

    with Image.open(output) as source:
        preview = source.convert("RGB")
    try:
        window = tk.Tk()
        window.title("Food-101 | DeiT-Tiny")
        window.geometry(f"{preview.width}x{preview.height}")
        label = tk.Label(window, background=PREVIEW_BACKGROUND, borderwidth=0)
        label.place(x=0, y=0, relwidth=1, relheight=1)

        def resize(event):
            fitted = ImageOps.contain(preview, (event.width, event.height), Image.Resampling.LANCZOS)
            label.image = ImageTk.PhotoImage(fitted)
            label.configure(image=label.image)

        label.bind("<Configure>", resize)
        window.bind("<Escape>", lambda _event: window.destroy())
        window.mainloop()
    except tk.TclError as error:
        raise RuntimeError(str(error)) from error


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--image-id", default="apple_pie/3779150", help="Test image ID from splits/manifest.csv")
    parser.add_argument("--output", type=Path, default=PROJECT_ROOT / "local-data/demo.png", help="Output PNG")
    parser.add_argument("--show", action="store_true", help="Display the saved PNG in a local window")
    args = parser.parse_args()
    if args.output.suffix.lower() != ".png":
        parser.error("--output must end in .png")

    manifest = PROJECT_ROOT / "splits/manifest.csv"
    class_map = PROJECT_ROOT / "splits/classes.json"
    backbone_path = PROJECT_ROOT / DEIT_WEIGHTS
    checkpoint_path = PROJECT_ROOT / "local-data/checkpoints" / f"{DEIT}.pt"
    for path in (manifest, class_map, backbone_path, checkpoint_path):
        if not path.is_file():
            parser.error(f"Required local file is missing: {path}")

    manifest_data = manifest.read_bytes()
    rows = csv.DictReader(io.StringIO(manifest_data.decode("utf-8"), newline=""))
    row = next((row for row in rows if row["image_id"] == args.image_id and row["split"] == "test"), None)
    if row is None:
        parser.error(f"{args.image_id!r} is not a test image in {manifest}")

    photo_path = PROJECT_ROOT / IMAGE_ROOT / (row["image_id"] + ".jpg")
    if not photo_path.is_file():
        parser.error(f"Required local file is missing: {photo_path}")

    classes = json.loads(class_map.read_text(encoding="utf-8"))
    digest = hashlib.sha256(manifest_data).hexdigest()
    saved = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    if saved["model"] != DEIT or saved["manifest_sha256"] != digest or saved["classes"] != classes:
        parser.error("The DeiT-Tiny checkpoint does not match the manifest and class map")

    torch.set_num_threads(min(4, torch.get_num_threads()))
    model = build_classifier(DEIT, len(classes), deit_weights=backbone_path).eval()
    model.head.load_state_dict(saved["head_state_dict"])
    with Image.open(photo_path) as source:
        photo = source.convert("RGB")
    # Only pixels enter the model. The manifest label is for comparison.
    scores = model(image_transform()(photo).unsqueeze(0))
    if scores.shape != (1, len(classes)) or not torch.isfinite(scores).all():
        raise ValueError(f"Invalid class scores for {args.image_id}")

    true_dish = classes[int(row["label"])]["class_name"].replace("_", " ")
    predicted_dish = classes[scores.argmax(1).item()]["class_name"].replace("_", " ")
    save_preview(photo, true_dish, predicted_dish, args.output)
    print(f"Image: {args.image_id}")
    print(f"True label: {true_dish}")
    print(f"DeiT-Tiny prediction: {predicted_dish}")
    print(f"Preview: {args.output.resolve()}", flush=True)
    if args.show:
        try:
            show_preview(args.output.resolve())
        except (ImportError, RuntimeError) as error:
            parser.exit(1, f"Could not open the saved preview: {error}\n")


if __name__ == "__main__":
    main()
