# Food-101 Vision Transformer

[Download the code and dataset (ZIP)](https://github.com/odebrino/Food-101-Vision-Transformer/releases/download/food101-v1.0/Food-101-Code-and-Data.zip)

We trained a linear classifier on 100 photos per dish using frozen features from DeiT-Tiny and ResNet-18. The [report](presentation/Food-101-Report.pdf) and [slides](presentation/Food-101-Next-Experiment.pptx) describe the comparison.

## Can one patch change a distant one?

We cover a 16 × 16 patch of an apple pie photo and track how far the change spreads through ResNet-18 and DeiT-Tiny.

[![Animation comparing both models as a patch in the lower left of the photo is hidden](presentation/Food-101-Demo.webp)](https://github.com/odebrino/Food-101-Vision-Transformer/releases/download/food101-v1.0/Food-101-Demo.mp4)

[Download the full video (MP4, 1080p, 4 min)](https://github.com/odebrino/Food-101-Vision-Transformer/releases/download/food101-v1.0/Food-101-Demo.mp4) · [Follow the calculations by timestamp](Demo/Manim/README.md)

## Setup

Extract the code and dataset ZIP and run the commands below from `Project/`. The folder includes 3,750 images from [Food-101](https://data.vision.ee.ethz.ch/cvl/datasets_extra/food-101/), split metadata, pretrained weights and trained classifiers.

From a Git clone, run `python compare_predictions.py` to check the saved scores with Python alone. For training or inference in the clone, copy the contents of `Project/local-data/` from the download into `local-data/` at the repository root.

We used Python 3.12 on Linux. For a CPU installation, run

```sh
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install torch==2.11.0 torchvision==0.26.0 --index-url https://download.pytorch.org/whl/cpu
python -m pip install timm==1.0.31 Pillow==13.0.0 safetensors==0.8.0 numpy==2.5.4
```

## Dish Lens

```sh
python studio.py
```

The server opens [Dish Lens](http://127.0.0.1:8765/) in your browser. Keep the terminal open. Press Ctrl+C to stop the server.

Click **Try this photo** in the gallery or drop up to 12 JPEG, PNG or WebP files onto the page. Each file can be up to 20 MB and 40 megapixels. Select a photo and click **Analyze photo** to see the three highest scores from each model. Click the Dish Lens logo to return to the gallery.

`studio.py` serves `studio.html` and runs both models locally. It processes uploads in memory. The models always choose from ten dishes. After prediction, the server checks the file hash against [the gallery credits](external-photos/README.md).

[Watch the upload demo](<presentation/Dish Lens - Upload Demo.mp4>).

## Check predictions

```sh
python compare_predictions.py
```

This command uses only the Python standard library. It checks the test IDs and labels against `splits/manifest.csv` and calculates accuracy and macro F1 from `local-data/test_predictions.csv`.

To run the tests and repeat inference on all 2,500 test images, run

```sh
python -m unittest discover -v
python Demo/run.py --check
python evaluate.py --device cpu --output local-data/replay.csv
cmp local-data/test_predictions.csv local-data/replay.csv
```

Use a new output filename for each run. `cmp` prints nothing when the files match.

## Rebuild the split

`prepare_split.py` selects the first ten classes alphabetically. For each class it shuffles the training IDs with seed 42, takes 100 for training and 25 for validation, and keeps all 250 official test images. The images are in `local-data/food-101/images/`.

```sh
python prepare_split.py --output local-data/recreated-splits
cmp splits/manifest.csv local-data/recreated-splits/manifest.csv
cmp splits/classes.json local-data/recreated-splits/classes.json
python checks/duplicates.py
```

## Train the classifiers

`models.py` loads the frozen encoders from `local-data/pretrained/`. Both take a 224 × 224 center crop after resizing the shorter edge to 256 pixels. `cache_features.py` saves the training and validation features. `train_heads.py` fits a linear layer for each encoder and saves the first epoch with the highest validation accuracy over five epochs.

```sh
python verify_models.py
python cache_features.py --device cpu
python train_heads.py --check-only
python train_heads.py --run-dir local-data/runs/rebuild
python evaluate.py --device cpu --checkpoint-dir local-data/runs/rebuild/checkpoints --output local-data/runs/rebuild/test.csv
cmp local-data/test_predictions.csv local-data/runs/rebuild/test.csv
```

Choose a new run directory when repeating training. To extract features on a GPU, install the CUDA builds of PyTorch and Torchvision and use `python cache_features.py --device cuda`. See [device checks](checks/VERIFICATION.md) for the numerical differences between runs.

## Additional checks

After caching the features, run

```sh
python checks/sensitivity.py
python checks/validation_checks.py
python checks/preprocessing.py
```

These scripts vary the training seed, repeat training on five development folds and compare the two resize settings.

## Other demos

Open `Demo/Food-101-Demo.html` in a browser to view two saved examples offline. Run `python Demo/run.py` to classify the same examples locally.

`python predict.py .` follows an apple pie image through both networks. `python attention_row.py` computes the class token’s attention weights in the last block. See [Demo/Manim](Demo/Manim/README.md) to reproduce the patch experiment and render the animation.

## Model files

The [timm DeiT-Tiny weights](https://huggingface.co/timm/deit_tiny_patch16_224.fb_in1k/tree/80e968688553f219e4a86f940ed945a23709c16f) and [Torchvision ResNet-18 weights](https://download.pytorch.org/models/resnet18-f37072fd.pth) use the terms in [licenses/](licenses/). The ten-class linear layers are in `local-data/checkpoints/`.
