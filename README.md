# Food-101 Vision Transformer

This project compares DeiT-Tiny and ResNet-18 on ten Food-101 categories. Both models use the image IDs in `splits/manifest.csv`. Each ID is a path relative to `food-101/images/`, with the `.jpg` extension omitted. The class map in `splits/classes.json` records both the project label and the original Food-101 label.

The course ZIP includes the PowerPoint, Python source, splits, both pretrained backbones and trained heads, the demo photo and fallback PNG, and the reference predictions. For full training or evaluation, add the Food-101 data using the instructions below.

## Set up the environment

On Linux with Python 3.12, create and activate a virtual environment from the project root:

```sh
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install torch==2.11.0 torchvision==0.26.0 --index-url https://download.pytorch.org/whl/cpu
python -m pip install timm==1.0.31 Pillow==13.0.0 safetensors==0.8.0
python -c "import tkinter"
```

Install the dependencies before going offline. The Tk import checks support for the live demo window. On Linux, install the operating system's Tk bindings for Python if the import fails. The GPU setup used the same PyTorch and Torchvision versions from the `cu128` wheel index.

## Prepare the data

The versioned split regenerates byte for byte with Python 3.12, Torchvision 0.26.0 and Pillow 13.0.0. To reproduce the full experiment, place the extracted [official Food-101 dataset](https://data.vision.ee.ethz.ch/cvl/datasets_extra/food-101/) in `local-data/food-101/`, keeping its `meta/` and `images/` directories. From the repository root, run:

```sh
python prepare_split.py
```

The script selects the first ten official classes alphabetically. Within each class, it sorts the official training IDs and shuffles them with a single Python random generator seeded with 42. The first 100 images go to training and the following 25 to validation. All 250 official test images per class go to the project test set. The script checks split membership, unique IDs, labels and RGB decoding, and saves a labeled training preview to `local-data/training-preview.jpg`. Local image data stays outside version control.

The local dataset copy contains the official class list and partition metadata plus the 3,750 selected JPEGs retrieved from the [Food-101 archive mirror](https://www.kaggle.com/datasets/dansbecker/food-101). Use the manifest to access images in this subset. The preparation script also works with the full archive.

## Models

Both models use a frozen ImageNet-1k feature extractor and a trainable ten-class linear layer. DeiT-Tiny uses its 192-dimensional classification token, and ResNet-18 uses its 512-dimensional pooled features. The input pipeline resizes the shorter edge to 256 pixels with bilinear interpolation, center-crops to 224 pixels and applies the ImageNet mean and standard deviation shared by the two checkpoints.

Both backbones can load from the project folder. Use the [DeiT-Tiny model revision](https://huggingface.co/timm/deit_tiny_patch16_224.fb_in1k/tree/80e968688553f219e4a86f940ed945a23709c16f) for `local-data/pretrained/deit_tiny.safetensors` and the [Torchvision ResNet-18 weight file](https://download.pytorch.org/models/resnet18-f37072fd.pth) for `local-data/pretrained/resnet18-f37072fd.pth`. The latter contains the [ImageNet-1K V1 weights](https://docs.pytorch.org/vision/stable/models/generated/torchvision.models.resnet18.html). Use the head checkpoints under `local-data/checkpoints/` for the evaluation and demo. With both backbones in place, the models can load offline without a user cache.

## Check the models before training

Run `python verify_models.py` from the repository root. Both models receive the same seeded batch of 16 training images. The check performs one AdamW step on each new head, compares all backbone parameters and buffers, and verifies scores and labels after saving and reloading on the training batch and 16 validation images. The pilot weights are temporary.

On an RTX 4060 Laptop GPU, the pilot measured 317 images/s for DeiT-Tiny and 319 images/s for ResNet-18. Each measurement includes reading and transforming eight batches of 16 local training images, inference and copying features back to host memory, after two warm-up batches. At these rates, extracting features for 1,000 training and 250 validation images would take about four seconds per model. Model loading, writing features to disk and fitting the classifier are separate costs.

## Cache features before training

Run `python cache_features.py` to extract training and validation features with the frozen backbones. The script writes one file per model to `local-data/features/`. Load a file with `torch.load(path, map_location="cpu", weights_only=True)`. Its `train` and `validation` entries contain CPU feature tensors, integer labels and image IDs in manifest order. The stored manifest SHA-256 identifies the split. Regenerate the cache if the image data, split, backbone weights or preprocessing changes.

## Score predictions

Use the same `classification_scores(true_labels, predicted_labels)` function from `metrics.py` for both models. Pass the ground-truth IDs and the index of the highest-scoring class for each image in matching order. The function returns accuracy and macro F1 as fractions. Macro F1 averages over all ten classes and assigns zero to a class with no true or predicted examples. Run the synthetic checks with `python -m unittest test_metrics`.

## Check the caches and train the linear heads

Run `python train_heads.py --check-only` to verify the model names, manifest fingerprint, image IDs, class labels, split balance, and feature tensor shapes and values. This mode exits before constructing a classifier or writing checkpoints.

When ready to train, run `python train_heads.py`. Each new linear head trains on CPU from cached features for five epochs using seed 42, batch size 16, cross-entropy and AdamW (learning rate 0.001, weight decay 0.01). The two heads use the same shuffled example order. Each model keeps the earliest epoch with the highest validation accuracy.

The command writes `local-data/checkpoints/<model>.pt` for each head. Each file includes the selected head weights, model name, class map, manifest fingerprint, selected epoch, validation history and elapsed head-training time. To restore a classifier, build the corresponding pretrained model with `build_classifier(checkpoint["model"], len(checkpoint["classes"]))`, load `checkpoint["head_state_dict"]` into its `head`, and call `eval()`.

## Evaluate the selected checkpoints

From the repository root, run the CPU comparison against the same 2,500 held-out images. The separate output path keeps a copy of the reference predictions in `local-data/test_predictions.csv`.

```sh
python evaluate.py --device cpu --output local-data/test_predictions_reproduced.csv
cmp local-data/test_predictions.csv local-data/test_predictions_reproduced.csv
```

| Model | Selected epoch | Correct / total | Test accuracy | Test macro F1 |
|---|---:|---:|---:|---:|
| DeiT-Tiny | 4 | 1,872 / 2,500 | 74.88% | 74.50% |
| ResNet-18 | 5 | 1,824 / 2,500 | 72.96% | 71.90% |

The evaluation defaults to `--device auto`, which uses CUDA when available. Run `python evaluate.py --device cuda --output local-data/test_predictions_cuda.csv` to keep any CUDA results in a separate file. On the RTX 4060 Laptop GPU used for the audit, DeiT-Tiny's predictions matched the reference, and one near-tied ResNet-18 prediction changed. That run gave ResNet-18 1,825 correct predictions (73.00% accuracy, 71.96% macro F1).

## Run the offline demo

For the live presentation, activate `.venv` and run from the repository root:

```sh
python demo.py --show
```

The command runs DeiT-Tiny on CPU using the shared evaluation transform. It requires the local backbone weights at `local-data/pretrained/deit_tiny.safetensors`, the trained head at `local-data/checkpoints/deit_tiny_patch16_224.fb_in1k.pt`, and the default test photo at `local-data/food-101/images/apple_pie/1011328.jpg`.

The command saves `local-data/demo.png` and displays it in a Tk window. Press Esc to close the window. Run `python demo.py` to save the PNG without Tk or a desktop session. The ZIP also provides `presentation/Demo fallback.png` for projection. The expected terminal output is:

```text
Image: apple_pie/1011328
True label: apple pie
DeiT-Tiny prediction: apple pie
Preview: /path/to/Repository/local-data/demo.png
```

Use `--image-id` to select another test image listed in `splits/manifest.csv` and `--output` to save the PNG at a different path. If you run the script by its absolute path, it locates the inputs and default preview relative to the project folder.

## Credits

Food-101 comes from Lukas Bossard, Matthieu Guillaumin and Luc Van Gool, ECCV 2014. The example photograph is the test image `apple_pie/1011328`. [Food-101 dataset](https://data.vision.ee.ethz.ch/cvl/datasets_extra/food-101/)

The project uses the [timm DeiT implementation](https://github.com/huggingface/pytorch-image-models) and [Torchvision ResNet-18 and Food-101 APIs](https://github.com/pytorch/vision). The project freezes both feature extractors, trains a new ten-class linear head for each, and compares them on a common split. See `licenses/` for the DeiT-Tiny model's Apache 2.0 terms and the Torchvision library license.
