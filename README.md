# Food-101 Vision Transformer

**How much does the choice of frozen image encoder change which dishes we recognize?** With the same 1,000 training photos and five-epoch budget, the DeiT-Tiny classifier got 48 more test photos right than ResNet-18. Bread pudding accounted for the whole net difference in the reference run. The two classifiers made different mistakes on the other dishes but finished level there.

| Frozen encoder | Head parameters | Selected epoch | Validation accuracy | Correct on test | Test accuracy | Macro F1 |
|---|---:|---:|---:|---:|---:|---:|
| DeiT-Tiny | 1,930 | 4 | 74.4% | 1,872 / 2,500 | 74.88% | 74.50% |
| ResNet-18 | 5,130 | 5 | 78.0% | 1,824 / 2,500 | 72.96% | 71.90% |

ResNet led by 9 photos on the 250-image validation set, which selected the checkpoints. DeiT led by 48 on the separate test set. These are different samples. The reversal alone cannot tell us why it happened. The encoders also differ in capacity, pretraining and feature width, so this comparison cannot isolate the effect of attention.

**Does the resize method matter?** A [separate check on 1,250 development photos](#does-preprocessing-change-the-comparison) found that switching to DeiT’s input settings helped DeiT in all five folds. The headline scores above retain the original shared preprocessing.

## What runs from a fresh copy

Run commands from the project root on Linux. For the course ZIP, start with `sha256sum -c SHA256SUMS` before generating anything. `RELEASE.json` identifies the source revision. See [the verification record](checks/VERIFICATION.md) for the numerical checks and known device differences.

| Inputs | What you can verify |
|---|---|
| Git checkout or course ZIP, Python standard library | `python compare_predictions.py` checks test IDs and labels and scores the saved CPU predictions. |
| Either copy with dependencies installed | `python -m unittest discover -v` runs the metric and pipeline tests without downloading images. |
| Course ZIP with dependencies | The supplied backbones, selected heads and two photos support the commands below offline. The ZIP also carries the approved deck, movie and offline replay. |
| Either copy plus the 3,750 images, official metadata and local backbones | Recreate the split, audit duplicates, extract features, fit heads and evaluate new checkpoints. Comparing parameters with the original heads also requires the two ZIP checkpoint files. |

```sh
python Demo/run.py --check
python attention_row.py
python predict.py .
```

The Git checkout omits the trained heads, pretrained weights, photos and offline replay. To run the ZIP examples there, copy `local-data/checkpoints/`, `local-data/pretrained/` and both example JPEGs from the ZIP, keeping their relative paths. Use the ZIP for the defense.

## How to follow the experiment

| Stage | Code | Input and decision |
|---|---|---|
| Split | `prepare_split.py` | Generates `splits/manifest.csv` and `splits/classes.json` from official IDs. Each image ID is relative to `food-101/images/` without the .jpg suffix. |
| Freeze | `models.py`, `verify_models.py` | Disable backbone gradients and keep the backbone in evaluation mode to fix batch-normalization statistics. Verify that only the head changes. |
| Cache | `image_batches.py`, `cache_features.py` | Apply one transform to both models. Save training and validation vectors in manifest order. No test row enters the cache. |
| Fit | `train_heads.py` | Compute scores = W f(image) + b. The ten output rows each have 192 or 512 weights and one bias. Only W and b are optimized. The same `fit_epochs` loop serves the main run, repeated seeds and folds. |
| Select | `train_heads.py` | Keep the first epoch attaining the best validation accuracy for each model. The five-epoch budget is fixed. |
| Evaluate | `evaluate.py`, `metrics.py`, `compare_predictions.py` | Score the selected heads on the same test images. Macro F1 averages the ten class F1 scores, assigning zero when the denominator is zero. |

## Where the 48 photos come from

DeiT alone was right on 285 photos and ResNet alone on 237. The gap is (285 − 237) / 2,500 = 1.92 percentage points. For bread pudding, the corresponding counts are 65 and 17. On the other nine dishes each model got 1,730 of 2,250 right.

DeiT recognized more true bread puddings (142/250 versus 94/250), but fewer of its bread-pudding guesses were correct as a fraction of all such guesses (142/224 versus 94/128). Those extra false positives already count as errors on the other true dishes.

## Set up the environment

On Linux with Python 3.12, create and activate a virtual environment from the project root:

```sh
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install torch==2.11.0 torchvision==0.26.0 --index-url https://download.pytorch.org/whl/cpu
python -m pip install timm==1.0.31 Pillow==13.0.0 safetensors==0.8.0 numpy==2.5.4
python -c "import tkinter"
```

Install the dependencies before going offline. The Tk import checks support for the live demo window. On Linux, install the operating system's Tk bindings for Python if the import fails. The GPU setup used the same PyTorch and Torchvision versions from the `cu128` wheel index.

## Prepare the data

The versioned split regenerates byte for byte with Python 3.12, Torchvision 0.26.0 and Pillow 13.0.0. To reproduce the full experiment, place the extracted [official Food-101 dataset](https://data.vision.ee.ethz.ch/cvl/datasets_extra/food-101/) in `local-data/food-101/`, keeping its `meta/` and `images/` directories. From the repository root, run:

```sh
python prepare_split.py
```

Taking the first ten official classes alphabetically keeps the experiment small and uses a rule independent of model scores. It gives no guarantee that the ten dishes represent the other 91. Within each class, it sorts the official training IDs and shuffles them with a single Python random generator seeded with 42. The first 100 images go to training and the following 25 to validation. All 250 official test images per class go to the project test set. The script checks split membership, unique IDs, labels and RGB decoding, and saves a labeled training preview to `local-data/training-preview.jpg`. Local image data stays outside version control.

The local dataset copy contains the official class list and partition metadata plus the 3,750 selected JPEGs retrieved from the [Food-101 archive mirror](https://www.kaggle.com/datasets/dansbecker/food-101). Use the manifest to access images in this subset. The preparation script also works with the full archive.

## Models

Both models use a frozen ImageNet-1k feature extractor and a trainable ten-class linear layer. DeiT-Tiny uses its 192-dimensional classification token, and ResNet-18 uses its 512-dimensional pooled features. The input pipeline resizes the shorter edge to 256 pixels with bilinear interpolation, center-crops to 224 pixels and applies the ImageNet mean and standard deviation shared by the two checkpoints.

Both backbones can load from the project folder. Use the [DeiT-Tiny model revision](https://huggingface.co/timm/deit_tiny_patch16_224.fb_in1k/tree/80e968688553f219e4a86f940ed945a23709c16f) for `local-data/pretrained/deit_tiny.safetensors` and the [Torchvision ResNet-18 weight file](https://download.pytorch.org/models/resnet18-f37072fd.pth) for `local-data/pretrained/resnet18-f37072fd.pth`. The latter contains the [ImageNet-1K V1 weights](https://docs.pytorch.org/vision/stable/models/generated/torchvision.models.resnet18.html). Use the head checkpoints under `local-data/checkpoints/` for the evaluation and demo. With both backbones in place, the models can load offline without a user cache.

## Check the models before training

Run `python verify_models.py` from the repository root. Both models receive the same seeded batch of 16 training images. The check performs one AdamW step on each new head, compares all backbone parameters and buffers, and verifies scores and labels after saving and reloading on the training batch and 16 validation images. The pilot weights are temporary.

On an RTX 4060 Laptop GPU, the pilot measured 317 images/s for DeiT-Tiny and 319 images/s for ResNet-18. Each measurement includes reading and transforming eight batches of 16 local training images, inference and copying features back to host memory, after two warm-up batches. At these rates, extracting features for 1,000 training and 250 validation images would take about four seconds per model. Model loading, writing features to disk and fitting the classifier are separate costs.

## Audit the split and reproduce the fit

`python checks/duplicates.py` groups decoded RGB images by dimensions and pixel digest. The 3,750 IDs represent 3,747 distinct images. One pair crosses training and test, and two pairs lie within test. Excluding the overlap and retaining one test copy per remaining group gives 1,870 versus 1,822 correct out of 2,497. This rescores the existing predictions. It does not retrain either model or detect near duplicates.

Use a new run directory each time. This example rebuilds the features on CPU. For exact replay on the matched GPU setup, change **only the cache command** to `python cache_features.py --device cuda`. Leave evaluation on CPU.

```sh
python cache_features.py --device cpu
python train_heads.py --check-only
python train_heads.py --run-dir local-data/runs/rebuild
python evaluate.py --device cpu --checkpoint-dir local-data/runs/rebuild/checkpoints --output local-data/runs/rebuild/test.csv
cmp local-data/test_predictions.csv local-data/runs/rebuild/test.csv
```

The cache stores the extraction device, library versions, transform, weight and manifest hashes, source JPEG digests, IDs, labels and feature tensors. Creation repeats the first, middle and last rows of each partition. Preflight verifies the metadata, ordered contents and source images. Rebuild legacy caches or stale features. Use `--cache-dir` to keep different devices separate.

Both heads train on CPU with seed 42, batch size 16, cross-entropy and AdamW (learning rate 0.001 and weight decay 0.01). A separate seeded generator gives both heads the same shuffled row order. Each checkpoint records the chosen weights, validation history, class map and cache identity.

Training checks the supplied reference files when the original checkpoint folder is present. With no `--run-dir` or `--output`, training and evaluation each create a fresh directory under `local-data/runs/`. Evaluation prints the checkpoint paths and hashes. Omitting `--checkpoint-dir` selects the original ZIP heads, even after a new training run. To score those heads on the full subset, run `python evaluate.py --device cpu`. Use an unused output path if you specify one. The default device is automatic and can select CUDA.

## How sensitive is the result?

Run these from the project root after caching. The first command requires the supplied heads and the full test photos. The second uses the development pool only.

```sh
python checks/sensitivity.py
python checks/validation_checks.py .
```

The first command refits both heads for seeds 42–51 and scores them on CPU. With CUDA features it defaults to exact comparison against `checks/seed_check.csv`. With CPU features it checks the original seed 42 labels and bounded parameter differences, reports every departure from the original table and requires an exact match to `checks/seed_check_cpu.csv`. Use `--mode exact` to insist on zero parameter difference and the original table. Other platforms may differ. Inspect the reported discrepancy before drawing conclusions.

On the original features, DeiT won all ten runs by an average of 39.8 photos. Bread pudding accounted for 36.5 of those, or 91.7%. Seeds change initialization and minibatch order while the photos stay fixed. These runs cannot establish the result on a fresh set of dishes.

The exploratory check varies which development photos are held out and fixes epoch five. DeiT won two of five folds, with 904 versus 900 correct across 1,250 cases. A separate 20-epoch check reports best validation accuracy only. See [the development results](checks/validation_output.txt). Neither check changed the chosen heads.

## Does preprocessing change the comparison?

The main experiment uses the ResNet input settings for both encoders so that both receive identical pixels. That choice may favor one encoder. To check sensitivity, run `python checks/preprocessing.py` from the project root after caching. It needs both local backbones and the 1,250 development images. It reads no test photos or test predictions.

For each encoder, we refit the head with each input configuration. Each fold holds out 25 images per dish and trains on the other 100. Every photo is held out once. We fix seed 42 and score epoch five without selecting an epoch on the held-out fold. The shorter edge changes from 256 pixels with bilinear interpolation to 248 with bicubic interpolation. Both settings center-crop to 224 × 224 and use the same normalization.

| Held-out development predictions | 256, bilinear | 248, bicubic | Change |
|---|---:|---:|---:|
| DeiT-Tiny | 904 / 1,250 (72.32%) | 936 / 1,250 (74.88%) | +32 |
| ResNet-18 | 900 / 1,250 (72.00%) | 901 / 1,250 (72.08%) | +1 |
| DeiT advantage | 4 photos | 35 photos | +31 |

For DeiT, 73 errors became correct and 41 correct answers became errors. The net gains by fold were +9, +5, +9, +8 and +1. Comparing each encoder with its own recommended settings gives 936 versus 900, a difference of 36 photos (2.88 percentage points). [Paired counts for all four conditions](checks/preprocessing_output.txt)

**Interpretation.** The gap depends on input preparation in this development pool. Resizing and interpolation changed together, so we cannot separate their effects. The folds share training examples and the reference test result was already known. This exploratory comparison did not select a new model. The identical 74.88% values for 936/1,250 and 1,872/2,500 come from different experiments.

## Run the defense demo

Click the four-minute movie on slide 10 in PowerPoint Slide Show mode, or play `Demo/Food-101-Demo.mp4` separately. Advance to slide 11 after playback. The animation replays measured calculations with time for live commentary. The original photograph supplies the final predictions.

The optional browser comparison runs with `bash Demo/Start-live.sh` from the extracted project root in the project Python environment. Open `Demo/Food-101-Demo.html` for the offline browser version. The course ZIP includes the demo guide at `Demo/README.md`.

## Verify the additional slide results

In a scratch extraction run `python Demo/Manim/measure.py .` to reconstruct the slide 4 token matrix. This regenerates files under `Demo/Manim/assets/`. Read rows 0, 105 and 155 of the array `z`, taking the first two features and the last feature.

Run `python attention_row.py` from the extracted project root to reconstruct the attention values on slide 5 from the included apple-pie photo and DeiT weights. The script compares the reconstruction with the model's attention output.

`predict.py` computes the first block's attention mixture separately for illustration. The actual DeiT blocks receive their original inputs. The script compares the resulting logits with each full classifier. `attention_row.py` independently reconstructs the projected attention output in block 12. One attention row cannot explain the final decision.

## Run the single-model preview

For a CPU preview, activate `.venv` and run these commands in the ZIP folder. Remove `--show` for headless use.

```sh
python demo.py --show
python demo.py --image-id bread_pudding/1084705 --output local-data/bread-pudding.png --show
```

Only DeiT runs in this preview. It predicts apple pie for both images. The second is a bread pudding that both classifiers missed. `Demo/run.py --check` runs both classifiers on both examples.

## Credits

Food-101 comes from Lukas Bossard, Matthieu Guillaumin and Luc Van Gool, ECCV 2014. The demo photographs are the test images `apple_pie/3779150` and `bread_pudding/1084705`. [Food-101 dataset](https://data.vision.ee.ethz.ch/cvl/datasets_extra/food-101/)

The project uses the [timm DeiT implementation](https://github.com/huggingface/pytorch-image-models) and [Torchvision ResNet-18 and Food-101 APIs](https://github.com/pytorch/vision). The project freezes both feature extractors, trains a new ten-class linear head for each, and compares them on a common split. See `licenses/` for the DeiT-Tiny model's Apache 2.0 terms and the Torchvision library license.

The original [DeiT research repository](https://github.com/facebookresearch/deit) describes the model family. The executable backbone here comes from timm. Torchvision supplies the ResNet architecture, Food-101 loader and preprocessing. The project code defines the subset, frozen wrappers, cache checks, paired head training, validation selection, scoring, sensitivity experiments and inference traces. AI assistance included implementation, testing and documentation of the reproducibility checks.
