# Reproduction record

The comparison uses the first ten alphabetical Food-101 classes. The reference pipeline extracts frozen training and validation features on CUDA, fits linear heads on CPU, selects by validation accuracy and evaluates test images on CPU. The release preserves the original reference heads, predictions, class map, split and ten-seed table. [reference.json](reference.json) stores their SHA-256 digests, the backbone hashes and the separately recorded CPU table hash.

## Tested setup

Linux, Python 3.12.16, PyTorch 2.11.0+cu128, Torchvision 0.26.0+cu128, timm 1.0.31, Pillow 13.0.0, safetensors 0.8.0, NumPy 2.5.4 and an RTX 4060 Laptop GPU. CPU calculations used up to four PyTorch threads. We also installed PyTorch 2.11.0+cpu and Torchvision 0.26.0+cpu in a separate Python 3.12.16 environment. The CPU-only build regenerated the features, selected epochs 4 and 5, reproduced all 2,500 paired prediction rows byte for byte and matched all ten rows of the CPU seed table. Both environments ran on the same laptop. Other hardware can produce numerical differences.

## Reference replay

| Check | Observation |
|---|---|
| Split regeneration | Both split files matched byte for byte. There were 1,000 training, 250 validation and 2,500 test IDs. |
| Pilot update | Both heads changed after one step. Backbone parameters and buffers remained fixed. Reloaded predictions matched. |
| Original CUDA feature path | Seed 42 selected epochs 4 and 5. Both maximum absolute parameter differences were zero. All ten rows matched [seed_check.csv](seed_check.csv). |
| New heads scored on CPU | The rebuilt CSV matched the reference byte for byte for both CUDA and CPU training features. The two correct counts were 1,872 and 1,824. |
| Additional validation checks | The five held-out fold differences were −1, +2, +17, −2 and −12. The two 20-epoch mean best validation accuracies were 77.76% and 78.88%. [Full output](validation_output.txt) |
| Write protection | Modified class metadata and a damaged reference head each stopped training. Attempts to reuse the original checkpoint directory or prediction CSV failed. The reference hashes were unchanged. |
| Regression tests | 20 tests cover disjoint fold membership, paired gains and losses, validation ties, metrics, ordered rows, stale preprocessing, changed input digests, invalid values, device and head comparisons, reference protection and duplicate groups. |

Exact head equality refers to the learned parameters. A newly serialized checkpoint also records elapsed training time and provenance, so its file digest can differ. The evaluation log identifies the actual head files and digests it used.

## Input preprocessing control

Run `python checks/preprocessing.py` after extracting the standard features. The script reuses the same `fit_epochs` loop as the main study. It calculates correctness for each held-out image at epoch five instead of choosing a checkpoint on that fold. It checks matching image IDs, labels and JPEG digests for each pair of input settings. No model file is updated.

We repeated the run in a directory with only the 1,250 development JPEGs, local backbones, split metadata and development features available to the script. It reproduced [the recorded output](preprocessing_output.txt) exactly. DeiT improved on every fold under the bicubic 248-pixel resize. ResNet lost four, gained seven, tied, lost two and tied, for a net gain of one. These results describe sensitivity to preprocessing. They do not measure a new held-out test accuracy.

## Separate extraction from inference

**Change extraction only.** The CPU feature rebuild produced seed 42 maximum absolute parameter differences of 4.11645e-7 for DeiT and 1.00369e-4 for ResNet. The portable check uses 0.0002 as an empirical upper bound for this setup. It also requires matching class maps, selected epochs, every seed 42 prediction and all rows of [the CPU table](seed_check_cpu.csv). The tolerance does not establish statistical equivalence or guarantee portability to another machine.

To reproduce the comparison from the project root with the full subset and both reference heads, use separate cache directories.

```sh
python cache_features.py --device cuda --cache-dir local-data/features-gpu
python cache_features.py --device cpu --cache-dir local-data/features-cpu
python checks/sensitivity.py --cache-dir local-data/features-gpu --mode exact
python checks/sensitivity.py --cache-dir local-data/features-cpu --mode portable
python checks/compare_devices.py local-data/features-gpu local-data/features-cpu
```

Holding test inference on CPU, these ResNet decisions changed when training features moved from CUDA to CPU. Labels refer to [the class map](../splits/classes.json).

| Seed | True image ID | CUDA features | CPU features |
|---|---|---|---|
| 47 | beignets/459486 | baby back ribs | beignets |
| 47 | breakfast_burrito/1380575 | breakfast burrito | baby back ribs |
| 49 | bread_pudding/2247578 | bread pudding | beef tartare |

The two seed 47 changes cancel in accuracy. ResNet macro F1 moves from 74.4749% to 74.4748%. Seed 49 loses one correct classification and its macro F1 moves from 73.6182% to 73.5762%. These checks keep the main seed 42 result and original ten-run table fixed.

**Change inference only.** With the original heads, `python evaluate.py --device cuda` changed one ResNet decision on `bread_pudding/3224035` from baby back ribs to bread pudding. The CUDA score was 1,825/2,500 (73.00%, macro F1 71.96%). All DeiT labels were identical. This is a different image from the seed 49 case.

## Exact duplicate audit

`python checks/duplicates.py` found matching decoded RGB dimensions and bytes for three pairs.

| Training ID or first test ID | Matching test ID | Action for the sensitivity check |
|---|---|---|
| beef_carpaccio/1769984 (train) | beef_carpaccio/1801501 | Exclude the overlapping test photo. |
| apple_pie/1461580 (test) | apple_pie/1469191 | Keep the first copy. |
| beef_tartare/50022 (test) | beef_tartare/50036 | Keep the first copy. |

There are 3,747 distinct decoded images. Removing the three test rows leaves 1,870 and 1,822 correct out of 2,497. This measures sensitivity of the saved scores to exact repeats. Similar photographs may still exist across partitions.
