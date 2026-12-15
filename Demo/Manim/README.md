# Can one patch change a distant one?

This silent four-minute Manim animation follows Food-101 test image apple_pie/3779150. It uses measured forward passes and illustrative timing. The final classifications refer to the unmodified image.

## Reproduce the measurements

Run `python predict.py .` from the Project folder to check both predictions. Run `python Demo/Manim/measure.py .` in the same project environment to regenerate the animation arrays. The measurement script verifies patch projection, all 12 transformer blocks, both sets of logits and the saved winning labels. It also checks the scaled dot product and the weighted sum against the model tensors.

## Calculations in the video

| Time | What to follow |
|---|---|
| 0:00 | The command begins the simulation. Can green patch 155 at the lower left affect gold patch 105 near the center? |
| 0:25 | Patch 105 contains 16 × 16 pixels. The selected pixel has RGB intensities of 193, 142 and 91. |
| 0:45 | Normalize the 768 values. The first projection row applies one learned weight per input and adds a bias, producing about −1.171. Repeat for 192 features. |
| 1:05 | Select query 105 and key 155 in block 1, head 2. Multiply corresponding coordinates, sum 64 products and divide by √64. |
| 1:30 | The dot product is about 23.9985. Its scaled score is about 3.000. Exponentiating and dividing by the total over all 197 scores gives about 0.86%. |
| 1:48 | Follow the first coordinate of the values for 105, 107 and 155. Their weighted contributions are about +0.00853, −0.00350 and −0.00064. |
| 2:00 | The number line widens as the other 194 values bring the sum to +0.06161. Repeat for all 64 coordinates in this head. |
| 2:20 | Replace the 16 × 16 pixels of patch 155 with black in the 224 × 224 crop. Leave every other pixel and model weight unchanged. Compare the internal outputs with the original forward pass. |
| 2:40 | Each colored location has at least one channel whose absolute change exceeds 0.000001. The gold marker follows the nearest spatial location to the center of patch 105. |
| 3:15 | Restore the original image. Follow the spatial average of 512 ResNet channels and the 192 features of the final DeiT class token into independent linear classifiers. |
| 3:45 | Softmax over ten classes yields the displayed rankings. ResNet favors baklava at 54.6%. DeiT identifies apple pie at 45.4%. |

## What the experiment measures

| Sampled output | Changed locations | Largest absolute change at the gold marker |
|---|---:|---:|
| ResNet first convolution | 110 of 12,544 | 0 |
| ResNet stage 1 | 150 of 3,136 | 0 |
| ResNet stage 2 | 107 of 784 | 0 |
| ResNet stage 3 | 70 of 196 | 0.000415 |
| ResNet stage 4 | 49 of 49 | 0.795695 |
| DeiT block 1 | 196 of 196 patches | 0.008393 |

The DeiT map compares all patch outputs after the first complete block. The CNN grid changes resolution across stages. Compare when the marked location changes, since the two networks have different channel scales and spatial resolutions. These counts describe one intervention on one image. They cannot establish why either classifier chose a dish or explain the test accuracy gap. Slide 6 examines a different query, the class token in block 12, head 1.

Only the displayed arithmetic is rounded. The trajectories and sequential reveals illustrate operations that can execute in parallel. The arithmetic prioritizes one head, with the remaining heads, residual and feed-forward operations included in the measured outputs.

## Render

The assets directory includes the measured arrays. In this directory, run `bash render.sh` with Python 3.12, Manim Community 0.19.2, Cairo, FFmpeg and the fonts Noto Sans, Noto Sans Mono and Liberation Serif. Manim renders twelve segments in groups of three. The join script verifies every segment and decodes the final silent MP4.
