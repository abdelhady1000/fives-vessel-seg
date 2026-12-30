# Retinal Vessel Segmentation on FIVES

Finding blood vessels in eye (fundus) photos, pixel by pixel. We compare four models on the
[FIVES dataset](https://doi.org/10.1038/s41597-022-01564-3) and check whether the results hold for each
eye condition: AMD, diabetic retinopathy, glaucoma and normal eyes.


**[Read the full project documentation (PDF)](docs/final_discussion.pdf)**

> **Status:** finished. All four models are trained and scored on the 200 test photos.

## Results

Average over the 200 test photos, one training run per model. Three models were scored on the full 2048 x 2048 masks:

| Model | Dice | IoU | Sensitivity | Specificity |
|---|---|---|---|---|
| **U-Net** | **0.892** | **0.816** | 0.878 | **0.994** |
| SA-UNet | 0.871 | 0.782 | **0.883** | 0.990 |
| YOLO11s-seg (reported) | 0.865 | 0.771 | 0.857 | 0.992 |

FR-UNet was scored on masks reduced to 512 x 512, so U-Net and SA-UNet were scored that way too:

| Model | Dice | IoU | Sensitivity | Specificity |
|---|---|---|---|---|
| **U-Net** | **0.841** | 0.734 | 0.814 | 0.991 |
| FR-UNet | 0.836 | **0.739** | 0.800 | **0.993** |
| SA-UNet | 0.823 | 0.708 | **0.818** | 0.988 |

**Do not compare scores across the two tables.** The smaller masks alone lower U-Net by 0.05.

![Mean Dice of all four models by eye condition, at both scoring sizes](results/comparison_scores.png)

- YOLO11s-seg values are the averages reported by the team member who trained it. Its weights, masks and per-photo
  scores are not in this repository, so they were not reproduced and there is no picture of its results.
- At 512 x 512, FR-UNet beats U-Net on 130 of the 200 photos. It is better on good photos (0.893 against 0.866) but
  falls further on poor ones (0.724 against 0.793).
- FR-UNet was trained on the original photos and masks, without our corrections.
- U-Net scored higher than SA-UNet on 193 of the 200 photos. SA-UNet finds slightly more vessel pixels but marks
  more false ones.
- U-Net and SA-UNet trained for 60 epochs with the same settings. This does not show that SA-UNet is a weaker design in
  general: each model was trained once, and SA-UNet's chosen cut-off (0.7) was the highest one we tried.
- Glaucoma scores lowest partly because of two very dark photos, `122_G` and `123_G`, where both U-Nets fail
  (Dice 0.09 to 0.12). Without them, glaucoma Dice is 0.881 for U-Net and 0.858 for SA-UNet.

U-Net, SA-UNet and FR-UNet on the same four photos at 512 x 512. White is correct, red is a false alarm, blue is a
missed vessel:

![Ground truth, U-Net, SA-UNet and FR-UNet on four test photos](results/comparison_three_models.png)

U-Net and SA-UNet at full size, with two test photos per eye condition, one lower-scoring and one higher-scoring. White is correct, red is a false alarm,
blue is a missed vessel:

![Comparison of ground truth, U-Net and SA-UNet on eight test photos](results/comparison_grid.png)

A closer look at the area where the two models make the most mistakes:
[`results/comparison_zoom.png`](results/comparison_zoom.png). The eye photos in both figures are from the
[FIVES dataset](https://doi.org/10.6084/m9.figshare.19688169.v1) (Jin et al., 2022).

How U-Net and SA-UNet classified every pixel of the 200 test photos:

![Pixel classification for U-Net and SA-UNet](results/pixel_classes.png)

These percentages pool all pixels, so they differ slightly from the per-photo averages above. Scores for every photo
are in [`results/`](results/).

## Models

| Model | Why it is included | Status |
|---|---|---|
| U-Net (18 layers) | Baseline, from the SA-UNet paper | Trained from scratch |
| [SA-UNet](https://arxiv.org/abs/2004.03696) | The same network plus DropBlock, batch norm and spatial attention | Trained from scratch |
| [YOLO11s-seg](https://docs.ultralytics.com/models/yolo11/) | A different approach: finds vessel pieces as separate objects | Pretrained, then fine-tuned |
| [FR-UNet](https://doi.org/10.1109/JBHI.2022.3188710) | Keeps a full-size path through the whole network | Trained from scratch |

Both U-Nets match the parameter counts in the paper (535,793 and 537,299 trainable). YOLO11s-seg has
10.1 million parameters and FR-UNet has 5.7 million.

## Data

FIVES has 800 photos at 2048 x 2048 with expert-drawn vessel masks. We found and handled these problems:

| Problem | What we did |
|---|---|
| 5 training photos are exact copies of other training photos | Removed, with their masks |
| 1 pair of identical photos in the test set | Kept, so the official test set is unchanged |
| 18 masks have a stray line along the image edge | Line erased; 14 training masks also moved back 1-2 pixels, because that matched the photo better |
| Text in the corner of some photos | Everything outside the eye is blacked out |
| 2 almost black photos with empty masks | Kept in training, never used for validation |

| Set | AMD | Diabetic retinopathy | Glaucoma | Normal | Total |
|---|---|---|---|---|---|
| Train | 121 | 126 | 126 | 126 | 499 |
| Validation | 24 | 24 | 24 | 24 | 96 |
| Test | 50 | 50 | 50 | 50 | 200 |

Neighbouring images are kept in the same set when splitting train and validation, because they often look like
the same patient. The full split is in [`results/split.csv`](results/split.csv) and every mask fix is in
[`results/mask_fixes.csv`](results/mask_fixes.csv).

## Preprocessing for each model

| Step | U-Net and SA-UNet | YOLO11s-seg | FR-UNet |
|---|---|---|---|
| Data | Corrected, as above | Corrected, as above | Original 600 photos and masks |
| Training / validation | 499 / 96 | 499 / 96 | 480 / 120, random |
| Input | Resized to 1024, random 512 patches | Full 2048, cut into 16 tiles of 512 | Whole photo resized to 512 |
| Contrast | Random changes in training | Library defaults | CLAHE on every photo |
| Label | Pixel mask | One polygon per vessel piece | Pixel mask |
| Reason | Small networks that accept any size | Learns objects, and thin vessels need full size | Its full-size path needs a lot of memory |

## Method

These steps are for U-Net and SA-UNet. The other two are described in the [documentation](docs/final_discussion.pdf).


1. Resize to 1024 x 1024 and train on random 512 x 512 patches with flips, rotation, zoom, brightness and contrast.
2. Loss: cross-entropy + Dice, because only about 7.5% of pixels are vessel.
3. Pick the best epoch on the validation set. The vessel cut-off is also chosen there. The test set is only used for final scoring.
4. Report Dice, IoU, sensitivity and specificity against the full 2048 x 2048 masks, overall and per eye condition.

## Run it

1. Download FIVES from [figshare](https://doi.org/10.6084/m9.figshare.19688169.v1) and extract it into `Dataset/`.
2. Remove the duplicate training photos and their masks: `39_A`, `97_A`, `118_A`, `121_A`, `134_A`.
3. Install the packages. For GPU training, install PyTorch with CUDA from [pytorch.org](https://pytorch.org) first.

```
pip install -r requirements.txt
cd src
python prepare.py          # fix masks, split, resize
python train.py unet
python train.py sa_unet --patience 60    # run all 60 epochs
python evaluate.py unet    # choose the cut-off on validation, then score the test set
python evaluate.py sa_unet
python figures.py          # comparison figures and pixel chart
python compare.py          # tables and figures for all four models
```

**YOLO11s-seg.** Put the pretrained `yolo11s-seg.pt` in `YOLO11-seg/weights/`, then run this from the main folder:

```
python YOLO11-seg/prepare_yolo.py --data Dataset
python YOLO11-seg/verify_dataloader.py
python YOLO11-seg/train_yolo_partial.py
python YOLO11-seg/evaluate_yolo.py --split val --data Dataset     # chooses the cut-off
python YOLO11-seg/evaluate_yolo.py --split test --data Dataset
```

**FR-UNet.** Run the notebooks in [`FR-Unit/`](FR-Unit/) in order. They need all 600 original training photos, so use a
separate copy of FIVES without step 2.

## Files

| File | What it does |
|---|---|
| `src/config.py` | Paths and settings |
| `src/prepare.py` | Fixes masks, splits the data, resizes the photos |
| `src/models.py` | U-Net and SA-UNet |
| `src/train.py` | Trains either U-Net |
| `src/evaluate.py` | Scores a trained model and draws example results |
| `src/figures.py` | Draws the paper-style comparison figures and the pixel chart |
| `src/compare.py` | Compares all four models |
| `YOLO11-seg/` | Prepares the tiles, trains and scores YOLO11s-seg |
| `FR-Unit/` | FR-UNet notebooks and their saved results |
| `results/comparison_all_models.csv` | Every score in the tables above |
| `results/split.csv` | Which set each photo belongs to |
| `results/mask_fixes.csv` | How each of the 18 masks was corrected |

Generated files go to `dl-project` in your home folder. The dataset is not included in this repository.

## Limitations

- The models differ in resolution, training length and, for FR-UNet, training data. The results compare complete
  approaches, not architectures alone.
- FIVES has 800 photos from 573 patients but no patient IDs, so one person's eyes may be in both train and test.
- All photos come from one hospital and one camera model.

## References

- Jin, K. et al. FIVES: A Fundus Image Dataset for Artificial Intelligence based Vessel Segmentation. *Sci Data* 9, 475 (2022).
- Guo, C. et al. SA-UNet: Spatial Attention U-Net for Retinal Vessel Segmentation. 2020.
- Jocher, G., Qiu, J. Ultralytics YOLO11. 2024.
- Liu, W. et al. Full-Resolution Network and Dual-Threshold Iteration for Retinal Vessel and Coronary Angiograph Segmentation. *IEEE JBHI* 26(9), 2022.
- Fadugba, J. et al. Benchmarking Retinal Blood Vessel Segmentation Models for Cross-Dataset and Cross-Disease Generalization. 2024.
- Ronneberger, O. et al. U-Net: Convolutional Networks for Biomedical Image Segmentation. MICCAI 2015.
