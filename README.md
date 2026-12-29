# Retinal Vessel Segmentation on FIVES

Finding blood vessels in eye (fundus) photos, pixel by pixel. We compare four models on the
[FIVES dataset](https://doi.org/10.1038/s41597-022-01564-3) and check whether the results hold for each
eye condition: AMD, diabetic retinopathy, glaucoma and normal eyes.


> **Status:** data preparation is finished. U-Net and SA-UNet are trained and scored
> on the test set. The YOLO models are planned and have not been trained yet.

## Results

Average over the 200 test photos, one training run per model:

| Model | Dice | IoU | Sensitivity | Specificity |
|---|---|---|---|---|
| **U-Net** | **0.892** | **0.816** | 0.878 | **0.994** |
| SA-UNet | 0.871 | 0.782 | **0.883** | 0.990 |

Dice by eye condition (50 photos each):

| Model | AMD | Diabetic retinopathy | Glaucoma | Normal |
|---|---|---|---|---|
| U-Net | 0.921 | 0.894 | 0.850 | 0.904 |
| SA-UNet | 0.896 | 0.872 | 0.828 | 0.888 |

- U-Net scored higher than SA-UNet on 193 of the 200 photos. SA-UNet finds slightly more vessel pixels but marks
  more false ones.
- Both models trained for 60 epochs with the same settings. This does not show that SA-UNet is a weaker design in
  general: each model was trained once, and SA-UNet's chosen cut-off (0.7) was the highest one we tried.
- Glaucoma scores lowest partly because of two very dark photos, `122_G` and `123_G`, where both models fail
  (Dice 0.09 to 0.12). Without them, glaucoma Dice is 0.881 for U-Net and 0.858 for SA-UNet.

Two test photos per eye condition, one lower-scoring and one higher-scoring. White is correct, red is a false alarm,
blue is a missed vessel:

![Comparison of ground truth, U-Net and SA-UNet on eight test photos](results/comparison_grid.png)

A closer look at the area where the two models make the most mistakes:
[`results/comparison_zoom.png`](results/comparison_zoom.png). The eye photos in both figures are from the
[FIVES dataset](https://doi.org/10.6084/m9.figshare.19688169.v1) (Jin et al., 2022).

How each model classified every pixel of the 200 test photos:

![Pixel classification for U-Net and SA-UNet](results/pixel_classes.png)

These percentages pool all pixels, so they differ slightly from the per-photo averages above. Scores for every photo
are in [`results/`](results/).

## Models

| Model | Why it is included | Status |
|---|---|---|
| U-Net (18 layers) | Baseline, from the SA-UNet paper | Trained from scratch |
| [SA-UNet](https://arxiv.org/abs/2004.03696) | The same network plus DropBlock, batch norm and spatial attention | Trained from scratch |
| YOLO11-seg | Instance segmentation, to test an object-based approach on thin vessels | Fine-Tuned |
| YOLO26-seg | Newer version of the same approach | Planned |

Both U-Nets match the parameter counts in the paper (535,793 and 537,299 trainable).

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

## Method

1. Resize to 1024 x 1024 and train on random 512 x 512 patches with flips, rotation, zoom, brightness and contrast.
2. Loss: cross-entropy + Dice, because only about 7.5% of pixels are vessel.
3. Pick the best epoch on the validation set. The vessel cut-off is also chosen there. The test set is only used for final scoring.
4. Report Dice, IoU, sensitivity and specificity against the full 2048 x 2048 masks, overall and per eye condition.

For YOLO, each photo is cut into 512 x 512 tiles and every connected piece of vessel becomes one object.
Redrawing the masks from those polygons gives a Dice of about 0.975, so that is roughly the best YOLO can score.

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

# Planned YOLO comparison: put yolo11s-seg.pt and yolo26s-seg.pt in dl-project/weights first
python yolo_data.py        # convert masks for YOLO
python train_yolo.py yolo11s-seg
python train_yolo.py yolo26s-seg
```

## Files

| File | What it does |
|---|---|
| `src/config.py` | Paths and settings |
| `src/prepare.py` | Fixes masks, splits the data, resizes the photos |
| `src/models.py` | U-Net and SA-UNet |
| `src/train.py` | Trains either U-Net |
| `src/evaluate.py` | Scores a trained model and draws example results |
| `src/figures.py` | Draws the paper-style comparison figures and the pixel chart |
| `src/yolo_data.py`, `src/train_yolo.py` | Data conversion and training for the YOLO models |
| `results/split.csv` | Which set each photo belongs to |
| `results/mask_fixes.csv` | How each of the 18 masks was corrected |

Generated files go to `dl-project` in your home folder. The dataset is not included in this repository.

## Limitations

- FIVES has 800 photos from 573 patients but no patient IDs, so one person's eyes may be in both train and test.
- All photos come from one hospital and one camera model.

## Next steps

None of these have been done yet.

- **Results by photo quality.** FIVES includes a quality sheet that rates every photo as good or poor for lighting and
  colour, blur, and contrast. The scores above already include the poor photos, but are not split by quality. Comparing
  good and poor photos would show how much quality affects each model.
- **Enhancing poor photos.** Try contrast enhancement (CLAHE) and lighting correction before the model sees the photo,
  and check on the validation set whether poor photos improve.
- **YOLO comparison.** Train and score YOLO11-seg and YOLO26-seg.

## References

- Jin, K. et al. FIVES: A Fundus Image Dataset for Artificial Intelligence based Vessel Segmentation. *Sci Data* 9, 475 (2022).
- Guo, C. et al. SA-UNet: Spatial Attention U-Net for Retinal Vessel Segmentation. 2020.
- Ronneberger, O. et al. U-Net: Convolutional Networks for Biomedical Image Segmentation. MICCAI 2015.
