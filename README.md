# Retinal Vessel Segmentation on FIVES

Finding blood vessels in eye (fundus) photos, pixel by pixel. We compare four models on the
[FIVES dataset](https://doi.org/10.1038/s41597-022-01564-3) and check whether the results hold for each
eye condition: AMD, diabetic retinopathy, glaucoma and normal eyes.

Course project for AIS412 Deep Learning, Nile University, Fall 2026.

> **Status:** data preparation is finished. Training is the next step, and results will be added here.

## Models

| Model | Why it is included |
|---|---|
| U-Net (18 layers) | Baseline, from the SA-UNet paper |
| [SA-UNet](https://arxiv.org/abs/2004.03696) | The same network plus DropBlock, batch norm and spatial attention |
| YOLO11-seg | Instance segmentation, to test an object-based approach on thin vessels |
| YOLO26-seg | Newer version of the same approach |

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
3. Pick the best epoch on the validation set. The test set is used once, at the end.
4. Report Dice, IoU, sensitivity and specificity, overall and per eye condition.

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
python train.py sa_unet
python yolo_data.py        # convert masks for YOLO
```

Generated files go to `dl-project` in your home folder. The dataset is not included in this repository.

## Limitations

- FIVES has 800 photos from 573 patients but no patient IDs, so one person's eyes may be in both train and test.
- All photos come from one hospital and one camera model.

## References

- Jin, K. et al. FIVES: A Fundus Image Dataset for Artificial Intelligence based Vessel Segmentation. *Sci Data* 9, 475 (2022).
- Guo, C. et al. SA-UNet: Spatial Attention U-Net for Retinal Vessel Segmentation. 2020.
- Ronneberger, O. et al. U-Net: Convolutional Networks for Biomedical Image Segmentation. MICCAI 2015.
