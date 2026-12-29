# FR-UNet retinal vessel segmentation on FIVES

**Steven & Mark** · Start with [05 · Results and analysis](05_Results_Analysis.ipynb). The notebooks contain the saved outputs of the original experiment. Reading them requires no installation, GPU, weights or dataset. If GitHub cannot render a large notebook, download it and open it in Jupyter or VS Code without running the cells.

## Recorded experiment

The run used 480 optimization images and 120 validation images from the official training folder. The checkpoint selected at epoch 19 of 30 achieved 88.60% validation Dice. The following results are unweighted means across the 200 official test images at 512 × 512 and a sigmoid threshold of 0.5.

| Dice | MCC | IoU | Sensitivity | Specificity | Precision | Accuracy |
|---:|---:|---:|---:|---:|---:|---:|
| 83.62% | 83.51% | 73.86% | 79.99% | 99.33% | 90.63% | 98.23% |

[Training curves](outputs/curves.png) · [Test examples and error maps](outputs/test/examples.png) · [Per-image results](outputs/test/images.csv) · [Aggregate results](outputs/test/overall.csv)

![Recorded training curves](outputs/curves.png)

## Notebooks

| File | Purpose |
|---|---|
| [01 · EDA](01_EDA.ipynb) | Match image and mask names, check file integrity and summarize native pixel counts, quality and disease. |
| [02 · Preprocessing](02_Preprocessing.ipynb) | Inspect paired transforms and the reproducible seed-23 holdout. Patient separation cannot be confirmed from the available identifiers. |
| [03 · FR-UNet training](03_FR_UNet_Training.ipynb) | Four resolution streams, five averaged logit heads, optimization and validation-based checkpoint selection. |
| [04 · Evaluation](04_Evaluation.ipynb) | Evaluate a locally trained best checkpoint, time forward passes and export test metrics. |
| [05 · Results analysis](05_Results_Analysis.ipynb) | Review the complete archived experiment, subgroup results, failure modes and comparison with the benchmark. |

The archived `outputs/` folder contains the original figures and CSV files. [Run metadata](outputs/run_metadata.json) contains only configuration, validation filenames, epoch numbers and parameter counts exported from the recorded checkpoints. No weights are included. Notebook 05 reads these files on CPU without importing PyTorch. The optional preprocessing illustration uses one local training pair. Without the dataset the demonstration is skipped on re-execution, so open the saved notebook to view it. Local user paths in saved logs have been abbreviated.

## Local setup for a separate run

1. Obtain [FIVES from the authors on Figshare](https://doi.org/10.6084/m9.figshare.19688169.v1). Extract it **outside the repository**. Set `FIVES_ROOT` to the directory containing `train/Original`, `train/Ground truth`, `test/Original`, `test/Ground truth` and `Quality Assessment.xlsx`.
2. Use a Python environment with Jupyter support. For notebooks 01–04, install [CUDA-enabled PyTorch](https://pytorch.org/get-started/locally/) for your GPU first. Install the remaining dependencies with `python -m pip install -r requirements.txt` from this directory. For analysis alone use the packages in the analysis section of requirements.
3. Launch the kernel from this folder or the repository root. Set environment variables before launching Jupyter or use the following in a local setup cell before the path definitions.

```python
import os
os.environ["FIVES_ROOT"] = "/absolute/path/to/extracted/FIVES"
```

Without this variable, the default dataset folder is named `FIVES A Fundus Image Dataset for AI-based Vessel Segmentation` alongside the repository. New outputs go to ignored `runs/local/`. Set `FIVES_RUN` to a separate run directory to change it. Keep the same setting for training and evaluation. Run 01 through 04 in order for a new experiment. Notebook 04 requires the new run's `checkpoints/best.pt`. To resume training, set `RESUME = True` with matching settings and both local checkpoints present. Notebook 05 remains tied to the archived results.

## Method and attribution

The reference is [Fadugba et al., Benchmarking Retinal Blood Vessel Segmentation Models for Cross-Dataset and Cross-Disease Generalization](https://arxiv.org/abs/2406.14994) and its [official implementation](https://github.com/berenslab/Retinal-Vessel-Segmentation-Benchmark). We used DiceBCE, Adam (learning rate 0.0001, weight decay 0.00001), cosine annealing with T_max 40 and FP16 AMP on an RTX 4050 Laptop GPU. The paper used 70 epochs and batches of four. We accumulated four single-image passes. Batch normalization and soft Dice still operate per image. Validation uses fixed unaugmented images. CLAHE uses the paper's clip 2 and an 8 × 8 grid. The benchmark code uses 1.5. This is a separate experiment.

FIVES examples and annotations are credited to Kai Jin, Xingru Huang, Jingxin Zhou, Yunxiang Li, Yan Yan, Yibao Sun, Qianni Zhang, Yaqi Wang and Juan Ye (2022). [Dataset and source](https://doi.org/10.6084/m9.figshare.19688169.v1) · [Dataset paper](https://doi.org/10.1038/s41597-022-01564-3) · [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Selected examples were resized, contrast-enhanced, cropped, transformed or annotated with masks, predictions and errors for analysis. The original dataset, standalone images and masks, workbook and model checkpoints are excluded.
