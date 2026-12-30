from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch

from ultralytics.cfg import get_cfg
from ultralytics.data.build import build_yolo_dataset, build_dataloader
from ultralytics.data.utils import check_det_dataset


ROOT = Path(__file__).resolve().parent
DATA_YAML = ROOT / "yolo_2048" / "data.yaml"

BATCH_SIZE = 4
IMAGE_SIZE = 512


def main():

    # Load dataset configuration
    data = check_det_dataset(str(DATA_YAML))

    print("Classes:", data["names"])
    print("Number of classes:", data["nc"])

    # YOLO configuration
    cfg = get_cfg()

    cfg.task = "segment"
    cfg.imgsz = IMAGE_SIZE
    cfg.batch = BATCH_SIZE
    cfg.mask_ratio = 1
    cfg.overlap_mask = True
    cfg.rect = False
    cfg.cache = False

    # Read training images without random augmentation
    dataset = build_yolo_dataset(
        cfg=cfg,
        img_path=data["train"],
        batch=BATCH_SIZE,
        data=data,
        mode="val",
        rect=False,
        stride=32
    )

    # Create DataLoader
    loader = build_dataloader(
        dataset=dataset,
        batch=BATCH_SIZE,
        workers=0,
        shuffle=True
    )

    # Load one batch
    batch = next(iter(loader))

    images = batch["img"]
    masks = batch["masks"]
    classes = batch["cls"]
    boxes = batch["bboxes"]

    # Recent Ultralytics versions return one mask per object in "val" mode
    # instead of one overlap map per tile. Join them into one map per tile.
    if not dataset.transforms.transforms[-1].mask_overlap:
        merged = torch.zeros(len(images), *masks.shape[-2:])
        for mask, tile in zip(masks, batch["batch_idx"].long().view(-1)):
            merged[tile] = torch.maximum(merged[tile], (mask > 0).float())
        masks = merged

    print("\n========== DATASET INFO ==========")

    print("Dataset size:", len(dataset))
    print("Image shape:", images.shape)
    print("Mask shape:", masks.shape)
    print("Class shape:", classes.shape)
    print("Bounding boxes shape:", boxes.shape)

    print("Image dtype:", images.dtype)
    print("Mask dtype:", masks.dtype)

    print("Unique classes:", torch.unique(classes))
    print("Image min:", images.min().item())
    print("Image max:", images.max().item())

    # Verify dimensions and labels
    assert len(dataset) == 7984
    assert images.shape == (4, 3, 512, 512)
    assert masks.shape == (4, 512, 512)
    assert torch.all(classes == 0)

    print("\nDataLoader checks passed.")

    # Visualize actual YOLO masks
    fig, axes = plt.subplots(
        BATCH_SIZE, 3,
        figsize=(14, 16)
    )

    for i in range(BATCH_SIZE):

        image = images[i].permute(1, 2, 0).cpu().numpy()

        mask = masks[i].cpu().numpy() > 0

        overlay = image.copy()

        overlay[mask] = (
            0.4 * image[mask]
            + 0.6 * np.array([0, 255, 0])
        ).astype(np.uint8)

        axes[i, 0].imshow(image)
        axes[i, 0].set_title(Path(batch["im_file"][i]).name)

        axes[i, 1].imshow(mask, cmap="gray")
        axes[i, 1].set_title("YOLO Ground Truth Mask")

        axes[i, 2].imshow(overlay)
        axes[i, 2].set_title("Vessel Overlay")

        for ax in axes[i]:
            ax.axis("off")

    plt.tight_layout()

    output = ROOT / "YOLO_DataLoader_Check.png"

    plt.savefig(output, dpi=150, bbox_inches="tight")

    print("Visualization saved:", output)

    plt.show()


if __name__ == "__main__":
    main()