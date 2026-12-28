"""Fine-tune YOLO11-seg or YOLO26-seg on the 512x512 vessel tiles."""
import argparse
import shutil

from ultralytics import YOLO, settings

from config import CACHE, SEED, WORK

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("model", choices=["yolo11s-seg", "yolo26s-seg"])
    ap.add_argument("--epochs", type=int, default=60)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--imgsz", type=int, default=768, help="tiles are enlarged so thin vessels survive YOLO's coarse masks")
    ap.add_argument("--fraction", type=float, default=1.0)
    a = ap.parse_args()
    settings.update({"sync": False})              # no usage statistics
    (WORK / "weights").mkdir(exist_ok=True)
    tag = a.model + ("_quicktest" if a.fraction < 1 else "")
    net = YOLO(WORK / "weights" / f"{a.model}.pt")
    net.train(data=str(WORK / "yolo" / "data.yaml"), epochs=a.epochs, batch=a.batch, imgsz=a.imgsz, seed=SEED,
              fraction=a.fraction, patience=15, workers=4, mask_ratio=1, overlap_mask=True, mosaic=0.0,
              degrees=20, flipud=0.5, fliplr=0.5, scale=0.2, project=str(WORK / "runs"), name=tag, exist_ok=True)
    shutil.copy2(WORK / "runs" / tag / "weights" / "best.pt", CACHE / f"{tag}.pt")
