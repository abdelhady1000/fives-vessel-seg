"""FIVES YOLO11s-seg partial fine-tuning. Save this file inside Mark/.
python train_yolo_partial.py             # first run or auto-resume
python train_yolo_partial.py --resume    # require a resumable checkpoint
python train_yolo_partial.py --batch 2   # reduce batch if needed
python train_yolo_partial.py --name yolo11s_partial_v2  # separate experiment
Only use trusted local .pt files. Never start two processes for the same run.
"""
import argparse
from multiprocessing import freeze_support
import os
from pathlib import Path
import re
import sys

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "yolo_2048" / "data.yaml"
BASE = ROOT / "weights" / "yolo11s-seg.pt"
RUNS = ROOT / "runs"
EPOCHS = 25
FREEZE = 5


def verify_data():
    import yaml
    if not DATA.is_file():
        raise SystemExit(f"Missing {DATA}. Put train_yolo_partial.py directly in Mark/.")
    cfg = yaml.safe_load(DATA.read_text(encoding="utf-8-sig"))
    if cfg.get("names") not in ({0: "vessel"}, ["vessel"]):
        raise SystemExit("Expected the single class vessel in data.yaml.")
    if Path(cfg["path"]).resolve() != DATA.parent.resolve():
        raise SystemExit(f"Check data.yaml path. Expected {DATA.parent}")
    for split, count in (("train", 7984), ("val", 1536)):
        if cfg.get(split) != f"images/{split}":
            raise SystemExit(f"Check {split} in data.yaml.")
        images = {p.stem for p in (DATA.parent/"images"/split).glob("*.png")}
        labels = {p.stem for p in (DATA.parent/"labels"/split).glob("*.txt")}
        if len(images) != count or labels != images:
            raise SystemExit(f"{split}: expected {count} matched PNG/TXT pairs. "
                             f"Found {len(images)} images, {len(labels)} labels.")
        print(f"{split}: {count} matched pairs")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--name", default="yolo11s_partial_v1")
    parser.add_argument("--batch", type=int, choices=[1, 2, 4], default=None)
    parser.add_argument("--workers", type=int, default=0)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--resume", action="store_true", help="Never start from scratch")
    mode.add_argument("--checkpoint", type=Path, help="Recover from epoch*.pt in this run's weights folder")
    args = parser.parse_args()
    if not re.fullmatch(r"yolo11s_partial_[A-Za-z0-9_-]+", args.name) or args.workers < 0:
        parser.error("Use a yolo11s_partial_ run name and a non-negative worker count.")
    run = RUNS / args.name
    weights = run / "weights"
    last = weights / "last.pt"
    done = run / "completed.txt"
    if done.exists():
        print(f"Training already completed. Best: {weights/'best.pt'}")
        return
    checkpoint = args.checkpoint.resolve() if args.checkpoint else last
    if args.checkpoint and (checkpoint.parent != weights.resolve() or checkpoint.suffix != ".pt"):
        parser.error(f"Choose a .pt checkpoint inside {weights}")
    resume = checkpoint.is_file()
    if not resume:
        if args.resume or args.checkpoint:
            raise SystemExit(f"No checkpoint at {checkpoint}. No new run started.")
        if run.exists() and (any(run.glob('weights/*.pt')) or (run/'results.csv').exists()):
            raise SystemExit("Previous results exist without last.pt. Use --checkpoint or a new --name.")
        if not BASE.is_file():
            raise SystemExit(f"Pretrained weights missing: {BASE}")

    os.chdir(ROOT)
    # Keep temporary files, Torch downloads and optional AMP checks on the project drive.
    temp = ROOT / 'runtime' / 'temp'
    temp.mkdir(parents=True, exist_ok=True)
    for key in ('TEMP', 'TMP', 'TMPDIR'):
        os.environ[key] = str(temp)
    os.environ.setdefault("TORCH_HOME", str(ROOT/"runtime"/"torch"))
    verify_data()
    import torch
    import ultralytics
    from ultralytics import YOLO
    if not torch.cuda.is_available():
        raise SystemExit("CUDA unavailable in this Python environment. Aborting before training.")
    print("Ultralytics", ultralytics.__version__, "| GPU:", torch.cuda.get_device_name(0))
    print("Run directory:", run, flush=True)
    try:
        model = YOLO(str(checkpoint if resume else BASE))
    except Exception as exc:
        if resume:
            raise SystemExit(f"Cannot load {checkpoint}: {exc}. Use --checkpoint with an intact epoch*.pt.")
        raise
    if model.task != "segment":
        raise SystemExit("Expected a YOLO segmentation model.")
    if resume:
        state = model.ckpt or {}
        saved = state.get("train_args", {})
        completed = int(state.get("epoch", -1)) + 1
        if completed >= EPOCHS or completed <= 0 or state.get("optimizer") is None:
            raise SystemExit("Finished or stripped checkpoint. No training restarted. Check best.pt and results.csv.")
        if (saved.get("epochs") != EPOCHS or Path(saved.get("data") or "").resolve() != DATA.resolve()
                or saved.get("freeze") != FREEZE or saved.get("name") != args.name
                or Path(saved.get("project") or "").resolve() != RUNS.resolve()):
            raise SystemExit("Checkpoint settings do not match this experiment.")
        batch = args.batch or int(saved["batch"])
        print(f"Resuming at epoch {completed+1}/{EPOCHS} from {checkpoint.name}", flush=True)
        options = dict(resume=True, batch=batch, workers=args.workers, device=0)
    else:
        print("Starting partial fine-tuning from YOLO11s-seg pretrained weights.", flush=True)
        options = dict(
            data=str(DATA), project=str(RUNS), name=args.name, exist_ok=True,
            epochs=EPOCHS, imgsz=512, batch=args.batch or 4, device=0,
            pretrained=True, freeze=FREEZE, optimizer="AdamW", lr0=0.001,
            weight_decay=0.0005, cos_lr=True, warmup_epochs=3.0,
            patience=7, amp=True, mask_ratio=1, overlap_mask=True,
            mosaic=0.0, close_mosaic=0, seed=42, workers=args.workers,
            cache=False, val=True, plots=True, save=True, save_period=5,
        )
    def check_training(trainer):
        if Path(trainer.save_dir).resolve() != run.resolve():
            raise RuntimeError("Unexpected output directory.")
        if resume and trainer.start_epoch != completed:
            raise RuntimeError("Resume epoch mismatch. Stopping before the first batch.")
        layers = trainer.model.model
        frozen = list(layers[:FREEZE].parameters())
        if not frozen or any(p.requires_grad for p in frozen):
            raise RuntimeError("Backbone freeze check failed.")
        params = list(trainer.model.parameters())
        trainable = sum(p.numel() for p in params if p.requires_grad)
        total = sum(p.numel() for p in params)
        if not trainable:
            raise RuntimeError("No trainable parameters.")
        print(f"Verified frozen modules 0-4. Trainable parameters: {trainable:,}/{total:,}", flush=True)

    model.add_callback("on_train_start", check_training)
    try:
        model.train(**options)
    except KeyboardInterrupt:
        print("\nInterrupted. Run the same command to continue from the last saved epoch.")
        sys.exit(130)
    except torch.cuda.OutOfMemoryError:
        print("CUDA out of memory. Retry with --batch 2 or --batch 1.", file=sys.stderr)
        raise
    if not last.is_file() or not (weights/"best.pt").is_file():
        raise SystemExit("Training returned without expected weights. Check the run log.")
    done.write_text("Training returned successfully, including possible early stopping.\n", encoding="utf-8")
    print("Best checkpoint:", weights / "best.pt")
    print("Metrics:", run / "results.csv")


if __name__ == "__main__":
    freeze_support()
    main()
