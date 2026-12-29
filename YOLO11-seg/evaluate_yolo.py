"""Full-image FIVES evaluation. Place inside Mark beside yolo_2048.
python evaluate_yolo.py --split val --limit 3
python evaluate_yolo.py --split val
python evaluate_yolo.py --split test
Run full validation first. Test loads the selected cutoff for the same weights.
No training, TXT decoding, or modification of prepared data.
"""
import argparse
import csv
import hashlib
import json
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np
from skimage.morphology import skeletonize

HERE = Path(__file__).resolve().parent
BASE = HERE / "yolo_2048"
AUDIT = BASE / "verification"
DEFAULT = HERE / "runs/yolo11s_partial_v1/weights/best.pt"
SIZE, TILE = 2048, 512
CUTS = (0.2,0.3,0.4,0.5,0.6,0.7)
GRID = {(y,x) for y in range(0,SIZE,TILE) for x in range(0,SIZE,TILE)}



def table(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))

def dataset(folder):
    roots = [folder] + [p for p in folder.iterdir() if p.is_dir()]
    matches = [p for p in roots if (p / "train/Original").is_dir()]
    if len(matches) != 1:
        raise ValueError(f"Specify --data pointing at the folder containing train and test: {folder}")
    return matches[0]

def read(path):
    img = cv2.imdecode(np.fromfile(path, np.uint8), cv2.IMREAD_COLOR)
    if img is None or img.shape != (SIZE, SIZE, 3):
        raise ValueError(f"Expected a 2048 x 2048 image: {path}")
    return img  # BGR in memory. cv2.imencode restores the correct file colors.


def png(path, image):
    ok, encoded = cv2.imencode('.png', image, [cv2.IMWRITE_PNG_COMPRESSION, 2])
    if not ok:
        raise IOError(path)
    encoded.tofile(path)


def mapping(path, split):
    groups = {}
    for r in table(path):
        if r["use"] != split:
            continue
        name = r["name"]
        y, x = int(r["top"]), int(r["left"])
        tag = f"{Path(name).stem}_{y}_{x}"
        items = groups.setdefault(name, {})
        if (y,x) in items or r["tile"] != tag or Path(name).name != name:
            raise ValueError(f"Invalid or duplicate tile: {r}")
        items[y,x] = BASE / "images" / split / (tag + ".png")
    for name, items in groups.items():
        if set(items) != GRID:
            raise ValueError(f"Expected 16 unique tile positions for {name}")
    return groups


def target_reader(data):
    # Team read_mask uses corrected full-resolution masks before FOV clipping.
    fixes = {(r["split"], r["name"]) for r in table(AUDIT/"corrections.csv")}

    def target(r, report):
        split, name = r["split"], r["name"]
        src = data / split
        folder = src / "Ground truth"
        if not folder.exists():
            folder = src / "Ground Truth"
        path = (BASE/"fixed_masks"/f"{split}_{name}" if (split,name) in fixes
                else folder/name)
        m = read(path).max(2) > 127
        if int(m.sum()) != int(report["vessel_pixels"]) + int(report["fov_removed"]):
            raise ValueError(f"Full GT mismatch for {name}. Check preparation version.")
        return m
    return target


def metrics(gt, pred):
    gt, pred = np.asarray(gt, bool), np.asarray(pred, bool)
    tp = int((gt & pred).sum())
    fn, fp = int(gt.sum())-tp, int(pred.sum())-tp
    union = tp + fn + fp
    tn = int(gt.size) - union
    sg, sp = skeletonize(gt), skeletonize(pred)
    a = int((sg & pred).sum()) / max(1, int(sg.sum()))
    b = int((sp & gt).sum()) / max(1, int(sp.sum()))
    dist = cv2.distanceTransform(gt.astype(np.uint8), cv2.DIST_L2, cv2.DIST_MASK_PRECISE)
    thin = sg & (dist <= 2)
    n, hits = int(thin.sum()), int((thin & pred).sum())
    return dict(dice=2*tp/(union+tp) if union else 0.,
                iou=tp/union if union else 0.,
                sensitivity=tp/max(tp+fn,1), specificity=tn/(tn+fp) if tn+fp else None,
                clDice=2*a*b/(a+b) if a+b else float(not union),
                thin_recall=hits/n if n else None, thin_points=n, thin_hits=hits,
                tp=tp, fp=fp, fn=fn, tn=tn)


def predict(model, items, args):
    # Coordinates, never alphabetical ordering, determine each tile's placement.
    positions = sorted(items)
    canvas = np.zeros((SIZE,SIZE), np.uint8)
    for k in range(0, len(positions), args.batch):
        keys = positions[k:k+args.batch]
        images = []
        for key in keys:
            p = items[key]
            im = cv2.imdecode(np.fromfile(p,np.uint8), cv2.IMREAD_COLOR)
            if im is None or im.shape != (TILE,TILE,3):
                raise ValueError(f"Expected 512 x 512: {p}")
            images.append(im)
        results = model.predict(source=images, imgsz=TILE, device=args.device,
                                conf=0.05, iou=args.nms_iou, retina_masks=True,
                                max_det=300, verbose=False, save=False)
        if len(results) != len(keys):
            raise RuntimeError("Missing tile predictions")
        for (y,x), result in zip(keys, results):
            if result.masks is None:
                if result.boxes is not None and len(result.boxes):
                    raise RuntimeError("Detected boxes without segmentation masks")
                continue
            masks = result.masks.data
            if tuple(masks.shape[-2:]) != (TILE,TILE):
                raise ValueError("Unexpected mask resolution")
            if len(masks) >= 300:
                print("Warning: max_det reached", items[y,x])
            # Encode how many cutoffs the strongest covering instance exceeds.
            # This preserves every threshold exactly in one byte per pixel.
            conf = result.boxes.conf.float()[:, None, None]
            prob = (masks.float() * conf).amax(dim=0).cpu().numpy()
            canvas[y:y+TILE,x:x+TILE] = np.searchsorted(np.array(CUTS,np.float32),prob,side="left")
    return canvas


def summarize(scores):
    result = {}
    for key in ("dice","iou","sensitivity","specificity","clDice","thin_recall"):
        values = [s[key] for s in scores if s[key] is not None]
        result[key] = float(np.mean(values)) if values else None
    n = sum(s["thin_points"] for s in scores)
    hits = sum(s["thin_hits"] for s in scores)
    return dict(images=len(scores), mean_per_image=result, thin_points=n,
                thin_hits=hits, thin_recall_pooled=hits/n if n else None,
                images_without_thin_points=sum(s["thin_points"] == 0 for s in scores))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", choices=["val","test"], default="val")
    parser.add_argument("--weights", type=Path, default=DEFAULT)
    parser.add_argument("--data", type=Path, default=HERE.parent/"Original-Dataset")
    parser.add_argument("--mapping", type=Path, default=AUDIT/"tiles.csv")
    parser.add_argument("--nms-iou", type=float, default=0.7)
    parser.add_argument("--device", default="0", help="GPU index or cpu")
    parser.add_argument("--batch", type=int, default=4)
    parser.add_argument("--limit", type=int, help="Preview only, first N full images")
    parser.add_argument("--examples", type=int, default=5)
    args = parser.parse_args()
    if not (0 < args.nms_iou <= 1 and 1 <= args.batch <= 16
            and args.examples >= 0 and (args.limit is None or args.limit > 0)):
        parser.error("Check thresholds, batch, limit and examples")
    if not args.weights.is_file():
        raise FileNotFoundError(f"Missing checkpoint: {args.weights}. Use --weights.")
    cv2.setNumThreads(1)
    data = dataset(args.data)
    split = args.split
    rows = table(AUDIT/"split.csv")
    selected = [r for r in rows if r["use"] == split]
    groups = mapping(args.mapping, split)
    reports = {r["name"]:r for r in table(AUDIT/"conversion_metrics.csv") if r["use"] == split}
    if not (len(selected) == len(groups) == {"val":96,"test":200}[split]
            and set(groups) == set(reports) == {r["name"] for r in selected}):
        raise ValueError("Split, tiles and conversion audit disagree")
    target = target_reader(data)
    selected = selected[:args.limit]
    from ultralytics import YOLO, __version__
    digest = hashlib.sha256(args.weights.read_bytes()).hexdigest()
    calibration = HERE/"evaluation"/f"validation_{digest}_{args.nms_iou}.json"
    if split == "test":
        if not calibration.is_file():
            parser.error("Run --split val without --limit for these weights and NMS IoU first.")
        cut = json.loads(calibration.read_text(encoding="utf8"))["confidence"]
    model = YOLO(str(args.weights.resolve()))
    if model.task != "segment" or len(model.names) != 1:
        raise ValueError("Use the trained single-class vessel segmentation checkpoint")
    preview = "_preview" if args.limit else ""
    out = HERE/"evaluation"/f"{split}{preview}_{datetime.now():%Y%m%d_%H%M%S_%f}"
    (out/"masks").mkdir(parents=True)
    (out/"examples").mkdir()
    print("Saving to", out, flush=True)
    curve = {}
    if split == "val":
        values = []
        for i,r in enumerate(selected,1):
            name = r["name"]
            gt = target(r,reports[name])
            ranks = predict(model, groups[name], args)
            png(out/(name+".ranks.png"), ranks)
            values.append([2*np.count_nonzero(gt & (ranks>j)) /
                           max(1,np.count_nonzero(gt)+np.count_nonzero(ranks>j))
                           for j in range(len(CUTS))])
            print("Validation threshold sweep",i,"/",len(selected),flush=True)
        curve = dict(zip(CUTS,map(float,np.mean(values,axis=0))))
        cut = max(curve,key=curve.get)
    print("Selected confidence cutoff:",cut)
    scores = []
    with (out/"per_image.csv").open("w", newline="", encoding="utf-8") as f:
        for i,r in enumerate(selected,1):
            name = r["name"]
            report = reports[name]
            gt = target(r,report)
            if split == "val":
                cache = out/(name+".ranks.png")
                ranks = cv2.imdecode(np.fromfile(cache,np.uint8),cv2.IMREAD_GRAYSCALE)
                if ranks is None:
                    raise IOError(cache)
                cache.unlink()
            else:
                ranks = predict(model, groups[name], args)
            pred = ranks > CUTS.index(cut)
            s = metrics(gt,pred)
            row = dict(name=name,group=r.get("group",name[-5]),**s)
            if i == 1:
                writer = csv.DictWriter(f,fieldnames=list(row))
                writer.writeheader()
            writer.writerow(row)
            f.flush()
            scores.append(row)
            png(out/"masks"/name, pred.astype(np.uint8)*255)
            if i <= args.examples:
                # BGR. White = overlap, red = missed, blue = extra.
                diff = np.zeros((SIZE,SIZE,3), np.uint8)
                diff[gt & pred] = 255
                diff[gt & ~pred] = (0,0,255)
                diff[pred & ~gt] = (255,0,0)
                png(out/"examples"/(Path(name).stem+"_diff.png"),diff)
                png(out/"examples"/(Path(name).stem+"_gt.png"),gt.astype(np.uint8)*255)
            print(f"{i}/{len(selected)} {name} Dice={s['dice']:.4f} clDice={s['clDice']:.4f}",flush=True)
    result = dict(split=split,preview=bool(args.limit),weights=str(args.weights.resolve()),
                  sha256=digest,ultralytics=__version__,confidence=cut,validation_dice_by_cut=curve,nms_iou=args.nms_iou,
                  thin_definition="GT skeleton with Euclidean distance to background <=2 px; exact hit",
                  **summarize(scores))
    text = json.dumps(result, indent=2, allow_nan=False)
    (out/"summary.json").write_text(text, encoding="utf-8")
    with (out/"summary.csv").open("w",newline="",encoding="utf8") as file:
        writer = csv.DictWriter(file,fieldnames=["group","images",*result["mean_per_image"]])
        writer.writeheader()
        for group in sorted({s["group"] for s in scores}) + ["All"]:
            subset = [s for s in scores if group=="All" or s["group"]==group]
            writer.writerow(dict(group=group, images=len(subset),**summarize(subset)["mean_per_image"]))
    if split=="val" and not args.limit:
        calibration.write_text(text,encoding="utf8")
    print(text, "\nSaved:",out)


if __name__ == "__main__":
    main()
