"""Score one trained model against the full 2048x2048 masks, overall and per eye condition.

The probability cut-off is chosen on the validation set, then used once on the test set.
"""
import argparse

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

from config import CACHE, GROUPS, PATCH, RESULTS, SIZE
from models import build
from prepare import read_mask

CUTS = [.2, .3, .4, .5, .6, .7]


def unet_predictor(name):
    net = build(name).cuda().eval()
    net.load_state_dict(torch.load(CACHE / f"{name}.pt", weights_only=True))

    def predict(img):
        with torch.autocast("cuda", torch.float16):
            return net(torch.from_numpy(img.copy()).permute(2, 0, 1)[None].cuda()).float().sigmoid()[0, 0]
    return predict


def yolo_predictor(name, imgsz):
    from ultralytics import YOLO
    net = YOLO(CACHE / f"{name}.pt")

    def predict(img):
        """Each pixel gets the confidence of the most confident object covering it."""
        full = torch.zeros(SIZE, SIZE, device="cuda")
        spots = [(r, c) for r in range(0, SIZE, PATCH) for c in range(0, SIZE, PATCH)]
        tiles = [img[r:r + PATCH, c:c + PATCH, ::-1].copy() for r, c in spots]
        for (r, c), out in zip(spots, net.predict(tiles, imgsz=imgsz, conf=.05, retina_masks=True, verbose=False)):
            if out.masks is not None:
                m = out.masks.data.cuda().float() * out.boxes.conf.cuda()[:, None, None]
                full[r:r + PATCH, c:c + PATCH] = m.amax(0)
        return full
    return predict


def counts(p, g):
    tp, fp, fn = (p & g).sum().item(), (p & ~g).sum().item(), (~p & g).sum().item()
    return tp, fp, fn, p.numel() - tp - fp - fn


@torch.no_grad()
def run(predict, use, cuts):
    x, df = np.load(CACHE / f"{use}_x.npy", mmap_mode="r"), pd.read_csv(CACHE / f"{use}.csv")
    rows, maps = [], []
    for i, r in df.iterrows():
        prob = F.interpolate(predict(x[i])[None, None], size=(2048, 2048), mode="bilinear", align_corners=False)[0, 0]
        g = torch.from_numpy(read_mask(r.split, r["name"])).cuda()
        for cut in cuts:
            tp, fp, fn, tn = counts(prob > cut, g)
            rows.append(dict(name=r["name"], group=r.group, cut=cut, dice=2 * tp / max(2 * tp + fp + fn, 1),
                             iou=tp / max(tp + fp + fn, 1), sensitivity=tp / max(tp + fn, 1), specificity=tn / (tn + fp)))
        maps.append((prob[::4, ::4] > cuts[-1]).cpu().numpy())
    return pd.DataFrame(rows), maps, x, df


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("model")
    ap.add_argument("--imgsz", type=int, default=768)
    ap.add_argument("--val-only", action="store_true")
    a = ap.parse_args()
    predict = yolo_predictor(a.model, a.imgsz) if a.model.startswith("yolo") else unet_predictor(a.model)
    val = run(predict, "val", CUTS)[0].groupby("cut").dice.mean()
    cut = val.idxmax()
    print(f"{a.model}: validation Dice by cut-off {val.round(4).to_dict()} -> using {cut}")
    if a.val_only:
        return
    res, maps, x, df = run(predict, "test", [cut])
    res.round(5).to_csv(RESULTS / f"{a.model}_test_per_image.csv", index=False)
    cols = ["dice", "iou", "sensitivity", "specificity"]
    table = res.groupby("group")[cols].mean().rename(index=GROUPS)
    table.loc["All"] = res[cols].mean()
    table.round(4).to_csv(RESULTS / f"{a.model}_test_summary.csv")
    print(table.round(4).to_string())
    print("lowest:", res.nsmallest(5, "dice")[["name", "dice"]].round(3).values.tolist())

    # The middle-ranked photo of each condition: green = correct, red = false alarm, blue = missed
    fig, ax = plt.subplots(2, 4, figsize=(14, 7.4))
    for c, (g, title) in enumerate(GROUPS.items()):
        s = res[res.group == g].sort_values("dice")
        i = s.index[len(s) // 2]
        gt, p = read_mask(df['split'][i], df['name'][i])[::4, ::4], maps[i]
        o = np.zeros((512, 512, 3))
        o[p & gt], o[p & ~gt], o[~p & gt] = (.2, .85, .3), (1, .2, .2), (.3, .5, 1)
        ax[0, c].imshow(x[i]); ax[1, c].imshow(o)
        ax[0, c].set_title(f"{title}\n{df['name'][i]}  Dice {res.dice[i]:.3f}")
        ax[0, c].axis("off"); ax[1, c].axis("off")
    fig.text(.5, .01, "Green = correct, red = false alarm, blue = missed", ha="center")
    fig.tight_layout(rect=(0, .03, 1, 1))
    fig.savefig(RESULTS / f"{a.model}_test_examples.png", dpi=120)


if __name__ == "__main__":
    main()
