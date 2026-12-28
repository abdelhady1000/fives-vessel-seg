"""Comparison figures in the style of the SA-UNet paper (Figs. 5 and 6), plus pixel counts for all test photos.

Photos are picked by rule, not by eye: in each eye condition they are ranked by the average Dice of both models,
and the ones a quarter and three quarters of the way up are shown.
"""
import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from matplotlib.patches import ConnectionPatch, Patch, Rectangle

from config import CACHE, GROUPS, RESULTS
from evaluate import unet_predictor
from prepare import read_mask

MODELS = {"unet": "U-Net", "sa_unet": "SA-UNet"}
WHITE, RED, BLUE = (255, 255, 255), (255, 60, 50), (40, 170, 255)
KEY = [Patch(fc="white", ec="grey", label="Correct vessel"), Patch(fc=np.array(RED) / 255, label="False alarm"),
       Patch(fc=np.array(BLUE) / 255, label="Missed vessel")]
FULL, BOX = 2048, 300


def differences(p, g):
    o = np.zeros((*g.shape, 3), np.uint8)
    o[p & g], o[p & ~g], o[~p & g] = WHITE, RED, BLUE
    return o


def show(ax, img, size=640):
    if img.dtype == bool:
        img = img.astype(np.uint8) * 255
    ax.imshow(cv2.resize(img, (size, size), interpolation=cv2.INTER_AREA), cmap="gray", vmin=0, vmax=255,
              extent=(0, FULL, FULL, 0))
    ax.set_xticks([]); ax.set_yticks([])


@torch.no_grad()
def predict_all(names, res):
    x = np.load(CACHE / "test_x.npy", mmap_mode="r")
    row = {n: i for i, n in enumerate(pd.read_csv(CACHE / "test.csv")["name"])}
    photos = {n: cv2.resize(np.array(x[row[n]]), (FULL, FULL), interpolation=cv2.INTER_CUBIC) for n in names}
    preds = {}
    for m in MODELS:
        net, cut = unet_predictor(m), res[m].cut.iloc[0]
        for n in names:
            p = F.interpolate(net(x[row[n]])[None, None], size=(FULL, FULL), mode="bilinear", align_corners=False)
            preds[m, n] = (p[0, 0] > cut).cpu().numpy()
    return photos, preds


def grid(names, res, photos, preds, truth):
    """Like Fig. 6: photos in columns, one row per result."""
    rows = ["Photo", "Ground truth", "U-Net", "U-Net\ndifferences", "SA-UNet", "SA-UNet\ndifferences"]
    fig, ax = plt.subplots(len(rows), len(names), figsize=(2 * len(names), 2.12 * len(rows) + .9))
    for c, n in enumerate(names):
        show(ax[0, c], photos[n]); show(ax[1, c], truth[n])
        ax[0, c].set_title(f"{GROUPS[res['unet'].group[n]]}\n{n[:-4]}", fontsize=10)
        for k, m in enumerate(MODELS):
            show(ax[2 + 2 * k, c], preds[m, n]); show(ax[3 + 2 * k, c], differences(preds[m, n], truth[n]))
            ax[3 + 2 * k, c].set_xlabel(f"Dice {res[m].dice[n]:.3f}", fontsize=10)
    for r, t in enumerate(rows):
        ax[r, 0].set_ylabel(t, fontsize=11)
    fig.legend(handles=KEY, loc="lower center", ncol=3, fontsize=11, frameon=False)
    fig.tight_layout(rect=(0, .03, 1, 1), pad=.4)
    fig.savefig(RESULTS / "comparison_grid.png", dpi=170)


def zoom(names, res, photos, preds, truth):
    """Like Fig. 5: a red box on each picture, enlarged below. The box sits where the two models make most mistakes."""
    cols = ["Photo", "Ground truth", "U-Net", "SA-UNet"]
    fig, ax = plt.subplots(2 * len(names), 4, figsize=(10, 4.55 * len(names) + .5),
                           gridspec_kw=dict(height_ratios=[1, .75] * len(names)))
    for i, n in enumerate(names):
        g = truth[n]
        wrong = sum((preds[m, n] ^ g).astype(np.float32) for m in MODELS)
        score = cv2.boxFilter(wrong, -1, (BOX, BOX))[BOX // 2:-BOX // 2, BOX // 2:-BOX // 2]
        y, x = np.unravel_index(score.argmax(), score.shape)
        for c, img in enumerate([photos[n], g] + [differences(preds[m, n], g) for m in MODELS]):
            top, low = ax[2 * i, c], ax[2 * i + 1, c]
            show(top, img)
            crop = img[y:y + BOX, x:x + BOX]
            low.imshow(crop, cmap="gray", interpolation="nearest", extent=(0, 1, 0, 1))
            low.set_xticks([]); low.set_yticks([])
            for s in low.spines.values():
                s.set(color="red", linewidth=1.6)
            top.add_patch(Rectangle((x, y), BOX, BOX, fill=False, ec="red", lw=1.4))
            for dx in (0, 1):
                fig.add_artist(ConnectionPatch((x + dx * BOX, y + BOX), (dx, 1), "data", "data", axesA=top, axesB=low,
                                               color="red", ls="--", lw=.9))
            title = cols[c] if c < 2 else f"{cols[c]}  Dice {res[list(MODELS)[c - 2]].dice[n]:.3f}"
            top.set_title(title, fontsize=11)
        ax[2 * i, 0].set_ylabel(f"{GROUPS[res['unet'].group[n]]}  ({n[:-4]})", fontsize=11)
    fig.legend(handles=KEY, loc="lower center", ncol=3, fontsize=11, frameon=False)
    fig.tight_layout(rect=(0, .02, 1, 1), pad=.5)
    fig.savefig(RESULTS / "comparison_zoom.png", dpi=150)


def pixel_classes(res):
    """How every pixel of all 200 test photos was classified, from the saved full-size scores."""
    vessel = pd.Series({n: int(read_mask("test", n).sum()) for n in res["unet"].index})
    fig, ax = plt.subplots(1, 2, figsize=(8.6, 4))
    out = []
    for a, (m, title) in zip(ax, MODELS.items()):
        tp = (res[m].sensitivity * vessel).sum(); fp = ((1 - res[m].specificity) * (FULL ** 2 - vessel)).sum()
        fn = vessel.sum() - tp; tn = FULL ** 2 * len(vessel) - tp - fp - fn
        t = np.array([[tp, fn], [fp, tn]]); share = t / t.sum(1, keepdims=True)
        a.imshow(share, cmap="Blues", vmin=0, vmax=1)
        for (r, c), v in np.ndenumerate(t):
            word = [["Correct vessel", "Missed vessel"], ["False alarm", "Correct background"]][r][c]
            a.text(c, r, f"{word}\n{share[r, c]:.1%}\n{v / 1e6:.1f}M pixels", ha="center", va="center",
                   color="white" if share[r, c] > .5 else "black")
        a.set_xticks([0, 1], ["Vessel", "Background"]); a.set_yticks([0, 1], ["Vessel", "Background"])
        a.set_xlabel("Model says"); a.set_ylabel("Ground truth"); a.set_title(title)
        out.append(dict(model=title, correct_vessel=tp, missed_vessel=fn, false_alarm=fp, correct_background=tn))
    fig.tight_layout()
    fig.savefig(RESULTS / "pixel_classes.png", dpi=160)
    pd.DataFrame(out).round(0).to_csv(RESULTS / "pixel_classes.csv", index=False)
    print(pd.DataFrame(out).round(0).to_string())


def main():
    res = {m: pd.read_csv(RESULTS / f"{m}_test_per_image.csv").set_index("name") for m in MODELS}
    mean = (res["unet"].dice + res["sa_unet"].dice) / 2
    names, single = [], []
    for g in GROUPS:
        s = mean[res["unet"].group == g].sort_values().index
        names += [s[len(s) // 4], s[3 * len(s) // 4]]
        single.append(s[len(s) // 4])
    print("photos:", names)
    photos, preds = predict_all(names, res)
    truth = {n: read_mask("test", n) for n in names}
    for m in MODELS:       # the redrawn maps must reproduce the saved scores
        for n in names:
            p, g = preds[m, n], truth[n]
            assert abs(2 * (p & g).sum() / (p.sum() + g.sum()) - res[m].dice[n]) < 1e-3, (m, n)
    grid(names, res, photos, preds, truth)
    zoom(single, res, photos, preds, truth)
    pixel_classes(res)


if __name__ == "__main__":
    main()
