"""Compare all four models: scores at both sizes and one picture with the same photos for every model.

U-Net and SA-UNet are scored on the full 2048 x 2048 masks by evaluate.py. FR-UNet was scored by its notebook on
512 x 512 masks, so the two U-Nets are scored here in that same way as well. The FR-UNet predictions in the picture are
cut out of FR-Unit/outputs/test/examples.png, because its weights are not in the repository. For YOLO11s-seg only the
average scores reported by its author exist (no weights, masks or per-photo scores), so it is not in the picture.
"""
import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

from config import CACHE, DATA, GROUPS, RESULTS, ROOT
from evaluate import counts, unet_predictor
from figures import KEY, differences
from prepare import imread

FR = ROOT / "FR-Unit" / "outputs" / "test"
NAMES = {"unet": "U-Net", "sa_unet": "SA-UNet", "yolo11s-seg": "YOLO11s-seg", "fr_unet": "FR-UNet"}
COLORS = dict(zip(NAMES, ("#257de0", "#f47230", "#1a9e77", "#8a5cc2")))
SHOWN = ["unet", "sa_unet", "fr_unet"]
PHOTOS = ["10_A.png", "100_D.png", "101_G.png", "151_N.png"]     # the photos in the saved FR-UNet figure
ROWS = ["100_D.png", "101_G.png", "10_A.png", "151_N.png"]       # their order in that figure
COLS = ["dice", "iou", "sensitivity", "specificity"]
YOLO = pd.DataFrame([*([v, np.nan, np.nan, np.nan] for v in (.896, .863, .825, .876)), [.865, .771, .857, .992]], columns=COLS,      # reported, full-size masks
                    index=pd.MultiIndex.from_product([["yolo11s-seg"], [*GROUPS.values(), "All"]]))


def small_truth(name):
    """The FR-UNet notebook's test mask: original file, nearest-neighbour resize to 512."""
    m = imread(DATA / "test" / "Ground truth" / name, cv2.IMREAD_GRAYSCALE)
    return cv2.resize(m, (512, 512), interpolation=cv2.INTER_NEAREST) >= 128


@torch.no_grad()
def score_512(cuts):
    x, df = np.load(CACHE / "test_x.npy", mmap_mode="r"), pd.read_csv(CACHE / "test.csv")
    nets = {m: unet_predictor(m) for m in cuts}
    rows, keep = [], {}
    for i, r in df.iterrows():
        n = r["name"]
        g = small_truth(n)
        p = {m: (F.avg_pool2d(net(x[i])[None, None], 2)[0, 0] > cuts[m]).cpu().numpy() for m, net in nets.items()}
        for m, k in p.items():
            tp, fp, fn, tn = counts(torch.from_numpy(k), torch.from_numpy(g))
            rows.append(dict(model=m, name=n, group=r.group, dice=2 * tp / max(2 * tp + fp + fn, 1),
                             iou=tp / max(tp + fp + fn, 1), sensitivity=tp / max(tp + fn, 1), specificity=tn / (tn + fp)))
        if n in PHOTOS:
            keep[n] = (cv2.resize(np.array(x[i]), (512, 512), interpolation=cv2.INTER_AREA), g, p)
    fr = pd.read_csv(FR / "images.csv").rename(columns={"Disease": "group"}).assign(model="fr_unet")
    return pd.concat([pd.DataFrame(rows), fr[["model", "name", "group", *COLS]]], ignore_index=True), keep


def table(d):
    t = d.groupby(["model", "group"])[COLS].mean().rename(index=GROUPS)
    a = d.groupby("model")[COLS].mean()
    a.index = pd.MultiIndex.from_product([a.index, ["All"]])
    return pd.concat([t, a]).sort_index(key=lambda k: k.map({**{m: i for i, m in enumerate(NAMES)}, **{g: i for i, g in enumerate([*GROUPS.values(), "All"])}}))


def panels():
    """The four "Prediction" tiles of the saved FR-UNet figure (third column, 398 x 398 pixels each)."""
    im = imread(FR / "examples.png", cv2.IMREAD_GRAYSCALE)
    assert im.shape == (1890, 2295), "the saved FR-UNet figure has changed"
    return {n: cv2.resize(im[y:y + 398, 949:949 + 398], (512, 512), interpolation=cv2.INTER_LINEAR) > 127
            for n, y in zip(ROWS, (73, 539, 1006, 1472))}


def picture(keep, d):
    fr = panels()
    d = d.set_index(["model", "name"]).dice
    fig, ax = plt.subplots(5, 4, figsize=(9.2, 12.4))
    for c, n in enumerate(PHOTOS):
        photo, g, p = keep[n]
        k = fr[n]
        near = 2 * (k & g).sum() / (k.sum() + g.sum())
        print(f"{n}: FR-UNet Dice {d['fr_unet', n]:.3f} saved, {near:.3f} from the cut-out picture")
        assert abs(near - d["fr_unet", n]) < .03, "the FR-UNet panel is not aligned"
        ax[0, c].imshow(photo); ax[1, c].imshow(g, cmap="gray")
        ax[0, c].set_title(f"{GROUPS[n[-5]]}\n{n[:-4]}", fontsize=11)
        for r, m in enumerate(SHOWN):
            ax[2 + r, c].imshow(differences(k if m == "fr_unet" else p[m], g))
            ax[2 + r, c].set_xlabel(f"Dice {d[m, n]:.3f}", fontsize=10.5)
    for a, t in zip(ax[:, 0], ["Photo", "Ground truth", *(NAMES[m] for m in SHOWN)]):
        a.set_ylabel(t, fontsize=12)
    for a in ax.flat:
        a.set_xticks([]); a.set_yticks([])
    fig.legend(handles=KEY, loc="lower center", ncol=3, fontsize=11, frameon=False)
    fig.tight_layout(rect=(0, .025, 1, 1), pad=.4, h_pad=1.2)
    fig.savefig(RESULTS / "comparison_three_models.png", dpi=150)


def bars(full, low):
    fig, ax = plt.subplots(2, 1, figsize=(9.2, 6.6))
    for a, t, title in ((ax[0], full, "Scored on the full 2048 x 2048 masks"), (ax[1], low, "Scored on 512 x 512 masks")):
        models = [m for m in NAMES if m in t.index.get_level_values(0)]
        w = .8 / len(models)
        for i, m in enumerate(models):
            v = t.loc[m].dice.reindex([*GROUPS.values(), "All"])
            x = np.arange(5) + (i - (len(models) - 1) / 2) * w
            a.bar(x, v, w * .92, color=COLORS[m], label=NAMES[m] + (" (reported)" if m.startswith("yolo") else ""), hatch="//" if m.startswith("yolo") else None,
                  edgecolor="white", linewidth=0)
            for p, q in zip(x, v):
                a.text(p, q + .012, f"{q:.3f}", ha="center", fontsize=8)
        a.set_xticks(range(5), [*GROUPS.values(), "All 200 photos"]); a.set_ylim(0, 1.05); a.set_ylabel("Mean Dice")
        a.set_title(title, loc="left", fontsize=11); a.grid(axis="y", color="#e6e6e6"); a.set_axisbelow(True)
        a.spines[["top", "right"]].set_visible(False)
        a.legend(frameon=False, ncol=4, loc="lower right", bbox_to_anchor=(1, 1), fontsize=9)
    fig.tight_layout()
    fig.savefig(RESULTS / "comparison_scores.png", dpi=150)


def main():
    res = {m: pd.read_csv(RESULTS / f"{m}_test_per_image.csv").assign(model=m) for m in ("unet", "sa_unet")}
    full = pd.concat([table(pd.concat(res.values())), YOLO])
    low, keep = score_512({m: res[m].cut.iloc[0] for m in ("unet", "sa_unet")})
    assert (low.groupby("model").size() == 200).all()
    low.round(5).to_csv(RESULTS / "scores_512_per_image.csv", index=False)
    small = table(low)
    pd.concat({2048: full, 512: small}, names=["scored_at", "model", "group"]).round(4).to_csv(RESULTS / "comparison_all_models.csv")
    print(full.round(3).to_string()); print(small.round(3).to_string())
    picture(keep, low)
    bars(full, small)


if __name__ == "__main__":
    main()
