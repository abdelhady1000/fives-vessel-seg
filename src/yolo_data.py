"""Turn the prepared images into a YOLO segmentation dataset.

YOLO-seg learns separate objects drawn as polygons, not a pixel map. So each image is cut into
four 512x512 tiles and every connected piece of vessel in a tile becomes one "vessel" object.
Vessel loops leave holes, so each hole is joined to its outline by a thin cut (one closed polygon).
"""
import shutil

import cv2
import numpy as np
import pandas as pd

from config import CACHE, PATCH, SIZE, WORK

OUT = WORK / "yolo"
MIN_AREA = 12


def polygons(mask):
    """One closed polygon (pixel coordinates) per connected vessel piece, holes included."""
    cs, tree = cv2.findContours(mask, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_NONE)
    out = []
    for i, c in enumerate(cs):
        if tree[0][i][3] != -1 or cv2.contourArea(c) < MIN_AREA:
            continue
        poly, h = c[:, 0], tree[0][i][2]
        while h != -1:
            hole = cs[h][:, 0]
            if len(hole) > 3:
                d = ((poly[:, None].astype(np.int32) - hole[None]) ** 2).sum(-1)
                a, b = np.unravel_index(d.argmin(), d.shape)
                hole = np.roll(hole, -b, 0)
                poly = np.concatenate([poly[:a + 1], hole, hole[:1], poly[a:]])
            h = tree[0][h][0]
        out.append(poly)
    return out


def redraw(polys, n=1000):
    """What YOLO sees after it resamples each polygon to n points."""
    m = np.zeros((PATCH, PATCH), np.uint8)
    for p in polys:
        t = np.linspace(0, len(p), n)
        q = np.concatenate([p, p[:1]]).astype(np.float32)
        q = np.stack([np.interp(t, np.arange(len(q)), q[:, k]) for k in (0, 1)], 1)
        cv2.fillPoly(m, [np.round(q).astype(np.int32)], 1)
    return m


def main():
    shutil.rmtree(OUT, ignore_errors=True)
    for use in ("train", "val"):
        x, y = np.load(CACHE / f"{use}_x.npy", mmap_mode="r"), np.load(CACHE / f"{use}_y.npy", mmap_mode="r")
        names = pd.read_csv(CACHE / f"{use}.csv").name
        (OUT / "images" / use).mkdir(parents=True); (OUT / "labels" / use).mkdir(parents=True)
        dice, count = [], []
        for i, name in enumerate(names):
            for r in range(0, SIZE, PATCH):
                for c in range(0, SIZE, PATCH):
                    m = np.ascontiguousarray(y[i][r:r + PATCH, c:c + PATCH])
                    ps = polygons(m)
                    stem = f"{name[:-4]}_{r}_{c}"
                    cv2.imwrite(str(OUT / "images" / use / f"{stem}.png"), x[i][r:r + PATCH, c:c + PATCH, ::-1])
                    (OUT / "labels" / use / f"{stem}.txt").write_text(
                        "\n".join("0 " + " ".join(f"{v:.5f}" for v in ((p + .5) / PATCH).ravel()) for p in ps))
                    count.append(len(ps))
                    if m.any() and i % 8 == 0:
                        k = redraw(ps)
                        dice.append(2 * (k & m).sum() / (k.sum() + m.sum()))
        print(f"{use}: {len(count)} tiles, {np.mean(count):.1f} objects per tile; "
              f"masks redrawn from polygons: Dice {np.mean(dice):.4f}, worst {np.min(dice):.4f}")
    (OUT / "data.yaml").write_text(f"path: {OUT.as_posix()}\ntrain: images/train\nval: images/val\nnames:\n  0: vessel\n")


if __name__ == "__main__":
    main()
