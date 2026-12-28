"""Fix the 18 edge-line masks, split train/val, and cache 1024x1024 arrays.

Original dataset files are never modified: corrected masks are written to the cache.
"""
from concurrent.futures import ThreadPoolExecutor

import cv2
import numpy as np
import pandas as pd

from config import CACHE, DATA, RESULTS, SEED, SIZE

VAL_BLOCKS, BLOCK = 4, 6                      # per disease: 4 blocks of 6 neighbouring numbers
KEEP_IN_TRAIN = {"447_G.png", "448_G.png"}    # empty masks: Dice is undefined, so never validate on them
# (dy, dx) that undoes each shift. (0, 0) = erase the line only.
SHIFT = {("train", f"{n}_A.png"): (-2, 0) for n in (38, 40, 41)}
SHIFT |= {("train", f"{n}_A.png"): (-1, 0) for n in (42, 48)}
SHIFT |= {("train", f"{n}_G.png"): (0, -1) for n in (*range(414, 422), 424)}
SHIFT |= {("train", "212_D.png"): (0, 0)}
SHIFT |= {("test", n): (0, 0) for n in ("68_D.png", "143_G.png", "146_G.png")}


def imread(path, flag):
    img = cv2.imdecode(np.fromfile(path, np.uint8), flag)
    if img is None:
        raise IOError(f"cannot read {path}")
    return img


def read_mask(split, name):
    """Full-resolution boolean mask, using the corrected version when there is one."""
    fixed = CACHE / "fixed_masks" / f"{split}_{name}"
    path = fixed if fixed.exists() else DATA / split / "Ground truth" / name
    return imread(path, cv2.IMREAD_COLOR).max(2) > 127


def edge_lines(m):
    """Row and column indices, within 12 px of the border, that hold a stray line."""
    e = np.r_[0:12, m.shape[0] - 12:m.shape[0]]
    return e[m[e].sum(1) > 300], e[m[:, e].sum(0) > 300]


def fix_mask(split, name, m, green):
    """Erase the line and undo the shift; keep each part only if it demonstrably helps."""
    rows, cols = edge_lines(m)
    out = m.copy()
    out[rows] = False
    out[:, cols] = False
    contrast = green.astype(np.float32) - cv2.blur(green, (51, 51)).astype(np.float32)
    score = lambda k: float(contrast[k].mean())      # vessels are dark: lower = better aligned
    before = score(out)
    dy, dx = SHIFT[split, name]
    moved = cv2.warpAffine(out.astype(np.uint8), np.float32([[1, 0, dx], [0, 1, dy]]), m.shape[::-1]) > 0
    use_shift = (dy, dx) != (0, 0) and score(moved) < before
    out = moved if use_shift else out
    left = sum(map(len, edge_lines(out)))
    row = dict(split=split, name=name, line_px=len(rows) + len(cols), line_left=left, contrast_before=before,
               contrast_after=score(out), moved=f"{dy},{dx}" if use_shift else "no", used=left == 0)
    return (out if left == 0 else m), row


def eye_circle(rgb):
    """Centre and radius of the round field of view; None if it cannot be found."""
    m = (rgb.max(2) > 12).astype(np.uint8)
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((41, 41), np.uint8))
    n, _, stats, cent = cv2.connectedComponentsWithStats(m)
    if n < 2:
        return None
    k = 1 + stats[1:, cv2.CC_STAT_AREA].argmax()
    r = np.sqrt(stats[k, cv2.CC_STAT_AREA] / np.pi)
    return (*cent[k], r) if 0.46 < r / rgb.shape[0] < 0.53 else None   # rejects dark photos


def load(job):
    split, name = job
    img = cv2.cvtColor(imread(DATA / split / "Original" / name, cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)
    gt = imread(DATA / split / "Ground truth" / name, cv2.IMREAD_COLOR).max(2) > 127   # drops alpha
    fix = None
    if (split, name) in SHIFT:
        gt, fix = fix_mask(split, name, gt, img[..., 1])
        cv2.imencode(".png", gt.astype(np.uint8) * 255)[1].tofile(CACHE / "fixed_masks" / f"{split}_{name}")
    frac = cv2.resize(gt.astype(np.float32), (SIZE, SIZE), interpolation=cv2.INTER_AREA)
    return dict(split=split, name=name, num=int(name.split("_")[0]), group=name[-5], vessel_frac=gt.mean(),
                circle=eye_circle(img), fix=fix, lines=sum(map(len, edge_lines(gt))),
                img=cv2.resize(img, (SIZE, SIZE), interpolation=cv2.INTER_AREA), mask=(frac >= .5).astype(np.uint8))


def main():
    (CACHE / "fixed_masks").mkdir(parents=True, exist_ok=True)
    RESULTS.mkdir(exist_ok=True)
    cv2.setNumThreads(1)
    jobs = [(s, p.name) for s in ("train", "test") for p in sorted((DATA / s / "Original").glob("*.png"))]
    with ThreadPoolExecutor(6) as ex:
        rows = list(ex.map(load, jobs))

    fixes = pd.DataFrame([r["fix"] for r in rows if r["fix"]])
    fixes.round(3).to_csv(RESULTS / "mask_fixes.csv", index=False)
    print(fixes.round(3).to_string(index=False))
    print("masks that still have an edge line:", sum(r["lines"] > 0 for r in rows))

    found = np.array([r["circle"] for r in rows if r["circle"]])
    default = np.median(found, axis=0)
    print(f"eye circle found in {len(found)}/{len(rows)}; median for the rest: {default.round(1)}")
    yy, xx = np.mgrid[:SIZE, :SIZE]
    lost, total = 0, 0
    for r in rows:
        cx, cy, rad = np.array(r["circle"] or default) * SIZE / 2048
        out = (xx - cx) ** 2 + (yy - cy) ** 2 > (rad + 2) ** 2
        r["img"][out] = 0                        # blacks out the corner text
        lost += int(r["mask"][out].sum()); total += int(r["mask"].sum())
        r["mask"][out] = 0
    print(f"mask pixels outside the eye: {100 * lost / total:.4f}%")

    df = pd.DataFrame([{k: r[k] for k in ("split", "name", "num", "group", "vessel_frac")} for r in rows])
    df["use"] = df.split
    # Neighbouring numbers often look like the same patient, so whole blocks go to validation.
    rng = np.random.default_rng(SEED)
    for g in "ADGN":
        s = df[(df.split == "train") & (df.group == g)].sort_values("num")
        block = np.arange(len(s)) // BLOCK
        ok = [b for b in range(len(s) // BLOCK) if not KEEP_IN_TRAIN & set(s.name[block == b])]
        df.loc[s.index[np.isin(block, rng.choice(ok, VAL_BLOCKS, replace=False))], "use"] = "val"
    for use in ("train", "val", "test"):
        i = df.index[df.use == use]
        np.save(CACHE / f"{use}_x.npy", np.stack([rows[k]["img"] for k in i]))
        np.save(CACHE / f"{use}_y.npy", np.stack([rows[k]["mask"] for k in i]))
        df.loc[i].to_csv(CACHE / f"{use}.csv", index=False)
    df.to_csv(RESULTS / "split.csv", index=False)
    print(pd.crosstab(df.use, df.group, margins=True))
    print("vessel %:", (100 * df.groupby("use").vessel_frac.mean()).round(2).to_dict())


if __name__ == "__main__":
    main()
