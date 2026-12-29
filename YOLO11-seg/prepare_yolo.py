"""FIVES YOLO11-seg preparation. Place in Mark/ beside the team's src/ and results/.
Run python Mark/prepare_yolo.py to prepare train, val, test and data.yaml.
Optional --sample checks train/1_A.png separately.
No imports from prepare.py. Original files and team outputs are read-only.
"""
import argparse
import csv
import json
import math
from collections import Counter
from pathlib import Path

import cv2
import numpy as np
from scipy.spatial import cKDTree
from skimage.morphology import skeletonize

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
SIZE, TILE = 2048, 512
EXPECTED = Counter(train=499, val=96, test=200)


def table(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def save_table(path, rows):
    if rows:
        with path.open("w", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=rows[0].keys())
            writer.writeheader()
            writer.writerows(rows)


def dataset(folder):
    roots = [folder] + [p for p in folder.iterdir() if p.is_dir()]
    matches = [p for p in roots if (p / "train/Original").is_dir()]
    if len(matches) != 1:
        raise ValueError(f"Specify --data pointing at the folder containing train and test: {folder}")
    return matches[0]


def manifest():
    # Team records, including decisions for 14 shifted and four unshifted masks.
    rows = table(ROOT / "results/split.csv")
    fixes = table(ROOT / "results/mask_fixes.csv")
    keys = {(r['split'], r['name']) for r in rows}
    if len(keys) != 795 or Counter(r['use'] for r in rows) != EXPECTED:
        raise ValueError("Unexpected team split. Check results/split.csv.")
    for r in rows:
        if r['split'] != ('test' if r['use'] == 'test' else 'train'):
            raise ValueError(f"Invalid assignment: {r}")
    shifts = {}
    for r in fixes:
        if r['used'].lower() != 'true':
            raise ValueError(f"Unconfirmed correction: {r}")
        shifts[r['split'], r['name']] = ((0, 0) if r['moved'] == 'no'
                                         else tuple(map(int, r['moved'].split(','))))
    if len(shifts) != 18 or not shifts.keys() <= keys:
        raise ValueError("Check results/mask_fixes.csv")
    return rows, shifts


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


def circle(image):
    visible = (image.max(axis=2) > 12).astype('uint8')
    visible = cv2.morphologyEx(visible, cv2.MORPH_OPEN, np.ones((41, 41), 'uint8'))
    n, _, stats, centers = cv2.connectedComponentsWithStats(visible)
    if n > 1:
        idx = 1 + stats[1:, cv2.CC_STAT_AREA].argmax()
        radius = math.sqrt(stats[idx, cv2.CC_STAT_AREA] / math.pi)
        if .46 < radius / SIZE < .53:
            return (*centers[idx], radius)
    return None


def repair(mask, shift):
    # Replay the team's accepted shifts instead of re-estimating them.
    border = np.r_[0:12, SIZE-12:SIZE]
    rows = border[mask[border].sum(1) > 300]
    cols = border[mask[:, border].sum(0) > 300]
    mask[rows, :] = 0
    mask[:, cols] = 0
    dy, dx = shift
    return cv2.warpAffine(mask, np.float32([[1, 0, dx], [0, 1, dy]]),
                          (SIZE, SIZE), flags=cv2.INTER_NEAREST)


def polygons(mask, dense):
    contours, tree = cv2.findContours(mask, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_NONE)
    for i, contour in enumerate(contours):
        if tree[0, i, 3] != -1:
            continue
        p = contour[:, 0]
        child = tree[0, i, 2]
        # Walk each internal boundary and return on the same bridge.
        while child != -1:
            q = contours[child][:, 0]
            dist, nearest = cKDTree(p).query(q)
            b = dist.argmin()
            a = nearest[b]
            q = np.roll(q, -b, axis=0)
            p = np.concatenate([p[:a+1], q, q[:1], p[a:]])
            child = tree[0, child, 0]
        corners = cv2.approxPolyDP(p, 0, True)[:, 0]
        p = (p if dense and len(corners) >= 3 else corners).astype('float64') + .5
        # Preserve isolated pixels and straight one-pixel fragments:
        # give them a subpixel width, within the same integer pixels.
        if len(p) == 1:
            p = p + np.array([[-.4,-.4],[.4,-.4],[.4,.4],[-.4,.4]])
        elif len(p) == 2:
            dx, dy = p[1] - p[0]
            d = .3 * np.array([-dy, dx]) / math.hypot(dx, dy)
            p = np.vstack([p+d, p[::-1]-d])
        yield p / TILE


def encode_check(mask, path, dense):
    lines = ['0 ' + ' '.join(f'{v:.9f}' for v in poly.ravel()) for poly in polygons(mask, dense)]
    path.write_text(''.join(line + '\n' for line in lines), encoding='ascii')
    parsed = []
    boxes = set()
    for line in path.read_text(encoding='ascii').splitlines():
        label, *coords = line.split()
        points = np.asarray(coords, np.float32).reshape(-1, 2)
        if label != '0' or len(points) < 3 or not np.all((0 <= points) & (points <= 1)):
            raise ValueError(f"Invalid YOLO label: {path}")
        boxes.add(tuple(np.r_[points.min(0), points.max(0)]))
        parsed.append(points)
    rebuilt = np.zeros_like(mask)
    # Native raster, ratio=1. Match Ultralytics 8.4.265 resampling, including
    # the per-image long-contour exception. No geometric augmentation here.
    target = max(1000, max((len(p) for p in parsed), default=0) + 1)
    for p in parsed:
        if len(p) != target:
            p = np.vstack([p, p[:1]])
            xp = np.arange(len(p))
            n = target - len(p) if len(p) < target else target
            x = np.linspace(0, len(p)-1, n)
            if len(p) < target:
                x = np.insert(x, np.searchsorted(x, xp), xp)
            p = np.column_stack([np.interp(x, xp, v) for v in p.T]).astype('float32')
        cv2.fillPoly(rebuilt, [(p*TILE).astype('int32')], 1)
    return rebuilt, len(parsed), len(parsed) - len(boxes)


def txt_roundtrip(mask, path):
    # Retry with every boundary pixel only when it improves the decoded mask.
    first = encode_check(mask, path, False)
    error = np.count_nonzero(first[0] != mask)
    if not error:
        return first
    original = path.read_bytes()
    second = encode_check(mask, path, True)
    if np.count_nonzero(second[0] != mask) < error:
        return second
    path.write_bytes(original)
    return first


def metrics(m, pred):
    tp = int((m & pred).sum())
    fn, fp = int(m.sum())-tp, int(pred.sum())-tp
    skeleton = skeletonize(m.astype(bool))
    thin = skeleton & (cv2.distanceTransform(m, cv2.DIST_L2, cv2.DIST_MASK_PRECISE) <= 2)
    n = int(thin.sum())
    lost = int((thin & (pred == 0)).sum())
    other = skeleton if fn+fp == 0 else skeletonize(pred.astype(bool))
    a = (skeleton & (pred > 0)).sum()/max(1, skeleton.sum())
    b = (other & (m > 0)).sum()/max(1, other.sum())
    return dict(vessel_pixels=tp+fn, missing=fn, extra=fp,
                dice=2*tp/(2*tp+fn+fp) if tp+fn+fp else 1.,
                iou=tp/(tp+fn+fp) if tp+fn+fp else 1.,
                thin_points=n, thin_missing=lost, thin_recall=1-lost/n if n else None,
                clDice=float(2*a*b/(a+b)) if a+b else float(tp+fn+fp == 0))


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--data', type=Path, default=ROOT/'Original-Dataset')
    ap.add_argument('--sample', action='store_true', help='Check train/1_A.png only')
    args = ap.parse_args()
    cv2.setNumThreads(1)
    data = dataset(args.data)
    rows, shifts = manifest()
    if args.sample:
        rows = [r for r in rows if (r['split'], r['name']) == ('train','1_A.png')]
        if len(rows) != 1:
            raise ValueError('Missing sample')
    jobs = []
    for r in rows:
        base = data/r['split']
        gt = base/'Ground truth'
        if not gt.exists():
            gt = base/'Ground Truth'
        x, y = base/'Original'/r['name'], gt/r['name']
        if not x.is_file() or not y.is_file():
            raise FileNotFoundError(f'Check the pair: {x} and {y}')
        jobs.append((r,x,y))
    out = HERE / ('yolo_sample' if args.sample else 'yolo_2048')
    if out.exists():
        raise FileExistsError(f'Keep existing files safe. Rename {out} before rerunning.')
    # Fit the fallback on training images alone. Each image keeps its own circle when detected.
    circles = []
    for j, (_,x,_) in enumerate(jobs,1):
        circles.append(circle(read(x)))
        if j % 50 == 0:
            print('FOV',j,'/',len(jobs),flush=True)
    good = [c for (row, _, _), c in zip(jobs, circles) if row['use'] == 'train' and c is not None]
    if not good:
        raise ValueError('No retinal circle found')
    default = np.median(good, axis=0)
    out.mkdir()
    audit = out/'verification'
    for folder in (audit, out/'fixed_masks'):
        folder.mkdir()
    for use in (('train',) if args.sample else EXPECTED):
        for kind in ('images','labels'):
            (out/kind/use).mkdir(parents=True)
    save_table(audit/'split.csv',rows)
    yy,xx = np.ogrid[:SIZE,:SIZE]
    reports, tiles, corrections = [], [], []
    shown = Counter()
    for j, ((r,x,y),circ) in enumerate(zip(jobs,circles),1):
        split, name, use = r['split'],r['name'],r['use']
        key = split,name
        m = (read(y).max(2)>127).astype('uint8')
        if key in shifts:
            m = repair(m, shifts[key])
            png(out/'fixed_masks'/f'{split}_{name}',m*255)
            corrections.append(dict(split=split,name=name,shift=str(shifts[key])))
        # Independently cross-check every original/corrected GT against team metadata.
        if abs(int(m.sum())-round(float(r['vessel_frac'])*SIZE**2)) > 0:
            raise ValueError(f'Mask pixel count differs from team record for {key}. Check dataset version.')
        img = read(x)
        cx,cy,rad = circ if circ is not None else default
        # Scale their 2-pixel safety margin at 1024 to 4 pixels at native resolution.
        outside = (xx-cx)**2+(yy-cy)**2 > (rad+4)**2
        fov_loss = int(m[outside].sum())
        img[outside],m[outside] = 0,0
        pred = np.zeros_like(m)
        for top in range(0,SIZE,TILE):
            for left in range(0,SIZE,TILE):
                sl = np.s_[top:top+TILE,left:left+TILE]
                tag = f'{x.stem}_{top}_{left}'
                png(out/'images'/use/(tag+'.png'),img[sl])
                patch = np.ascontiguousarray(m[sl])
                decoded, count, dup = txt_roundtrip(patch,out/'labels'/use/(tag+'.txt'))
                pred[sl] = decoded
                tiles.append(dict(use=use,name=name,tile=tag,top=top,left=left,
                                  objects=count,duplicate_boxes=dup,
                                  missing=int((patch>decoded).sum()),extra=int((decoded>patch).sum())))
        score = metrics(m,pred)
        reports.append(dict(use=use,name=name,fov_removed=fov_loss,fallback=circ is None,**score))
        if args.sample or (shown[use]<5 and score['missing']+score['extra']):
            shown[use] += 1
            png(audit/(use+'_'+x.stem+'_target.png'),m*255)
            png(audit/(use+'_'+x.stem+'_reconstructed.png'),pred*255)
            diff = cv2.cvtColor(m*210,cv2.COLOR_GRAY2BGR)
            diff[m>pred],diff[m<pred] = (0,0,255),(255,180,0)
            png(audit/(use+'_'+x.stem+'_diff.png'),diff)
        if j%25==0 or args.sample:
            print(j,use,name,score,flush=True)
    save_table(audit/'tiles.csv',tiles)
    save_table(audit/'conversion_metrics.csv',reports)
    save_table(audit/'corrections.csv',corrections)
    summary = {}
    for use in (('train',) if args.sample else EXPECTED):
        items = [r for r in reports if r['use']==use]
        parts = [t for t in tiles if t['use']==use]
        stats = {k:sum(r[k] for r in items) for k in
                 ('vessel_pixels','missing','extra','thin_points','thin_missing','fov_removed')}
        n = stats['thin_points']
        stats.update(images=len(items),tiles=len(parts),empty_tiles=sum(t['objects']==0 for t in parts),
                     duplicate_boxes=sum(t['duplicate_boxes'] for t in parts),
                     exact_images=sum(r['dice']==1 for r in items),
                     mean_dice=float(np.mean([r['dice'] for r in items])),
                     worst_dice=min(r['dice'] for r in items),
                     thin_recall=1-stats['thin_missing']/n if n else None)
        summary[use] = stats
    report = json.dumps(summary,indent=2)
    (audit/'summary.json').write_text(report,encoding='utf8')
    print(report)
    if not args.sample:
        if len(corrections) != len(shifts):
            raise RuntimeError('Missing mask corrections.')
        for use, count in EXPECTED.items():
            expected = count * (SIZE // TILE)**2
            images = {p.stem for p in (out/'images'/use).glob('*.png')}
            labels = {p.stem for p in (out/'labels'/use).glob('*.txt')}
            if (summary[use]['images'] != count or summary[use]['tiles'] != expected
                    or images != labels or len(images) != expected):
                raise RuntimeError(f'{use}: expected {expected} matched image/label pairs.')
            print(f'{use}: {count} images, {expected} matched PNG/TXT pairs')
        yaml = 'path: '+json.dumps(out.as_posix())+'\ntrain: images/train\nval: images/val\ntest: images/test\nnames:\n  0: vessel\n'
        (out/'data.yaml').write_text(yaml,encoding='utf8')
    if any(s['missing']+s['extra']+s['duplicate_boxes'] for s in summary.values()):
        print('REVIEW: check verification/tiles.csv before training. Red = missing, blue = extra.')
    print('Saved',out)


if __name__ == '__main__':
    main()
