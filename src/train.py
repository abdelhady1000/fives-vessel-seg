"""Train plain U-Net or SA-UNet on random 512x512 patches. Same data, loss and settings for both."""
import argparse
import math
import time

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

from config import CACHE, PATCH, RESULTS, SEED, SIZE
from models import build

DEV = "cuda"


def load(use, n=None):
    x = torch.from_numpy(np.load(CACHE / f"{use}_x.npy", mmap_mode="r")[:n].copy()).permute(0, 3, 1, 2).contiguous()
    return x, torch.from_numpy(np.load(CACHE / f"{use}_y.npy", mmap_mode="r")[:n].copy())


def augment(x, y):
    """Random patch, flip, rotation, zoom, brightness and contrast. Photo and mask always move together."""
    n = len(x)
    ang = (torch.rand(n, device=DEV) - .5) * math.radians(40)
    zoom = PATCH / SIZE * (0.8 + 0.4 * torch.rand(n, device=DEV))
    flip = torch.where(torch.rand(n, 2, device=DEV) < .5, -1., 1.)
    c, s = torch.cos(ang) * zoom, torch.sin(ang) * zoom
    shift = (torch.rand(n, 2, device=DEV) - .5) * 1.1
    theta = torch.stack([torch.stack([c * flip[:, 0], -s * flip[:, 1], shift[:, 0]], 1),
                         torch.stack([s * flip[:, 0], c * flip[:, 1], shift[:, 1]], 1)], 1)
    grid = F.affine_grid(theta, (n, 3, PATCH, PATCH), align_corners=False)
    x = F.grid_sample(x.float(), grid, align_corners=False)
    y = (F.grid_sample(y[:, None].float(), grid, align_corners=False) > .5).float()
    gain = 0.75 + 0.5 * torch.rand(n, 1, 1, 1, device=DEV)
    bias = 30 * (torch.rand(n, 1, 1, 1, device=DEV) - .5)
    seen = x.amax(1, keepdim=True) > 0                      # keep the outside of the eye black
    return (x * gain + bias).clamp(0, 255) * seen, y


def loss_fn(logit, y):
    """Cross-entropy + Dice. Dice stops the model from ignoring the vessels (about 7.5% of pixels)."""
    p = logit.sigmoid()
    dice = 1 - (2 * (p * y).sum() + 1) / (p.sum() + y.sum() + 1)
    return F.binary_cross_entropy_with_logits(logit, y) + dice


@torch.no_grad()
def validate(net, x, y):
    net.eval()
    out = []
    for i in range(len(x)):
        with torch.autocast(DEV, torch.float16):
            p = net(x[i:i + 1].to(DEV))[0, 0] > 0
        g = y[i].to(DEV) > 0
        out.append((2 * (p & g).sum() / (p.sum() + g.sum()).clamp(min=1)).item())
    return float(np.mean(out))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("model", choices=["unet", "sa_unet"])
    ap.add_argument("--epochs", type=int, default=60)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--patches", type=int, default=4, help="patches per image per epoch")
    ap.add_argument("--patience", type=int, default=12)
    ap.add_argument("--overfit", type=int, default=0, help="quick test: train and validate on this many images")
    a = ap.parse_args()

    torch.manual_seed(SEED)
    torch.backends.cudnn.benchmark = True
    x, y = load("train", a.overfit or None)
    vx, vy = (x, y) if a.overfit else load("val")
    x, y = x.to(DEV), y.to(DEV)                             # uint8 on the GPU, so no data loader is needed
    patches = a.patches * (max(1, 200 // a.overfit) if a.overfit else 1)
    tag = a.model + ("_quicktest" if a.overfit else "")
    net = build(a.model).to(DEV)
    opt = torch.optim.Adam(net.parameters(), a.lr)
    steps = len(x) * patches // a.batch
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, a.lr, total_steps=steps * a.epochs, pct_start=.05)
    scaler = torch.amp.GradScaler()
    best, bad, log = -1., 0, []
    for ep in range(1, a.epochs + 1):
        t, tot = time.time(), 0.
        net.train()
        order = torch.cat([torch.randperm(len(x), device=DEV) for _ in range(patches)])
        for k in range(steps):
            i = order[k * a.batch:(k + 1) * a.batch]
            bx, by = augment(x[i], y[i])
            with torch.autocast(DEV, torch.float16):
                logit = net(bx)
            loss = loss_fn(logit.float(), by)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(net.parameters(), 5.)
            scaler.step(opt); scaler.update(); sched.step()
            tot += loss.detach()
        dice = validate(net, vx, vy)
        log.append(dict(epoch=ep, train_loss=float(tot) / steps, val_dice=dice, seconds=round(time.time() - t, 1)))
        flag = ""
        if dice > best:
            best, bad, flag = dice, 0, "  *saved"
            torch.save(net.state_dict(), CACHE / f"{tag}.pt")
        else:
            bad += 1
        if not a.overfit:
            pd.DataFrame(log).to_csv(RESULTS / f"{tag}_log.csv", index=False)
        print(f"{tag} epoch {ep:2d}/{a.epochs} loss {log[-1]['train_loss']:.4f} val dice {dice:.4f} "
              f"{log[-1]['seconds']:.0f}s {torch.cuda.max_memory_allocated() / 1e9:.1f}GB{flag}", flush=True)
        if bad >= a.patience:
            print("early stop"); break
    print(f"{tag} best val dice {best:.4f}")


if __name__ == "__main__":
    main()
