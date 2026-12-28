"""The paper's 18-layer U-Net, and SA-UNet = the same network + DropBlock + batch norm + spatial attention.

Guo et al., "SA-UNet: Spatial Attention U-Net for Retinal Vessel Segmentation", 2020.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


class DropBlock(nn.Module):
    """Drops whole size x size squares of the feature map during training."""

    def __init__(self, rate, size=7):
        super().__init__()
        self.rate, self.size = rate, size

    def forward(self, x):
        if not self.training or self.rate == 0:
            return x
        h, w = x.shape[-2:]
        s = self.size
        gamma = self.rate / s ** 2 * h * w / ((h - s + 1) * (w - s + 1))
        drop = F.max_pool2d((torch.rand_like(x, dtype=torch.float32) < gamma).float(), s, 1, s // 2)
        keep = 1 - drop
        return x * (keep * keep.numel() / keep.sum().clamp(min=1)).to(x.dtype)


class SpatialAttention(nn.Module):
    """Weights every position by where vessels are likely to be. 98 parameters."""

    def __init__(self):
        super().__init__()
        self.conv = nn.Conv2d(2, 1, 7, padding=3, bias=False)

    def forward(self, x):
        return x * torch.sigmoid(self.conv(torch.cat([x.mean(1, keepdim=True), x.amax(1, keepdim=True)], 1)))


class UNet(nn.Module):
    def __init__(self, base=16, structured=False, attention=False, drop=0.18):
        super().__init__()

        def conv(i, o):
            extra = [DropBlock(drop), nn.BatchNorm2d(o)] if structured else []
            return [nn.Conv2d(i, o, 3, padding=1), *extra, nn.ReLU(inplace=True)]

        c = [base, base * 2, base * 4, base * 8]
        self.enc = nn.ModuleList(nn.Sequential(*conv(i, o), *conv(o, o)) for i, o in zip([3, *c[:2]], c[:3]))
        self.mid1 = nn.Sequential(*conv(c[2], c[3]))
        self.att = SpatialAttention() if attention else nn.Identity()
        self.mid2 = nn.Sequential(*conv(c[3], c[3]))
        self.up = nn.ModuleList(nn.ConvTranspose2d(c[k + 1], c[k], 3, 2, 1, output_padding=1) for k in (2, 1, 0))
        self.dec = nn.ModuleList(nn.Sequential(*conv(2 * c[k], c[k]), *conv(c[k], c[k])) for k in (2, 1, 0))
        self.head = nn.Conv2d(c[0], 1, 1)
        for m in self.modules():
            if isinstance(m, (nn.Conv2d, nn.ConvTranspose2d)):
                nn.init.kaiming_normal_(m.weight, nonlinearity="relu")
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

    def forward(self, x):
        """x: uint8 or float images in 0-255, shape (N, 3, H, W). Returns logits."""
        x = x.float() / 255
        skips = []
        for e in self.enc:
            skips.append(e(x))
            x = F.max_pool2d(skips[-1], 2)
        x = self.mid2(self.att(self.mid1(x)))
        for up, dec, s in zip(self.up, self.dec, reversed(skips)):
            x = dec(torch.cat([up(x), s], 1))
        return self.head(x)


def build(name):
    return {"unet": lambda: UNet(), "sa_unet": lambda: UNet(structured=True, attention=True)}[name]()


if __name__ == "__main__":
    for n, paper in (("unet", 535_793), ("sa_unet", 537_299)):
        print(n, sum(p.numel() for p in build(n).parameters()), "trainable parameters; paper:", paper)
