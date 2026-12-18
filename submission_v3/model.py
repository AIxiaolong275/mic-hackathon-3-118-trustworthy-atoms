"""Tiny heatmap models for column detection (CPU-friendly, torch)."""
import torch
import torch.nn as nn
import torch.nn.functional as F

# torch.set_num_threads is set in train/eval entry points


def gn(ch):
    g = 8 if ch % 8 == 0 else (4 if ch % 4 == 0 else 1)
    return nn.GroupNorm(g, ch)


class ConvBlock(nn.Module):
    def __init__(self, cin, cout, norm=True):
        super().__init__()
        layers = [nn.Conv2d(cin, cout, 3, padding=1, bias=not norm)]
        layers.append(gn(cout) if norm else nn.Identity())
        layers.append(nn.SiLU(inplace=True))
        layers.append(nn.Conv2d(cout, cout, 3, padding=1, bias=not norm))
        layers.append(gn(cout) if norm else nn.Identity())
        layers.append(nn.SiLU(inplace=True))
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x)


class TinyFCN(nn.Module):
    """Fully-convolutional 3x3 stack with dilations. RF = 1 + 2*sum(dilations)."""

    def __init__(self, channels=16, dilations=(1, 2, 2, 1, 2, 2), norm=True, residual=False):
        super().__init__()
        self.dilations = tuple(dilations)
        self.residual = residual
        layers = [nn.Conv2d(1, channels, 3, padding=1, bias=not norm)]
        if norm:
            layers.append(gn(channels))
        layers.append(nn.SiLU(inplace=True))
        self.stem = nn.Sequential(*layers)
        self.body = nn.ModuleList()
        for _ in self.dilations:
            self.body.append(nn.Conv2d(channels, channels, 3, padding=1, bias=not norm))
            if norm:
                self.body.append(gn(channels))
            self.body.append(nn.SiLU(inplace=True))
        self.head = nn.Conv2d(channels, 1, 1)

    def forward(self, x):
        h = self.stem(x)
        for i, layer in enumerate(self.body):
            new = layer(h)
            if self.residual and i % 3 == 0:  # first conv of each (conv, norm, act) triple
                h = h + new
            else:
                h = new
        return torch.sigmoid(self.head(h))

    def receptive_field(self):
        return 1 + 2 * sum(self.dilations)


class TinyUNet(nn.Module):
    """Small U-Net: base channels, depth down/up blocks, 2 convs per block."""

    def __init__(self, base=12, depth=2, norm=True):
        super().__init__()
        self.depth = depth
        chs = [base * (2 ** i) for i in range(depth + 1)]
        self.enc = nn.ModuleList()
        cin = 1
        for c in chs:
            self.enc.append(ConvBlock(cin, c, norm=norm))
            cin = c
        self.down = nn.MaxPool2d(2)
        self.up = nn.ModuleList()
        self.dec = nn.ModuleList()
        for i in range(depth - 1, -1, -1):
            self.up.append(nn.ConvTranspose2d(chs[i + 1], chs[i], 2, stride=2))
            self.dec.append(ConvBlock(chs[i] * 2, chs[i], norm=norm))
        self.head = nn.Conv2d(chs[0], 1, 1)

    def forward(self, x):
        orig_h, orig_w = x.shape[-2:]
        pad_h = (-orig_h) % (2 ** self.depth)
        pad_w = (-orig_w) % (2 ** self.depth)
        if pad_h or pad_w:
            x = F.pad(x, (0, pad_w, 0, pad_h), mode="reflect")
        skips = []
        h = x
        for i, blk in enumerate(self.enc):
            h = blk(h)
            if i < self.depth:
                skips.append(h)
                h = self.down(h)
        for j, i in enumerate(range(self.depth - 1, -1, -1)):
            h = self.up[j](h)
            h = torch.cat([h, skips[i]], dim=1)
            h = self.dec[j](h)
        out = torch.sigmoid(self.head(h))
        if pad_h or pad_w:
            out = out[..., :orig_h, :orig_w]
        return out


def build_model(cfg):
    arch = cfg.get("arch", "fcn")
    if arch == "fcn":
        m = TinyFCN(channels=int(cfg.get("channels", 16)),
                    dilations=tuple(cfg.get("dilations", (1, 2, 2, 1, 2, 2))),
                    norm=bool(cfg.get("norm", True)),
                    residual=bool(cfg.get("residual", False)))
    elif arch == "unet":
        m = TinyUNet(base=int(cfg.get("base", 12)), depth=int(cfg.get("depth", 2)),
                     norm=bool(cfg.get("norm", True)))
    else:
        raise ValueError(f"unknown arch {arch}")
    hb = cfg.get("head_bias", -2.0)
    if hb is not None:
        with torch.no_grad():
            if m.head.bias is not None:
                m.head.bias.fill_(float(hb))
    return m


def count_params(model):
    return sum(p.numel() for p in model.parameters())


if __name__ == "__main__":
    import time
    torch.set_num_threads(2)
    cfgs = {
        "fcn12x6": dict(arch="fcn", channels=12, dilations=(1, 2, 2, 1, 2, 2)),
        "fcn16x6": dict(arch="fcn", channels=16, dilations=(1, 2, 2, 1, 2, 2)),
        "fcn16x6res": dict(arch="fcn", channels=16, dilations=(1, 2, 2, 1, 2, 2), residual=True),
        "fcn24x5": dict(arch="fcn", channels=24, dilations=(1, 2, 2, 2, 2)),
        "unet8d2": dict(arch="unet", base=8, depth=2),
        "unet12d2": dict(arch="unet", base=12, depth=2),
        "unet12d3": dict(arch="unet", base=12, depth=3),
    }
    for crop in (96, 128):
        x = torch.randn(16, 1, crop, crop)
        print(f"--- crop {crop}, bs 16, 2 threads ---")
        for name, cfg in cfgs.items():
            m = build_model(cfg)
            opt = torch.optim.AdamW(m.parameters(), lr=1e-3)
            y = torch.zeros(16, 1, crop, crop)
            # warmup
            for _ in range(1):
                opt.zero_grad(); loss = ((m(x) - y) ** 2).mean(); loss.backward(); opt.step()
            t0 = time.perf_counter()
            n = 3
            for _ in range(n):
                opt.zero_grad(); loss = ((m(x) - y) ** 2).mean(); loss.backward(); opt.step()
            dt = (time.perf_counter() - t0) / n
            m.eval()
            with torch.no_grad():
                t0 = time.perf_counter()
                for _ in range(3):
                    m(x)
                inf = (time.perf_counter() - t0) / 3 / 16 * 1000
            print(f"{name:12s} params {count_params(m):7d}  step {dt*1000:7.1f} ms  inf {inf:5.1f} ms/img")
