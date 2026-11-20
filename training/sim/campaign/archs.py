"""Extra network designs for the map model, selectable with --arch.

    import archs; archs.install()      # before parsing --arch or loading a checkpoint

Every design maps the same input ([B, C, H, W] map channels, any H and W) to
one rock logit per cell, so training, grading and the live replay treat them
alike. Names:

  unet16 / unet32 / unet48 / unet64   the September U-Net at four widths
  unet32d5      one more downsampling: sees about 4 m around a cell, not 2 m
  unet32x       same shape, ConvNeXt-style blocks (7x7 depthwise + expansion)
  unet32g       unet32 with self-attention at the bottleneck (whole-crop context)
  unet32xg      both of the above
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

EXTRA = ("unet32d5", "unet32x", "unet32g", "unet32xg")


class _XBlock(nn.Module):
    """ConvNeXt-style residual block; a 1x1 conv first when the width changes."""

    def __init__(self, cin: int, cout: int, drop: float = 0.0):
        super().__init__()
        self.proj = nn.Identity() if cin == cout else nn.Conv2d(cin, cout, 1, bias=False)
        self.dw = nn.Conv2d(cout, cout, 7, padding=3, groups=cout, bias=False)
        self.norm = nn.GroupNorm(8, cout)
        self.pw1 = nn.Conv2d(cout, cout * 3, 1)
        self.pw2 = nn.Conv2d(cout * 3, cout, 1)
        self.drop = nn.Dropout2d(drop) if drop else nn.Identity()

    def forward(self, x):
        x = self.proj(x)
        y = self.pw2(F.silu(self.pw1(self.norm(self.dw(x)))))
        return x + self.drop(y)


def _xblock(cin, cout, drop=0.0):
    return nn.Sequential(_XBlock(cin, cout, drop), _XBlock(cout, cout))


class _Attention(nn.Module):
    """Self-attention over the bottleneck cells with a learned 2-D position
    signal (sin/cos of cell position), so it knows near from far."""

    def __init__(self, ch: int, heads: int = 8):
        super().__init__()
        self.norm = nn.GroupNorm(8, ch)
        self.attn = nn.MultiheadAttention(ch, heads, batch_first=True)
        self.pos = nn.Conv2d(8, ch, 1)
        self.mlp = nn.Sequential(nn.Conv2d(ch, ch * 2, 1), nn.SiLU(), nn.Conv2d(ch * 2, ch, 1))
        self.norm2 = nn.GroupNorm(8, ch)

    def forward(self, x):
        b, c, h, w = x.shape
        ys = torch.arange(h, device=x.device, dtype=x.dtype)
        xs = torch.arange(w, device=x.device, dtype=x.dtype)
        gy, gx = torch.meshgrid(ys, xs, indexing="ij")
        # One bottleneck cell is 40 cm (depth 4); wavelengths of ~2.5 m and ~10 m.
        feats = []
        for wl in (6.0, 25.0):
            for g in (gx, gy):
                feats += [torch.sin(g * 6.2832 / wl), torch.cos(g * 6.2832 / wl)]
        pos = self.pos(torch.stack(feats)[None].expand(b, -1, -1, -1))
        t = (self.norm(x) + pos).flatten(2).transpose(1, 2).float()
        y = self.attn(t, t, t, need_weights=False)[0].transpose(1, 2).reshape(b, c, h, w).to(x.dtype)
        x = x + y
        return x + self.mlp(self.norm2(x))


def install() -> None:
    """Teach the map model's ``build`` (and its --arch option) the extra names."""
    from rocklabel.train.mapnet import model as M
    from rocklabel.train.mapnet import train as T
    if getattr(M, "_archs_installed", False):
        return
    base_build, block = M.build, M._block

    class XUNet(M.MapUNet):
        def __init__(self, in_ch, base=32, depth=4, drop=0.1, xblocks=False, attention=False):
            if xblocks:
                M._block = _xblock
            try:
                super().__init__(in_ch, base=base, depth=depth, drop=drop)
            finally:
                M._block = block
            self.mid = _Attention(base * 2 ** depth) if attention else None

        def forward(self, x):
            h, w = x.shape[-2:]
            m = 2 ** self.depth
            ph, pw = (-h) % m, (-w) % m
            if ph or pw:
                x = F.pad(x, (0, pw, 0, ph))
            skips = [self.stem(x)]
            for d in self.down:
                skips.append(d(F.max_pool2d(skips[-1], 2)))
            y = skips.pop()
            if self.mid is not None:
                y = self.mid(y)
            for up, dec in zip(self.up, self.dec):
                y = up(y)
                y = dec(torch.cat([y, skips.pop()], 1))
            return self.head(y)[..., :h, :w]

    def build(in_ch: int, arch: str = "unet32", **kw):
        if arch == "unet32d5":
            return M.MapUNet(in_ch, base=32, depth=5, **kw)
        if arch == "unet32x":
            return XUNet(in_ch, xblocks=True, **kw)
        if arch == "unet32g":
            return XUNet(in_ch, attention=True, **kw)
        if arch == "unet32xg":
            return XUNet(in_ch, xblocks=True, attention=True, **kw)
        return base_build(in_ch, arch, **kw)

    M.build = build
    T.build = build
    add = T.add_arguments

    def add_arguments(ap):
        add(ap)
        for a in ap._actions:
            if "--arch" in a.option_strings:
                a.choices = list(a.choices) + list(EXTRA)

    T.add_arguments = add_arguments
    try:                                   # the ensemble loader keeps its own reference
        from rocklabel.train.mapnet import evaluate as E
        if hasattr(E, "build"):
            E.build = build
    except Exception:
        pass
    M._archs_installed = True
