"""U-Net for a(x) (Phase 7 Part E): 5 downsamplings, base 32 channels doubling per level, capped at 512, GroupNorm (8
groups), SiLU. Input: log I minus its per-image mean (3 channels; network input only). Output: one channel a through a
zero-initialised 1×1 convolution, so a = 0 and log R = log I at step 0. cout (Phase 8a Part D, default 1): the number of output
coefficients, param.n_out(kind): 1 for a·n, 2 for D1 (a, b), 3 for D2 (a free log L); all zero at step 0. Inputs are reflect-padded to a multiple of 32 and
the output is cropped back; the network never outputs log R (log R = log I − a·n is formed outside it).
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


def block(cin, cout):
    return nn.Sequential(nn.Conv2d(cin, cout, 3, padding=1, bias=False), nn.GroupNorm(8, cout), nn.SiLU(),
                         nn.Conv2d(cout, cout, 3, padding=1, bias=False), nn.GroupNorm(8, cout), nn.SiLU())


class UNet(nn.Module):
    def __init__(self, base: int = 32, depth: int = 5, cap: int = 512, cin: int = 3, cout: int = 1):
        super().__init__()
        ch = [min(base * 2 ** i, cap) for i in range(depth + 1)]
        self.enc = nn.ModuleList([block(cin, ch[0])] + [block(ch[i], ch[i + 1]) for i in range(depth)])
        self.up = nn.ModuleList([nn.ConvTranspose2d(ch[i + 1], ch[i], 2, stride=2) for i in reversed(range(depth))])
        self.dec = nn.ModuleList([block(2 * ch[i], ch[i]) for i in reversed(range(depth))])
        self.out = nn.Conv2d(ch[0], cout, 1)
        nn.init.zeros_(self.out.weight)
        nn.init.zeros_(self.out.bias)
        self.depth = depth

    def forward(self, x):
        H, W = x.shape[-2:]
        m = 2 ** self.depth
        ph, pw = (-H) % m, (-W) % m
        if ph or pw:
            x = F.pad(x, (0, pw, 0, ph), mode="reflect")
        skips = []
        for i, e in enumerate(self.enc):
            x = e(x if i == 0 else F.max_pool2d(x, 2))
            skips.append(x)
        x = skips.pop()
        for up, dec in zip(self.up, self.dec):
            x = dec(torch.cat([up(x), skips.pop()], 1))
        return self.out(x)[..., :H, :W]
