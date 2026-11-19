"""Class-agnostic center proposals learned exclusively from training RGB images."""

import numpy as np
from PIL import Image
import torch
from torch import nn
from torch.nn import functional as F

from world_regions import center_image, center_targets


def block(cin, cout, stride):
    return nn.Sequential(
        nn.Conv2d(cin, cout, 3, stride, 1),
        nn.GroupNorm(8, cout),
        nn.SiLU(),
        nn.Conv2d(cout, cout, 3, 1, 1),
        nn.GroupNorm(8, cout),
        nn.SiLU(),
    )


class CenterNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.shallow = nn.Sequential(block(3, 32, 2), block(32, 64, 2))
        self.deep = nn.Sequential(block(64, 96, 2), block(96, 128, 2), nn.Conv2d(128, 64, 1))
        self.head = nn.Conv2d(64, 5, 1)
        nn.init.constant_(self.head.bias[0], -3.0)

    def forward(self, images):
        f = self.shallow(images.float() / 255)
        deep = self.deep(f).repeat_interleave(4, dim=2).repeat_interleave(4, dim=3)
        raw = self.head(f + deep)
        return raw[:, 0], raw[:, 1:].sigmoid()


def fit_centers(paths, device, epochs, rng):
    net = CenterNet().to(device)
    examples = [center_targets(path) for path in paths]
    fields = [torch.from_numpy(np.stack(items)) for items in zip(*examples)]
    del examples
    opt = torch.optim.AdamW(net.parameters(), lr=0.001)
    for epoch in range(epochs):
        losses = []
        order = rng.permutation(len(paths))
        for start in range(0, len(order), 32):
            ids = order[start : start + 32]
            images, target, boxes, known = [field[ids].to(device) for field in fields]
            heat, sizes = net(images)
            p = heat.sigmoid()
            positives = target == 1
            positive_loss = -F.logsigmoid(heat) * (1 - p).square() * positives
            negative_loss = -F.logsigmoid(-heat) * p.square() * (1 - target) ** 4 * known
            peak_loss = (positive_loss + negative_loss).sum() / positives.sum().clamp_min(1)
            size_loss = ((sizes - boxes).abs() * positives[:, None]).sum() / positives.sum().clamp_min(1)
            loss = peak_loss + size_loss
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 3.0, error_if_nonfinite=True)
            opt.step()
            losses.append(loss.detach())
        print("center epoch", epoch + 1, "loss", torch.stack(losses).mean().item(), flush=True)
    return net.eval()


@torch.inference_mode()
def propose_centers(net, paths, device):
    for start in range(0, len(paths), 32):
        images, shapes = [], []
        for path in paths[start : start + 32]:
            with Image.open(path) as im:
                rgb = np.asarray(im.convert("RGB"))
            pixels, shape = center_image(rgb)
            images.append(pixels)
            shapes.append((*rgb.shape[:2], *shape))
        heat, sizes = net(torch.from_numpy(np.stack(images)).to(device))
        p = heat.sigmoid()
        local = (p == F.max_pool2d(p[:, None], 5, 1, 2)[:, 0]) & (p >= 0.30)
        peaks = p.masked_fill(~local, -1).flatten(1).topk(32)
        score, index, sizes = peaks.values.cpu().numpy(), peaks.indices.cpu().numpy(), sizes.cpu().numpy()
        for i, (h, w, sh, sw) in enumerate(shapes):
            centers = []
            for value, cell in zip(score[i], index[i]):
                if value < 0:
                    break
                cy, cx = divmod(int(cell), heat.shape[-1])
                bw, bh, dx, dy = sizes[i, :, cy, cx]
                y, x = int(4 * (cy + dy) * h / sh), int(4 * (cx + dx) * w / sw)
                if y < h and x < w:
                    centers.append((y, x, max(4, round(float(bh) * h)), max(4, round(float(bw) * w))))
            yield centers
