"""Paired visual discrimination with one native-aspect-ratio ConvNeXt pyramid."""

import hashlib
import math
import os
from pathlib import Path

import numpy as np
from PIL import Image
import torch
from torch import nn
from torch.nn import functional as F
from torch.nn.utils.rnn import pack_padded_sequence
from torchvision.ops import roi_align

from semantics import CONCEPTS, OPS
from slots import convnext_features


def backbone(device):
    path = os.getenv("SCENE_CONVNEXT_WEIGHTS")
    if not path and os.getenv("SCENE_OFFLINE") == "1":
        path = Path(torch.hub.get_dir()) / "checkpoints" / "convnext_tiny-983f1562.pth"
    if path:
        with open(path, "rb") as stream:
            if hashlib.file_digest(stream, "sha256").hexdigest() != "983f1562536e84ff750a1576fb08e54de751dbf2e17c0d8a4a13704341fdcd3d":
                raise ValueError("Expected official torchvision ConvNeXt-Tiny ImageNet-1K V1 weights")
        os.environ["SCENE_CONVNEXT_WEIGHTS"] = str(path)
    f = convnext_features()
    prefix = nn.ModuleList([f[:2], f[2:4], nn.Sequential(f[4], f[5][:-2])])
    return prefix.eval().requires_grad_(False).to(device), f[5][-2:]


@torch.no_grad()
def cache_pyramid(paths, prefix, device):
    banks = []
    mean = torch.tensor([.485, .456, .406], device=device)[None, :, None, None]
    std = torch.tensor([.229, .224, .225], device=device)[None, :, None, None]
    for start in range(0, len(paths), 24):
        images = []
        for p in paths[start:start + 24]:
            with Image.open(p) as im:
                images.append(np.asarray(im.convert("RGB").resize((240, 160), Image.Resampling.BILINEAR)))
        x = torch.from_numpy(np.stack(images)).to(device).permute(0, 3, 1, 2)
        x = (x.float() / 255 - mean) / std
        for stage, layer in enumerate(prefix):
            x = layer(x)
            if start == 0:
                banks.append(torch.empty((len(paths), *x.shape[1:]), dtype=torch.float16))
            banks[stage][start:start + len(x)].copy_(x)
    return banks


def grid(height, width, ref):
    y, x = torch.meshgrid(torch.linspace(-1, 1, height, device=ref.device),
                          torch.linspace(-1, 1, width, device=ref.device), indexing="ij")
    return torch.stack((x, y), dim=-1).reshape(-1, 2)


def pool_regions(f4, boxes):
    """Tight normalized xyxy boxes are in original scene coordinates. Preserve candidate order."""
    h, w = f4.shape[-2:]
    scale = f4.new_tensor([w, h, w, h])
    rois = [f4.new_tensor(b).reshape(-1, 4) * scale for b in boxes]
    features = roi_align(f4, rois, (7, 7), sampling_ratio=2, aligned=True)
    vectors = F.adaptive_avg_pool2d(features, (2, 2)).flatten(1)
    return vectors.split([len(b) for b in boxes])


class CrossLayer(nn.Module):
    def __init__(self):
        super().__init__()
        self.cross = nn.MultiheadAttention(128, 4, batch_first=True)
        self.norm = nn.LayerNorm(128)
        self.ff = nn.Sequential(nn.Linear(128, 256), nn.GELU(), nn.Linear(256, 128))
        self.out = nn.LayerNorm(128)

    def forward(self, q, scene):
        q = self.norm(q + self.cross(q, scene, scene, need_weights=False)[0])
        return self.out(q + self.ff(q))


class TwinDiscriminator(nn.Module):
    def __init__(self, vocab_size, tail, max_exact=24):
        super().__init__()
        self.tail = tail
        self.max_exact = max_exact
        self.lateral = nn.ModuleList(nn.Conv2d(c, 96, 1) for c in (96, 192, 384))
        self.high = nn.Sequential(nn.GroupNorm(8, 96), nn.GELU(), nn.Conv2d(96, 96, 3, padding=1))
        self.word = nn.Embedding(vocab_size, 64, padding_idx=0)
        self.gru = nn.GRU(64, 64, batch_first=True, bidirectional=True)
        self.attr = nn.Linear(len(CONCEPTS), 128)
        self.rel, self.pos = nn.Embedding(7, 128), nn.Embedding(11, 128)
        self.definite = nn.Embedding(2, 128)
        self.roles = nn.Parameter(torch.randn(2, 128) * .02)
        self.visual = nn.Linear(96, 128)
        self.xy = nn.Linear(2, 128)
        self.scales = nn.Parameter(torch.randn(2, 128) * .02)
        self.attention = nn.ModuleList([CrossLayer(), CrossLayer()])
        self.sentence = nn.Sequential(nn.Linear(384, 128), nn.LayerNorm(128), nn.GELU())
        self.single = nn.Linear(128, 1)
        self.ordered = nn.Sequential(nn.Linear(384, 128), nn.GELU(), nn.Linear(128, 1))
        self.count_query = nn.Sequential(nn.Linear(256, 128), nn.GELU(), nn.Linear(128, 96))
        self.anchor = nn.Linear(128, 96)
        self.spatial = nn.Sequential(nn.Linear(128, 32), nn.GELU(), nn.Linear(32, 4))
        self.density_bias = nn.Parameter(torch.tensor(-6.5))
        self.count_shape = nn.Sequential(nn.Linear(96 + 3, 96), nn.GELU(), nn.Linear(96, max_exact + 4))

    def pyramid(self, features):
        a, b, c = features
        c = self.lateral[2](self.tail(c))
        b = self.lateral[1](b) + F.interpolate(c, size=b.shape[-2:], mode="nearest")
        a = self.high(self.lateral[0](a) + F.interpolate(b, size=a.shape[-2:], mode="nearest"))
        return a, b, c

    def distribution(self, high, lookup, target, reference, condition):
        # No word embeddings, threshold or operation enter this branch. For equal predicates
        # the two captions index the same distribution, including across paraphrases.
        fine = high.flatten(2).transpose(1, 2)[lookup]
        xy = grid(*high.shape[-2:], high)
        query = self.count_query(torch.cat((target, reference + condition), 1))
        anchor = (fine @ self.anchor(reference).unsqueeze(-1)).squeeze(-1) / math.sqrt(96)
        anchor_xy = anchor.softmax(1) @ xy
        offsets = xy[None] - anchor_xy[:, None]
        location = torch.cat((offsets, xy.expand(len(fine), -1, -1)), dim=-1)
        score = ((fine @ query.unsqueeze(-1)).squeeze(-1) / math.sqrt(96)
                 + (location * self.spatial(condition)[:, None]).sum(-1))
        density = (score + self.density_bias).sigmoid().sum(1)
        stats = torch.stack((density.log1p(), score.amax(1), score.mean(1)), 1)
        params = self.count_shape(torch.cat((query, stats), 1))
        # Last bin denotes any count above max_exact.
        bins = torch.arange(self.max_exact + 2, device=high.device)
        width = .45 + F.softplus(params[:, :1])
        distance = (bins - density[:, None]).clamp(-40, 40)
        distance = torch.cat((distance[:, :-1], distance[:, -1:].clamp_min(0)), 1)
        # The categorical component keeps gradients available when a badly initialized
        # density map places essentially zero Gaussian mass on the observed count.
        logits = params[:, 2:].double()
        peaked = (logits - .5 * (distance / width).square()).softmax(-1)
        mix = (params[:, 1:2] - 2).double().sigmoid()
        return (1 - mix) * peaked + mix * logits.softmax(-1)

    def forward(self, features, lookup, program, tokens, twin):
        a, b, c = self.pyramid(features)
        memory = []
        for scale, v in enumerate((b, c)):
            visual = self.visual(v.flatten(2).transpose(1, 2))
            memory.append(visual + self.xy(grid(*v.shape[-2:], v)) + self.scales[scale])
        memory = torch.cat(memory, 1)[lookup]
        lengths = tokens.ne(0).sum(1).clamp_min(1).cpu()
        _, state = self.gru(pack_padded_sequence(self.word(tokens), lengths, batch_first=True, enforce_sorted=False))
        text = torch.cat(tuple(state), 1)
        target, reference = [self.attr(x) for x in program[:, 5:].float().chunk(2, dim=1)]
        cond = self.rel(program[:, 2]) + self.pos(program[:, 3]) + self.definite(program[:, 4])
        q = torch.stack((target, reference), 1) + text[:, None] + cond[:, None] + self.roles
        for layer in self.attention:
            q = layer(q, memory)
        rep = self.sentence(torch.cat((q.flatten(1), text), 1))
        unary = self.single(rep).squeeze(1)
        pair = self.ordered(torch.cat((rep, rep[twin], rep - rep[twin]), 1)).squeeze(1) + unary
        mass = self.distribution(a, lookup, target, reference, cond)
        op, k = program[:, 0], program[:, 1]
        numeric = (op >= OPS.index("exists")) & (op <= OPS.index("le")) & (k <= self.max_exact)
        values = torch.arange(mass.shape[1], device=mass.device)
        event = torch.where(op[:, None] == OPS.index("exists"), values > 0, values == k[:, None])
        event = torch.where(op[:, None] == OPS.index("ge"), values >= k[:, None], event)
        event = torch.where(op[:, None] == OPS.index("le"), values <= k[:, None], event)
        yes = (mass * event).sum(1).clamp_min(1e-15).log()
        no = (mass * ~event).sum(1).clamp_min(1e-15).log()
        single = torch.where(numeric, yes - no, unary)
        same_counter = numeric & numeric[twin] & (program[:, 2:] == program[twin, 2:]).all(1)
        margin = torch.where(same_counter, yes - yes[twin], pair - pair[twin])
        paired = twin != torch.arange(len(twin), device=twin.device)
        return single, torch.where(paired, margin, single), mass


def pair_loss(score, twin, labels, rank_weight):
    # Exactly one signed margin per complete training pair, oriented by the positive label.
    take = (twin != torch.arange(len(twin), device=twin.device)) & (labels == 1)
    m = score[take]
    if not m.numel():
        return score.sum() * 0
    return F.softplus(-m).mean() + rank_weight * F.softplus(-m[:, None] - m[None, :]).mean()
