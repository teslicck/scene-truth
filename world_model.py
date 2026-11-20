"""Rank coherent image parses and marginalize program answers over those parses."""

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from grounder import ProgramExecutor
from semantics import CONCEPTS, GROUPS
from vision import OBJECT_DIM
from world_centers import block
from world_regions import PATCH, RENDER


def pack_scenes(scenes, device, clip_cache=None):
    """Index 0 is padding everywhere. Real candidates have batch-wide unique IDs."""
    layouts = [group for scene in scenes for group in scene.groups]
    groups = max(1, max(len(scene.groups) for scene in scenes))
    choices = max((len(group) for group in layouts), default=1)
    members = max(1, max((len(option) for g in layouts for option in g), default=0))
    ids = np.zeros((len(scenes), groups, choices, members), np.int64)
    valid = np.zeros(ids.shape[:3], bool)
    valid[:, :, 0] = True  # absent groups have a single empty option
    targets = np.zeros((len(scenes), groups, 2, RENDER**2), np.float32)
    patches = [np.zeros((4, PATCH, PATCH), np.uint8)]
    geometry = [np.zeros(OBJECT_DIM, np.float32)]
    projections = [np.zeros(RENDER**2, np.int16)]
    for s, scene in enumerate(scenes):
        offset = len(patches)
        for g, options in enumerate(scene.groups):
            targets[s, g] = scene.targets[g]
            for a, option in enumerate(options):
                valid[s, g, a] = True
                ids[s, g, a, : len(option)] = np.asarray(option, dtype=np.int64) + offset
        patches.extend(scene.patches)
        geometry.extend(scene.descriptors)
        projections.extend(scene.projections)
    packed = tuple(
        torch.as_tensor(np.asarray(value), device=device)
        for value in (patches, geometry, projections, ids, valid, targets)
    )
    if clip_cache is None:
        return packed
    views, _, dim = clip_cache[0].shape
    padding = np.zeros((views, 1, dim), dtype=np.float16)
    for scene, bank in zip(scenes, clip_cache, strict=True):
        if bank.shape != (views, len(scene.patches), dim):
            raise ValueError("CLIP cache and candidate list have different shapes")
    bank = np.concatenate([padding, *clip_cache], axis=1)
    return (*packed, torch.as_tensor(bank, device=device))


def best_worlds(scores, options, width):
    """Exact K best sums of local scores for disjoint groups, including empty scenes."""
    batch, ngroups, noptions = scores.shape
    sums = scores.new_zeros(batch, 1)
    paths = options.new_empty(batch, 1, 0)
    for g in range(ngroups):
        next_scores = (sums[:, :, None] + scores[:, None, g]).flatten(1)
        sums, ix = next_scores.topk(min(width, next_scores.size(1)), dim=1)
        parent = ix // noptions
        paths = torch.cat(
            (paths.gather(1, parent[:, :, None].expand(-1, -1, g)), (ix % noptions)[:, :, None]), 2
        )
    b = torch.arange(batch, device=scores.device)[:, None, None]
    g = torch.arange(ngroups, device=scores.device)[None, None, :]
    chosen = options[b, g, paths].flatten(2)
    chosen = chosen.sort(dim=2, descending=True).values
    n = max(1, int((chosen > 0).sum(2).max().item()))
    return sums, chosen[:, :, :n]


class WorldModel(ProgramExecutor):
    def __init__(self, vocab_size, width=8, clip_dim=0, roi_dim=0):
        super().__init__()
        self.width = width
        self.group_sizes = [len(group.split()) for group in GROUPS]
        self.crop = nn.Sequential(
            block(4, 32, 2), block(32, 48, 2), block(48, 64, 2), nn.AvgPool2d(3), nn.Flatten()
        )
        self.contour = nn.Sequential(block(2, 16, 2), block(16, 24, 2), nn.AvgPool2d(6), nn.Flatten())
        self.fuse = nn.Sequential(nn.Linear(256 + 96 + OBJECT_DIM, 128), nn.LayerNorm(128), nn.SiLU())
        self.concepts = nn.Linear(128, len(CONCEPTS))
        self.present = nn.Linear(128, 1)
        nn.init.constant_(self.present.bias, 2.0)
        self.depth = nn.Linear(128, 1)
        nn.init.zeros_(self.depth.weight)
        nn.init.zeros_(self.depth.bias)
        self.render = nn.Linear(128, 2 * RENDER**2)
        self.quality = nn.Linear(128, 1)
        self.option_score = nn.Sequential(nn.Linear(132, 48), nn.SiLU(), nn.Linear(48, 1))
        self.word = nn.Embedding(vocab_size, 64, padding_idx=0)
        self.fallback = nn.Sequential(nn.Linear(192, 96), nn.SiLU(), nn.Linear(96, 1))
        self.clip_adapter = (
            nn.Sequential(nn.LayerNorm(clip_dim), nn.Linear(clip_dim, 128), nn.SiLU()) if clip_dim else None
        )
        self.roi_adapter = (
            nn.Sequential(nn.LayerNorm(roi_dim), nn.Linear(roi_dim, 128), nn.SiLU()) if roi_dim else None
        )

    def forward(self, packed, lookup, program, tokens, mirror=False):
        patches, raw, proj, options, valid, targets = packed[:6]
        pixels = patches.float() / 255
        if mirror:
            pixels = pixels.flip((-1,))
            raw = raw.clone()
            raw[:, 0] = 1 - raw[:, 0]
            raw[:, -128:] = raw[:, -128:].reshape(-1, 2, 8, 8).flip((-1,)).flatten(1)
        gray = pixels[:, :3].mean(1, keepdim=True)
        features = self.fuse(
            torch.cat((self.crop(pixels), self.contour(torch.cat((gray, pixels[:, 3:]), 1)), raw), 1)
        )
        if self.clip_adapter is not None:
            features = features + self.clip_adapter(packed[6][int(mirror)].float())
        if self.roi_adapter is not None:
            features = features + self.roi_adapter(packed[6].float())
        depth = raw[:, 2] + 0.3 * self.depth(features).squeeze(1).tanh()
        decoded = self.render(features).reshape(-1, 2, RENDER, RENDER).sigmoid()
        decoded = torch.cat((decoded[:, :1], decoded[:, :1] * decoded[:, 1:]), 1)
        local_target = F.avg_pool2d(torch.cat((pixels[:, 3:], gray * pixels[:, 3:]), 1), PATCH // RENDER)
        reconstruction = (decoded[1:] - local_target[1:]).square().sum() / max(1, local_target[1:].numel())
        # Project each predicted crop back to its group's coordinates. Front objects occlude rear ones.
        render = decoded.flip((-1,)) if mirror else decoded
        render = F.pad(render.flatten(2), (0, 1)).gather(2, proj.long()[:, None].expand(-1, 2, -1))
        order = depth[options].masked_fill(options == 0, -10.0).argsort(dim=-1)
        ordered = options.gather(-1, order)
        layers = render[ordered] * (ordered != 0)[..., None, None]
        alpha, luminance = layers.unbind(-2)
        coverage = torch.zeros_like(alpha[..., 0, :])
        brightness = torch.zeros_like(coverage)
        for opacity, light in zip(alpha.unbind(-2), luminance.unbind(-2)):
            coverage = opacity + (1 - opacity) * coverage
            brightness = light + (1 - opacity) * brightness
        mask_error = (coverage - targets[:, :, None, 0]).abs().mean(-1)
        gray_error = (brightness - targets[:, :, None, 1]).abs().mean(-1)
        real = options != 0
        count = real.sum(-1)
        pooled = (features[options] * real[..., None]).sum(-2) / count.clamp_min(1)[..., None]
        quality = (self.quality(features).squeeze(1)[options] * real).sum(-1) / count.clamp_min(1)
        stats = torch.stack((mask_error, gray_error, count.float().log1p(), quality), -1)
        scores = (
            self.option_score(torch.cat((pooled, stats), -1)).squeeze(-1)
            + quality
            - 2 * mask_error
            - gray_error
        )
        scores = scores.masked_fill(~valid, -torch.inf)
        sums, instances = best_worlds(scores, options, self.width)
        weights = sums.double().softmax(-1)
        selected = instances[lookup]
        rows, worlds, n = selected.shape
        obj = selected.reshape(-1, n)
        questions = program.repeat_interleave(worlds, 0)
        # DP in double precision preserves tails on confident numeric and negative statements.
        existence = self.present(features).squeeze(1).sigmoid().double()[obj]
        prob, mass = self.execute(
            raw[obj],
            features[obj],
            obj != 0,
            questions,
            existence,
            depth_order=depth[obj],
            return_probability=True,
        )
        prob = prob.reshape(rows, worlds)
        unknown = program[:, 0] == 0
        scene = (features[selected] * (selected != 0)[..., None]).sum(2) / (selected != 0).sum(2).clamp_min(
            1
        )[..., None]
        words = self.word(tokens).sum(1) / (tokens != 0).sum(1).clamp_min(1)[:, None]
        fallback = self.fallback(torch.cat((scene, words[:, None].expand(-1, worlds, -1)), dim=-1))
        fallback = fallback.squeeze(-1).double().sigmoid()
        prob = torch.where(unknown[:, None], fallback, prob)
        prob = prob.clamp(1e-12, 1 - 1e-12)
        row_weights = weights[lookup]
        mean = (row_weights * prob).sum(1).clamp(1e-12, 1 - 1e-12)
        distribution = (mass.reshape(rows, worlds, -1) * row_weights[:, :, None]).sum(1)
        return (
            mean,
            prob,
            weights,
            distribution,
            reconstruction,
            (row_weights * fallback).sum(1).clamp(1e-12, 1 - 1e-12),
        )
