"""Frozen multiscale image features and caption-independent object slots."""

import math
import os

import numpy as np
from PIL import Image
import torch
from torch import nn
from torch.nn import functional as F

from grounder import Grounder
from vision import COLORS, GEOMETRY_DIM, GRID, MAX_OBJECTS, SIZE


FEATURE_SIDE = SIZE // 8
FEATURE_CHANNELS = 128 + 256
FREE_SLOTS = 4
SLOT_STEPS = 3


def image_encoder(device):
    from torchvision.models import ResNet34_Weights, resnet34

    weights = os.environ.get("SCENE_RESNET_WEIGHTS")
    if weights:
        model = resnet34(weights=None)
        model.load_state_dict(torch.load(weights, map_location="cpu", weights_only=True))
    else:
        model = resnet34(weights=ResNet34_Weights.IMAGENET1K_V1, progress=True)
    stem = nn.Sequential(model.conv1, model.bn1, model.relu, model.maxpool, model.layer1, model.layer2)
    return nn.ModuleList([stem, model.layer3]).eval().requires_grad_(False).to(device)


@torch.no_grad()
def cache_features(paths, encoder, device, name):
    cache_shape = (len(paths), FEATURE_CHANNELS, FEATURE_SIDE, FEATURE_SIDE)
    cache_bytes = math.prod(cache_shape) * 2
    on_gpu = device.type == "cuda" and cache_bytes < torch.cuda.mem_get_info(device)[0] * 0.25
    storage = device if on_gpu else torch.device("cpu")
    features = torch.empty(cache_shape, dtype=torch.float16, device=storage)
    pixels = torch.empty((len(paths), 3, FEATURE_SIDE, FEATURE_SIDE), dtype=torch.float32, device=storage)
    mean = torch.tensor([0.485, 0.456, 0.406], device=device)[None, :, None, None]
    std = torch.tensor([0.229, 0.224, 0.225], device=device)[None, :, None, None]
    batch_size = 48
    for start in range(0, len(paths), batch_size):
        images = []
        for path in paths[start : start + batch_size]:
            with Image.open(path) as source:
                image = source.convert("RGB").resize((SIZE, SIZE), Image.Resampling.BILINEAR)
                images.append(np.asarray(image))
        rgb = torch.from_numpy(np.stack(images)).to(device).permute(0, 3, 1, 2).float() / 255
        with torch.autocast(device.type, dtype=torch.float16, enabled=device.type == "cuda"):
            shallow = encoder[0]((rgb - mean) / std)
            deep = encoder[1](shallow)
        deep = F.interpolate(deep.float(), shallow.shape[-2:], mode="bilinear", align_corners=False)
        end = start + len(images)
        features[start:end, :128].copy_(shallow)
        features[start:end, 128:].copy_(deep)
        pixels[start:end].copy_(F.avg_pool2d(rgb, 8))
        if start == 0 or end // 1000 != start // 1000:
            print(f"{name}: cached ResNet features {end}/{len(paths)}", flush=True)
    return features, pixels


class SlotGrounder(Grounder):
    def __init__(self, vocab_size, types, width=96):
        super().__init__(vocab_size, types, width)
        coordinates = (torch.arange(FEATURE_SIDE, dtype=torch.float32) + 0.5) / FEATURE_SIDE
        yy, xx = torch.meshgrid(coordinates, coordinates, indexing="ij")
        self.register_buffer("xy", torch.stack((xx, yy), -1).reshape(-1, 2))
        self.visual = nn.Sequential(nn.Linear(FEATURE_CHANNELS + 5, width), nn.LayerNorm(width), nn.GELU())
        self.dense_norm = nn.LayerNorm(width)
        self.keys = nn.Linear(width, width, bias=False)
        self.values = nn.Linear(width, width, bias=False)
        self.queries = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, width, bias=False))
        self.free = nn.Parameter(torch.randn(FREE_SLOTS + 1, width) * 0.2)
        self.seed_norm = nn.LayerNorm(width)
        self.update = nn.GRUCell(width, width)
        self.refine_slot = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, width * 2), nn.GELU(), nn.Linear(width * 2, width))
        self.object_output = nn.Sequential(nn.Linear(2 * width + GEOMETRY_DIM, width), nn.LayerNorm(width), nn.GELU())
        self.render = nn.Linear(width, 9)

    def scenes(self, proposals, grid, maps, pixels, reconstruct, return_masks=False):
        scene_count = maps.size(0)
        xy = self.xy.expand(scene_count, -1, -1)
        rgb = pixels.flatten(2).transpose(1, 2)
        tokens = self.visual(torch.cat((maps.flatten(2).transpose(1, 2).float(), rgb, xy), -1))
        pooled = F.avg_pool2d(tokens.transpose(1, 2).reshape(scene_count, -1, FEATURE_SIDE, FEATURE_SIDE), 2)
        dense = self.dense_norm(pooled.flatten(2).transpose(1, 2) + self.grid(grid))
        guided = proposals[:, :, 5] > 0
        valid = F.pad(guided, (0, FREE_SLOTS + 1), value=True)
        prior_xy = proposals[:, :, None, :2]
        spread = (proposals[:, :, None, 3:5] * 0.55).clamp_min(1 / FEATURE_SIDE)
        distance = (((xy[:, None] - prior_xy) / spread) ** 2).sum(-1)
        location_bias = F.pad((-0.5 * distance).clamp_min(-8), (0, 0, 0, FREE_SLOTS + 1))
        seeds = (-0.5 * distance).softmax(-1) @ tokens
        proposal_features = self.obj(proposals) * guided[..., None]
        slots = self.seed_norm(torch.cat((proposal_features + seeds, self.free.expand(scene_count, -1, -1)), 1))
        if self.training:
            slots = slots + torch.randn_like(slots) * 0.03
        keys, values = self.keys(tokens).transpose(1, 2), self.values(tokens)
        for step in range(SLOT_STEPS):
            logits = (self.queries(slots) @ keys) / math.sqrt(slots.size(-1))
            logits = logits + (1 - step / SLOT_STEPS) * location_bias
            masks = logits.masked_fill(~valid[:, :, None], -1e4).softmax(1)
            weights = masks / masks.sum(2, keepdim=True).clamp_min(1e-5)
            updates = weights @ values
            slots = self.update(updates.flatten(0, 1), slots.flatten(0, 1)).reshape_as(slots)
            slots = slots + self.refine_slot(slots)

        centers = weights @ xy
        variance = (weights @ xy.square() - centers.square()).clamp_min(1e-5)
        extent = variance.sqrt()
        foot = (centers[:, :, 1:2] + 1.7 * extent[:, :, 1:2]).clamp(0, 1)
        area = masks.mean(2)
        geometry = torch.cat((centers, foot, 3.4 * extent, area[:, :, None]), -1)[:, :-1]
        hint = F.pad(proposals[:, :, :GEOMETRY_DIM], (0, 0, 0, FREE_SLOTS))
        geometry = torch.where(F.pad(guided, (0, FREE_SLOTS))[:, :, None], 0.45 * geometry + 0.55 * hint, geometry)
        color_prior = proposals[:, :, GEOMETRY_DIM : GEOMETRY_DIM + len(COLORS)]
        raw = torch.cat((geometry, F.pad(0.65 * color_prior, (0, 0, 0, FREE_SLOTS))), -1)
        proposal_features = F.pad(proposal_features, (0, 0, 0, FREE_SLOTS))
        features = self.object_output(torch.cat((slots[:, :-1], proposal_features, geometry), -1))
        free_penalty = F.pad(torch.full_like(area[:, MAX_OBJECTS:-1], 6.0), (MAX_OBJECTS, 0))
        mass_prior = (area[:, :-1] * FEATURE_SIDE**2).clamp_min(0.01).log().clamp(-4, 2)
        existence = (self.present(features).squeeze(-1) - free_penalty + mass_prior).sigmoid()
        valid_objects = valid[:, :-1]
        result = (raw, features, valid_objects, dense, existence)
        if return_masks:
            return result, masks[:, :-1]
        if not reconstruct:
            return result, None

        colors, gradients_x, gradients_y = self.render(slots).chunk(3, -1)
        delta = xy[:, None] - centers[:, :, None]
        rendered = (
            colors[:, :, None] + gradients_x[:, :, None] * delta[..., :1] + gradients_y[:, :, None] * delta[..., 1:]
        ).sigmoid()
        decoded = (masks[..., None] * rendered).sum(1)
        foreground = grid[..., -1].reshape(scene_count, GRID, GRID).repeat_interleave(2, 1).repeat_interleave(2, 2)
        foreground = foreground.flatten(1)
        reconstruction = ((decoded - rgb).square() * (1 + 3 * foreground[..., None])).mean()
        background = F.binary_cross_entropy(masks[:, -1].clamp(1e-5, 1 - 1e-5), 1 - foreground)
        return result, reconstruction + 0.15 * background

    def forward(self, proposals, grid, maps, pixels, lookup, tokens, types, program):
        scene_values, reconstruction = self.scenes(proposals, grid, maps, pixels, self.training)
        raw, features, valid, dense, existence = (value[lookup] for value in scene_values)
        return self.score(raw, features, valid, dense, tokens, types, program, existence), reconstruction
