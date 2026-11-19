"""Weakly supervised count distributions on frozen ConvNeXt maps and object slots."""

import math
from time import perf_counter

import numpy as np
import torch
from sklearn.metrics import roc_auc_score
from torch import nn
from torch.nn import functional as F

from counter import BINS, CountModel, counter_predictions
from semantics import GROUPS, REL_NAMES
from vision import GEOMETRY_DIM


def count_groups(cache):
    """One vote per training image and described set, irrespective of numeric paraphrases."""
    rows = cache.rows.cpu().numpy()
    program = cache.program[cache.rows].cpu().numpy()
    keys = np.column_stack((cache.scene[cache.rows].cpu().numpy(), program[:, 2:]))
    _, first, group = np.unique(keys, axis=0, return_index=True, return_inverse=True)
    joint = np.ones((len(first), BINS), dtype=bool)
    np.logical_and.at(joint, group, cache.allowed[cache.rows].cpu().numpy())
    numeric = np.zeros(len(first), dtype=bool)
    np.logical_or.at(numeric, group, cache.route[cache.rows].cpu().numpy())
    valid = joint.any(1) & (program[first, 3] <= 6)
    device = cache.program.device
    return (torch.as_tensor(rows[first[valid]], device=device), torch.as_tensor(joint[valid], device=device),
            torch.as_tensor(numeric[valid], device=device), int((~joint.any(1)).sum()))


class DensityCounter(nn.Module):
    def __init__(self, grouped, token_width, side):
        super().__init__()
        self.grouped = grouped.requires_grad_(False)
        self.side = side
        self.groups = [len(group.split()) for group in GROUPS]
        self.visual = nn.Sequential(nn.Conv2d(token_width, 48, 1), nn.GroupNorm(6, 48), nn.GELU(),
                                    nn.Conv2d(48, 48, 3, padding=1), nn.GELU(),
                                    nn.Conv2d(48, 2 + sum(self.groups), 1))
        # Generic scene initially has about six objects regardless of map resolution.
        nn.init.constant_(self.visual[-1].bias[0:1], -2.8)
        coords = (torch.arange(side, dtype=torch.float32) + 0.5) / side
        y, x = torch.meshgrid(coords, coords, indexing="ij")
        self.register_buffer("xy", torch.stack((x.flatten(), y.flatten()), 1))
        self.register_buffer("bins", torch.arange(BINS, dtype=torch.float32))
        self.log_scale = nn.Parameter(torch.tensor(-1.0))
        self.mixing = nn.Linear(3, 1)
        nn.init.zeros_(self.mixing.weight)
        nn.init.constant_(self.mixing.bias, -0.6)

    def spatial_gate(self, cache, rows, foot):
        """Soft cell-to-anchor relation, including uncertain/absent and multiple anchors."""
        program = cache.program[rows]
        x, y = self.xy.T
        gate = torch.ones_like(foot)
        rel_rows = torch.where(program[:, 2] > 0)[0]
        if len(rel_rows):
            active = rows[rel_rows]
            geometry = cache.features[cache.scene[active], :, -(GEOMETRY_DIM + 1):-1]
            center_x, center_y, anchor_foot, width, height, _ = geometry.unbind(2)
            dx = x[:, None] - center_x[:, None]
            dy = y[:, None] - center_y[:, None]
            dz = foot[rel_rows, :, None] - anchor_foot[:, None]
            relation = program[rel_rows, 2, None, None]
            delta = torch.where(relation <= 2, dx, torch.where(relation <= 4, dz, dy))
            positive = ((relation == REL_NAMES.index("right") + 1) | (relation == REL_NAMES.index("front") + 1)
                        | (relation == REL_NAMES.index("below") + 1))
            side = (24 * torch.where(positive, delta, -delta)).sigmoid()
            # Suppress the anchor's own footprint in the target density.
            same = (-0.5 * ((dx / (0.32 * width[:, None]).clamp_min(0.02)).square()
                            + (dy / (0.32 * height[:, None]).clamp_min(0.02)).square())).exp()
            weight = cache.matches[active, :, 1][:, None]
            pair = side * (1 - same)
            any_anchor = 1 - (1 - pair * weight).prod(2)
            present = 1 - (1 - weight).prod(2)
            one_anchor = present * (pair * weight).sum(2) / weight.sum(2).clamp_min(1e-8)
            gate = gate.index_copy(0, rel_rows, torch.where(program[rel_rows, 4:5].bool(), one_anchor, any_anchor))
        pos = program[:, 3:4]
        distance = torch.where(pos <= 2, x - 0.5, torch.where(pos <= 4, foot - 0.5, y - 0.5))
        positive = (pos == 2) | (pos == 3) | (pos == 6)
        return torch.where(pos > 0, (24 * torch.where(positive, distance, -distance)).sigmoid() * gate, gate)

    def evidence(self, cache, rows):
        unique, lookup = torch.unique(cache.scene[rows], return_inverse=True)
        tokens = cache.tokens[unique].float().transpose(1, 2).reshape(len(unique), -1, self.side, self.side)
        with torch.autocast(tokens.device.type, dtype=torch.float16, enabled=tokens.is_cuda):
            field = self.visual(tokens.contiguous(memory_format=torch.channels_last))
        field = field.float().flatten(2).transpose(1, 2)
        quantity = F.softplus(field[..., 0]) * (100 / self.side**2)
        foot = (self.xy[:, 1] + 0.15 * field[..., 1].sigmoid())[lookup].clamp_max(1)
        target = cache.program[rows, 5:5 + sum(self.groups)]
        density = quantity[lookup]
        for logits, attrs in zip(field[..., 2:].split(self.groups, -1), target.split(self.groups, -1)):
            match = (logits.softmax(-1)[lookup] * attrs[:, None]).sum(2)
            density = density * torch.where(attrs.any(1, keepdim=True), match, 1.)
        count = (density * self.spatial_gate(cache, rows, foot)).sum(1, keepdim=True)
        sigma = 0.22 + F.softplus(self.log_scale + 0.25 * count.log1p())
        map_logits = -0.5 * ((self.bins - count) / sigma).square()
        with torch.no_grad():
            prior = self.grouped(cache, rows)
        mean = (prior * self.bins).sum(1, keepdim=True)
        variance = (prior * (self.bins - mean).square()).sum(1, keepdim=True)
        mix = self.mixing(torch.cat((count.log1p(), variance.log1p(), (mean - count).abs().log1p()), 1)).sigmoid().clamp(1e-6, 1 - 1e-6)
        # A mixture keeps both plausible counts when the visual and slot branches disagree.
        log_map = map_logits.log_softmax(1)
        fused = torch.logaddexp(prior.clamp_min(1e-12).log() + (-mix).log1p(),
                                log_map + mix.clamp_min(1e-8).log())
        return fused, log_map, count.squeeze(1)

    def forward(self, cache, rows):
        return self.evidence(cache, rows)[0].exp()


def fit_grouped(train, dev, *, grouped=None, epochs):
    rows, allowed, numeric, conflicts = count_groups(train)
    dense = grouped is not None
    model = (DensityCounter(grouped, train.tokens.size(2), math.isqrt(train.tokens.size(1))) if dense
             else CountModel(train.features.size(-1))).to(rows.device)
    optimizer = torch.optim.AdamW((p for p in model.parameters() if p.requires_grad), lr=0.001, weight_decay=0.005)
    scaler = torch.amp.GradScaler("cuda", enabled=dense and rows.is_cuda)
    check = torch.where(dev.route & (dev.program[:, 3] <= 6))[0]
    best, best_epoch, best_auc = None, 0, -1.0
    history = []
    for epoch in range(1, epochs + 1):
        if not len(rows) or not len(check):
            break
        tick = perf_counter()
        model.train()
        for batch in torch.randperm(len(rows), device=rows.device).split(64 if dense else 192):
            subset, weights = allowed[batch], 1. + 2. * numeric[batch].float()
            if dense:
                fused, log_map, count = model.evidence(train, rows[batch])
                exact = subset.sum(1) == 1
                target = subset.long().argmax(1).float()
                losses = -fused.masked_fill(~subset, -torch.inf).logsumexp(1)
                losses -= 0.4 * log_map.masked_fill(~subset, -torch.inf).logsumexp(1)
                losses += 0.35 * exact * F.smooth_l1_loss(count, target, reduction="none")
            else:
                mass = model(train, rows[batch])
                losses = -(mass * subset).sum(1).clamp_min(1e-10).log()
            loss = (losses * weights).sum() / weights.sum()
            optimizer.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            nn.utils.clip_grad_norm_(model.parameters(), 3.0, error_if_nonfinite=not scaler.is_enabled())
            scaler.step(optimizer)
            scaler.update()
        predictions = counter_predictions(model, dev, check)
        logits = (0.5 * (dev.base + predictions)).double().cpu().numpy()
        auc = float(roc_auc_score(dev.labels.cpu().numpy(), logits))
        elapsed = perf_counter() - tick
        history.append(dict(epoch=epoch, dev_auc=auc, seconds=round(elapsed, 2)))
        print("density" if dense else "grouped slots", history[-1], flush=True)
        if auc > best_auc:
            best_auc, best_epoch = auc, epoch
            best = {k: v.detach().clone() for k, v in model.state_dict().items() if not k.startswith("grouped.")}
        if epoch - best_epoch >= 5:
            break
    if best is not None:
        model.load_state_dict(best, strict=not dense)
    return model, dict(best_epoch=best_epoch, history=history, groups=len(rows), conflicts_omitted=conflicts,
                       exact_count_groups=int((allowed.sum(1) == 1).sum()), numeric_groups=int(numeric.sum()))
