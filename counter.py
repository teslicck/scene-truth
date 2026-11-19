"""Fit a number-independent count distribution on frozen object slots."""

from time import perf_counter

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from sklearn.metrics import roc_auc_score

from grounder import select_count
from semantics import CONCEPTS, OPS, POSITIONS, REL_NAMES, NUM, clean
from slots import FREE_SLOTS
from vision import GEOMETRY_DIM, MAX_OBJECTS


BINS = MAX_OBJECTS + FREE_SLOTS + 1
COUNT_BATCH = 192
BASE_SHARE = 0.35


class CountCache:
    """Row-aligned frozen evidence. Images and captions are scored independently."""

    @torch.inference_mode()
    def __init__(self, base, data, columns, fit=False, swap=False, dense_maps=False, mirror=False):
        base.eval()
        program = data.mirror_program if mirror else data.program
        device = program.device
        self.program = program
        self.scene = data.swapped_scenes[data.scenes] if swap else data.scenes
        self.labels = data.y
        self.base = torch.empty(len(program), device=device)
        self.prior = torch.zeros(len(program), BINS, device=device)
        self.matches = torch.zeros(len(program), BINS - 1, 3, device=device)
        numeric = [any(word in NUM or word.isdigit() for word in clean(text).split())
                   for text in data.frame[columns["caption"]]]
        quantified = (program[:, 0] >= OPS.index("exact")) & (program[:, 0] <= OPS.index("le"))
        self.route = quantified & torch.tensor(numeric, device=device)
        self.eligible = quantified | (program[:, 0] == OPS.index("exists"))
        self.rows = torch.where(self.eligible if fit else self.route)[0]
        for indices in data.batches(32):
            proposals, grid, maps, pixels, lookup, words, types, questions = data.inputs(indices, swap=swap, mirror=mirror)
            result = base.scenes(proposals, grid, maps, pixels, False, return_masks=True, return_tokens=dense_maps)
            scene_values, masks = result[:2]
            raw, features, valid, dense, existence = scene_values
            scenes = torch.unique(self.scene[indices])
            if dense_maps:
                tokens = result[2]
                if not hasattr(self, "tokens"):
                    self.tokens = tokens.new_empty((len(data.paths), *tokens.shape[1:]), dtype=torch.float16)
                self.tokens[scenes] = tokens.half()
            normalized = F.normalize(masks, dim=-1, eps=1e-6)
            overlap = normalized @ normalized.transpose(1, 2)
            scene_features = torch.cat((features, raw[:, :, :GEOMETRY_DIM], existence.unsqueeze(-1)), -1)
            if not hasattr(self, "features"):
                size = len(data.paths)
                self.features = scene_features.new_empty(size, *scene_features.shape[1:])
                self.valid = valid.new_empty(size, valid.size(1))
                self.overlap = overlap.new_empty(size, *overlap.shape[1:])
            self.features[scenes], self.valid[scenes], self.overlap[scenes] = scene_features, valid, overlap
            fused, _, _ = base.score(raw[lookup], features[lookup], valid[lookup], dense[lookup],
                                      words, types, questions, existence[lookup])
            self.base[indices] = fused
            use = self.eligible[indices] if fit else self.route[indices]
            if use.any():
                selected = lookup[use]
                mass, matches = base.execute(raw[selected], features[selected], valid[selected],
                                               questions[use], existence[selected], count_details=True)
                self.prior[indices[use]], self.matches[indices[use]] = mass, matches
        if fit:
            self.allowed, self.joint_rows, self.conflicts = count_constraints(self)


def count_constraints(cache):
    """Intersect only observed train labels for identical scene and counted set."""
    groups = {}
    values = np.arange(BINS)
    flags = np.ones((len(cache.program), BINS), dtype=bool)
    informative = np.zeros(len(flags), dtype=bool)
    programs = cache.program.cpu().numpy()
    scenes = cache.scene.cpu().numpy()
    labels = cache.labels.cpu().numpy()
    for row in cache.rows.cpu().tolist():
        op, threshold, *description = programs[row].tolist()
        key = (int(scenes[row]), *description)
        accepted = {OPS.index("exists"): values > 0, OPS.index("exact"): values == threshold,
                    OPS.index("ge"): values >= threshold, OPS.index("le"): values <= threshold}[op]
        flags[row] = accepted if labels[row] else ~accepted
        groups.setdefault(key, []).append(row)
    conflicts = 0
    for rows in groups.values():
        joint = flags[rows].all(axis=0)
        if not joint.any():
            conflicts += 1
        else:
            informative[rows] = (flags[rows] != joint).any(axis=1)
            flags[rows] = joint
    device = cache.program.device
    return torch.tensor(flags, device=device), torch.tensor(informative, device=device), conflicts


class CountModel(nn.Module):
    def __init__(self, input_size, width=80):
        super().__init__()
        self.query = nn.Linear(2 * len(CONCEPTS) + len(REL_NAMES) + len(POSITIONS) + 3, width)
        self.input = nn.Linear(input_size + 3, width)
        self.norm = nn.LayerNorm(width)
        self.qkv = nn.Linear(width, width * 3)
        self.overlap_bias = nn.Parameter(torch.tensor(-1.0))
        self.ff = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, width * 2), nn.GELU(), nn.Linear(width * 2, width))
        self.readout = nn.Sequential(nn.Linear(width * 2 + BINS, width), nn.LayerNorm(width), nn.GELU(), nn.Linear(width, BINS))
        nn.init.zeros_(self.readout[-1].weight)
        nn.init.zeros_(self.readout[-1].bias)

    def forward(self, cache, rows):
        scenes = cache.scene[rows]
        program = cache.program[rows]
        query = self.query(torch.cat((program[:, 4:].float(), F.one_hot(program[:, 2], len(REL_NAMES) + 1),
                                      F.one_hot(program[:, 3], len(POSITIONS) + 1)), 1))
        valid = cache.valid[scenes]
        inputs = torch.cat((cache.features[scenes], cache.matches[rows]), -1)
        slots = self.input(inputs) + query[:, None]
        queries, keys, values = self.qkv(self.norm(slots)).chunk(3, -1)
        attention = queries @ keys.transpose(1, 2) / queries.size(-1)**0.5
        weights = (attention + self.overlap_bias * cache.overlap[scenes]).masked_fill(~valid[:, None], -1e4).softmax(-1)
        slots = slots + weights @ values
        slots = slots + self.ff(slots)
        matched = cache.matches[rows, :, 2] * valid
        pooled = torch.cat(((slots * matched.unsqueeze(-1)).sum(1) / (1 + matched.sum(1, keepdim=True)).sqrt(),
                            slots.masked_fill(~valid.unsqueeze(-1), -1e4).amax(1), cache.prior[rows]), -1)
        # Smoothing leaves a trainable path to counts assigned tiny mass by the executor.
        prior = (cache.prior[rows] + 0.001 / BINS).log()
        return (prior + self.readout(pooled)).softmax(-1)


@torch.no_grad()
def counter_predictions(counter, cache, rows):
    counter.eval()
    scores = cache.base.clone()
    for batch in rows.split(COUNT_BATCH):
        if len(batch):
            mass = counter(cache, batch)
            prob = select_count(mass, cache.program[batch, 0], cache.program[batch, 1])
            scores[batch] = torch.logit(prob.clamp(1e-6, 1 - 1e-6))
    return scores


def combine(cache, specialized):
    return torch.where(cache.route, BASE_SHARE * cache.base + (1 - BASE_SHARE) * specialized, cache.base)


def fit_counter(base, train, val, columns, max_epochs, deadline, spatial_only=False):
    train_cache = CountCache(base, train, columns, fit=True)
    val_cache = CountCache(base, val, columns)
    if spatial_only:
        val_cache.route = val_cache.route & (val_cache.program[:, 2] > 0)
        val_cache.rows = torch.where(val_cache.route)[0]
    return fit_cached_counter(train_cache, val_cache, max_epochs, deadline)


def fit_cached_counter(train_cache, val_cache, max_epochs, deadline, spatial_only=False):
    route = val_cache.route
    if spatial_only:
        route = route & (val_cache.program[:, 2] > 0)
    val_rows = torch.where(route)[0]
    counter = CountModel(train_cache.features.size(-1)).to(train_cache.program.device)
    optimizer = torch.optim.AdamW(counter.parameters(), lr=0.001, weight_decay=0.005)
    labels = val_cache.labels.cpu().numpy()
    auc = lambda logits: float(roc_auc_score(labels, logits.double().sigmoid().cpu().numpy()))
    base_auc = auc(val_cache.base)
    best_auc, best_epoch, best_weights = -1.0, 0, None
    history = []
    for epoch in range(1, max_epochs + 1):
        tick = perf_counter()
        counter.train()
        order = train_cache.rows[torch.randperm(len(train_cache.rows), device=train_cache.program.device)]
        if not len(order) or not len(val_rows):
            break
        for rows in order.split(COUNT_BATCH):
            mass = counter(train_cache, rows)
            program = train_cache.program[rows]
            prob = select_count(mass, program[:, 0], program[:, 1])
            losses = F.binary_cross_entropy(prob.clamp(1e-6, 1 - 1e-6), train_cache.labels[rows], reduction="none")
            weights = 1 + 2 * train_cache.route[rows].float()
            joint = (mass * train_cache.allowed[rows]).sum(1).clamp_min(1e-8)
            loss = (weights * losses).sum() / weights.sum()
            extra = train_cache.joint_rows[rows]
            loss = loss - 0.35 * (extra * joint.log()).sum() / extra.sum().clamp_min(1)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(counter.parameters(), 3.0, error_if_nonfinite=True)
            optimizer.step()
        specialized = counter_predictions(counter, val_cache, val_rows)
        score = auc(torch.where(route, combine(val_cache, specialized), val_cache.base))
        history.append(dict(epoch=epoch, auc=score, seconds=round(perf_counter() - tick, 2)))
        print("count specialist", history[-1], flush=True)
        if score > best_auc:
            best_auc, best_epoch = score, epoch
            best_weights = {key: value.detach().clone() for key, value in counter.state_dict().items()}
        if epoch - best_epoch >= 6 or perf_counter() + history[-1]["seconds"] >= deadline:
            break
    if best_weights:
        counter.load_state_dict(best_weights)
    active = best_auc > base_auc
    report = dict(history=history, best_epoch=best_epoch, use_specialist=active, base_logit_share=BASE_SHARE,
                  base_auc=base_auc, train_examples=len(train_cache.rows), val_numeric_rows=len(val_rows),
                  tighter_train_constraints=int(train_cache.joint_rows.sum()), conflicting_train_groups=train_cache.conflicts)
    return counter, val_cache, report


@torch.inference_mode()
def inspect_disagreements(out, base, counter, data, cache, scores, columns):
    rows = cache.rows
    if not len(rows):
        return []
    gap = scores[rows].sigmoid() - cache.base[rows].sigmoid()
    selected = []
    seen = set()
    for index in gap.abs().argsort(descending=True).cpu().tolist():
        row = int(rows[index])
        scene = int(cache.scene[row])
        if scene not in seen:
            selected.append(row)
            seen.add(scene)
        if len(selected) == 8:
            break
    rows = torch.tensor(selected, device=rows.device)
    inputs = data.inputs(rows)
    _, masks = base.scenes(*inputs[:4], False, return_masks=True)
    filename = "validation_slot_masks.npz"
    np.savez_compressed(out / filename, rows=rows.cpu().numpy(),
                        masks=masks[inputs[4]].reshape(len(rows), BINS-1, base.side, base.side).half().cpu().numpy())
    mass = counter(cache, rows).cpu().tolist()
    return [dict(row=row, mask_index=index, mask_file=filename, caption=data.frame.iloc[row][columns["caption"]],
                 label=int(data.y[row]), baseline=float(cache.base[row].sigmoid()), specialist=float(scores[row].sigmoid()),
                 executor_mass=cache.prior[row].cpu().tolist(), specialist_mass=mass[index])
            for index, row in enumerate(selected)]
