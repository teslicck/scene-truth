"""Learned grounding on object candidates plus a dense, caption-conditioned fallback."""

import math
import torch
from torch import nn
from torch.nn import functional as F

from semantics import CONCEPTS, GROUPS, OPS
from vision import COLORS, GEOMETRY_DIM, GRID_DIM, OBJECT_DIM


def distribution(weights):
    """Poisson-binomial count probabilities from independent candidate probabilities."""
    mass = torch.ones_like(weights[:, :1])
    for p in weights.unbind(1):
        p = p[:, None]
        mass = F.pad(mass * (1 - p), (0, 1)) + F.pad(mass * p, (1, 0))
    return mass


def select_count(mass, kind, k):
    values = torch.arange(mass.size(1), device=mass.device)
    accept = values == k[:, None]
    accept = torch.where(kind[:, None] == OPS.index("ge"), values >= k[:, None], accept)
    accept = torch.where(kind[:, None] == OPS.index("le"), values <= k[:, None], accept)
    accept = torch.where(kind[:, None] == OPS.index("exists"), values > 0, accept)
    return (mass * accept).sum(1)


def difference_probability(first_only, second_only, kind):
    mass = torch.ones_like(first_only[:, :1])
    for a, b in zip(first_only.unbind(1), second_only.unbind(1)):
        a, b = a[:, None], b[:, None]
        mass = F.pad(mass * b, (0, 2)) + F.pad(mass * (1 - a - b), (1, 1)) + F.pad(mass * a, (2, 0))
    mid = first_only.size(1)
    return torch.where(
        kind == OPS.index("more"),
        mass[:, mid + 1 :].sum(1),
        torch.where(kind == OPS.index("fewer"), mass[:, :mid].sum(1), mass[:, mid]),
    )


def distinct_binding_probability(first, second, both):
    empty = torch.ones_like(first[:, 0])
    only_first, only_second, single_both, success = (torch.zeros_like(empty) for _ in range(4))
    for match_first, match_second, match_both in zip(first.unbind(1), second.unbind(1), both.unbind(1)):
        miss = (1 - match_first - match_second + match_both).clamp_min(0)
        success = (
            success + only_first * match_second + only_second * match_first + single_both * (1 - miss)
        )
        only_first = only_first * (1 - match_second) + empty * (match_first - match_both)
        only_second = only_second * (1 - match_first) + empty * (match_second - match_both)
        single_both = single_both * miss + empty * match_both
        empty = empty * miss
    return success


class ProgramExecutor(nn.Module):
    def membership(self, probabilities, attrs):
        # Alternative values within the same attribute group are mutually exclusive.
        score = torch.ones_like(probabilities[:, :, 0])
        for probs, chosen in zip(
            probabilities.split(self.group_sizes, -1), attrs.split(self.group_sizes, -1)
        ):
            factor = (probs * chosen[:, None]).sum(-1)
            score = score * torch.where(chosen.sum(1, keepdim=True) == 0, 1.0, factor)
        return score

    def execute(self, raw, features, valid, program, existence=None, count_details=False,
                depth_order=None, return_probability=False):
        op, k, rel, pos = program[:, :4].unbind(1)
        a, b = program[:, 5:].float().chunk(2, 1)
        raw_logits = self.concepts(features)
        prior = raw[:, :, GEOMETRY_DIM : GEOMETRY_DIM + len(COLORS)]
        logits = raw_logits + F.pad(2 * prior, (0, len(CONCEPTS) - len(COLORS)))
        probs = torch.cat([p.softmax(-1) for p in logits.split(self.group_sizes, -1)], -1)
        exists = (self.present(features).squeeze(-1).sigmoid() if existence is None else existence) * valid
        match_a, match_b = self.membership(probs, a), self.membership(probs, b)
        first, second = exists * match_a, exists * match_b
        loc = raw[:, :, :6]
        x, y, foot = loc[:, :, 0], loc[:, :, 1], loc[:, :, 2]
        loc_a, loc_b = loc[:, :, None, :], loc[:, None, :, :]
        delta = loc_a - loc_b
        dx, dy, depth = -24 * delta[:, :, :, 0], -24 * delta[:, :, :, 1], 24 * delta[:, :, :, 2]
        if depth_order is None:
            correction = self.pair_adjust(torch.cat([delta, (loc_a + loc_b) * 0.5], -1))
            cx, cy, cz = ((correction - correction.transpose(1, 2)) * 0.5).unbind(-1)
        else:
            cx = cy = cz = 0
            depth = 24 * (depth_order[:, :, None] - depth_order[:, None, :])
        directions = torch.stack([dx + cx, -dx - cx, depth + cz, -depth - cz, dy + cy, -dy - cy], -1)
        which = (rel - 1).clamp_min(0)[:, None, None, None].expand(-1, first.size(1), first.size(1), 1)
        pair = directions.gather(-1, which).squeeze(-1).sigmoid()
        distinct = ~torch.eye(first.size(1), dtype=torch.bool, device=raw.device)
        qualifying = 1 - (1 - pair * distinct * second[:, None, :]).prod(-1)
        selected = torch.where(rel[:, None] > 0, first * qualifying, first)
        position = torch.stack([0.5 - x, x - 0.5, foot - 0.5, 0.5 - foot, 0.5 - y, y - 0.5], -1)
        which = (pos - 1).clamp(0, 5)[:, None, None].expand(-1, first.size(1), 1)
        inside = (24 * position.gather(-1, which).squeeze(-1)).sigmoid()
        extreme_index = (pos - 7).clamp(0, 3)
        opposite = torch.tensor([1, 0, 5, 4], device=raw.device)[extreme_index]
        order = directions.gather(
            -1, opposite[:, None, None, None].expand(-1, first.size(1), first.size(1), 1)
        ).squeeze(-1)
        extreme = (1 - order.sigmoid() * distinct * exists[:, None, :]).prod(-1)
        inside = torch.where(pos[:, None] >= 7, extreme, inside)
        selected = torch.where(pos[:, None] > 0, selected * inside, selected)
        mass = distribution(selected)
        # For a definite reference, all counted targets share one uncertain anchor.
        # Marginalize after counting, so an uncertain anchor cannot become several objects.
        ix = torch.where((program[:, 4] != 0) & (rel > 0))[0]
        if ix.numel():
            slots = first.size(1)
            per_anchor = ((pair[ix] * distinct) * first[ix, :, None]).transpose(1, 2).reshape(-1, slots)
            conditional = distribution(per_anchor).reshape(-1, slots, slots + 1)
            weights = second[ix]
            no_anchor = (1 - weights).prod(1)
            zero_mass = F.pad(torch.ones_like(no_anchor[:, None]), (0, slots))
            conditioned = (conditional * weights[:, :, None]).sum(1) / weights.sum(1, keepdim=True).clamp_min(1e-8)
            mass = mass.index_copy(0, ix, (1 - no_anchor[:, None]) * conditioned + no_anchor[:, None] * zero_mass)
        if count_details:
            return mass, torch.stack((first, second, selected), -1)
        answer = select_count(mass, op, k)
        # Two intersecting descriptions can select the same object on both sides.
        union = torch.maximum(a, b)
        incompatible = torch.stack([part.sum(-1) > 1 for part in union.split(self.group_sizes, -1)]).any(
            0
        )
        both = torch.minimum(torch.minimum(first, second), exists * self.membership(probs, union))
        both = both.masked_fill(incompatible[:, None], 0)
        comparison_rows = torch.where((op >= OPS.index("more")) & (op <= OPS.index("equal")))[0]
        if comparison_rows.numel():
            joint = both[comparison_rows]
            comparison = difference_probability(
                first[comparison_rows] - joint, second[comparison_rows] - joint, op[comparison_rows]
            )
            answer = answer.index_copy(0, comparison_rows, comparison)
        binding_rows = torch.where(op == OPS.index("binding"))[0]
        if binding_rows.numel():
            binding = distinct_binding_probability(first[binding_rows], second[binding_rows], both[binding_rows])
            answer = answer.index_copy(0, binding_rows, binding)
        if return_probability:
            return answer, mass
        evidence = []
        for weights in (first, second):
            total = weights.sum(1)
            evidence.extend(
                [
                    total.log1p(),
                    weights.amax(1),
                    (weights * x).sum(1) / (total + 0.01),
                    (weights * y).sum(1) / (total + 0.01),
                ]
            )
        evidence.extend(
            [
                selected.sum(1).log1p(),
                selected.amax(1),
                first.sum(1) - second.sum(1),
                k.float().clamp(-1, 20) / 4,
                (selected.sum(1) - k).clamp(-20, 20) / 4,
            ]
        )
        return torch.logit(answer.clamp(1e-5, 1 - 1e-5)), torch.stack(evidence, 1)


class Grounder(ProgramExecutor):
    def __init__(self, vocab_size, types, width=80):
        super().__init__()
        self.obj = nn.Sequential(
            nn.Linear(OBJECT_DIM, width),
            nn.LayerNorm(width),
            nn.GELU(),
            nn.Linear(width, width),
            nn.GELU(),
        )
        self.concepts = nn.Linear(width, len(CONCEPTS))
        self.present = nn.Linear(width, 1)
        nn.init.constant_(self.present.bias, 2.0)
        self.pair_adjust = nn.Sequential(nn.Linear(12, 32), nn.GELU(), nn.Linear(32, 3))
        nn.init.zeros_(self.pair_adjust[-1].weight)
        nn.init.zeros_(self.pair_adjust[-1].bias)
        self.grid = nn.Sequential(
            nn.Linear(GRID_DIM, width), nn.LayerNorm(width), nn.GELU(), nn.Linear(width, width)
        )
        self.embed = nn.Embedding(vocab_size, 64, padding_idx=0)
        self.text = nn.GRU(64, width // 2, batch_first=True, bidirectional=True)
        self.operation_embed = nn.Embedding(len(OPS), 16)
        self.question = nn.Sequential(nn.Linear(width * 2 + 16, width), nn.LayerNorm(width), nn.GELU())
        self.read = nn.Linear(width, width * 2)
        self.refine = nn.Linear(width * 2, width)
        self.answer = nn.Sequential(
            nn.Linear(width * 4 + 17, width * 2),
            nn.LayerNorm(width * 2),
            nn.GELU(),
            nn.Dropout(0.12),
            nn.Linear(width * 2, 1),
        )
        self.logic_weight = nn.Linear(width + 13, 1)
        nn.init.zeros_(self.logic_weight.weight)
        nn.init.zeros_(self.logic_weight.bias)
        self.group_sizes = [len(g.split()) for g in GROUPS]

    @staticmethod
    def attend(keys, query, valid):
        scores = (keys * query[:, None]).sum(-1) / math.sqrt(keys.size(-1))
        weights = scores.masked_fill(~valid, -1e4).softmax(-1) * valid
        context = (weights[:, :, None] * keys).sum(1)
        counts = (scores.sigmoid() * valid).sum(1, keepdim=True).log1p()
        return context, counts

    def forward(self, objects, grid, tokens, types, program):
        valid = objects[:, :, 5] > 0
        return self.score(objects, self.obj(objects), valid, self.grid(grid), tokens, types, program)

    def score(self, objects, features, valid, image_grid, tokens, types, program, existence=None):
        words = tokens != 0
        lengths = words.sum(1)
        packed = nn.utils.rnn.pack_padded_sequence(
            self.embed(tokens), lengths.cpu(), batch_first=True, enforce_sorted=False
        )
        encoded, _ = self.text(packed)
        encoded, _ = nn.utils.rnn.pad_packed_sequence(
            encoded, batch_first=True, total_length=tokens.size(1)
        )
        pooled = torch.cat(
            [
                (encoded * words[:, :, None]).sum(1) / words.sum(1, keepdim=True),
                encoded.masked_fill(~words[:, :, None], -1e4).amax(1),
                self.operation_embed(program[:, 0]),
            ],
            1,
        )
        q = self.question(pooled)
        a, b = self.read(q).chunk(2, 1)
        reference, nref = self.attend(features, a, valid)
        target, nobj = self.attend(features, b + self.refine(torch.cat([q, reference], 1)), valid)
        all_grid = torch.ones_like(image_grid[:, :, 0], dtype=torch.bool)
        dense, ngrid = self.attend(image_grid, b, all_grid)
        logic, evidence = self.execute(objects, features, valid, program, existence)
        direct = self.answer(
            torch.cat(
                [
                    q,
                    reference,
                    target,
                    dense,
                    nref,
                    nobj,
                    ngrid,
                    evidence,
                    valid.sum(1, keepdim=True).log1p(),
                ],
                1,
            )
        ).squeeze(1)

        # On covered grammar, retain a learned correction for missed or fragmented objects.
        trust = self.logic_weight(torch.cat([q, evidence], 1)).squeeze(1).sigmoid()
        fused = direct + trust * logic * ((program[:, 0] != 0) & valid.any(1))
        return fused, logic, direct
