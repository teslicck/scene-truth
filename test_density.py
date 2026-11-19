from types import SimpleNamespace
import unittest

import numpy as np
import torch
from torch import nn

from counter import BINS, count_constraints
from density_counter import DensityCounter, count_groups
from grounder import select_count
from score_calibration import apply_scales, choose_scales
from semantics import encode
from train_011 import apply_route, ensemble


class Prior(nn.Module):
    def forward(self, cache, rows):
        return cache.prior[rows]


class DensityTests(unittest.TestCase):
    def test_one_constraint_per_set_and_conflicts_removed(self):
        programs = [encode(f"there are {expr} red objects") for expr in
                    ("exactly two", "at least two", "exactly two", "exactly two", "exactly two")]
        c = SimpleNamespace(program=torch.tensor(programs), scene=torch.tensor([0, 0, 0, 1, 1]),
                            rows=torch.arange(5), route=torch.ones(5, dtype=torch.bool), labels=torch.tensor([1, 1, 1, 0, 1]))
        c.allowed, _, _ = count_constraints(c)
        rows, allowed, numeric, conflicts = count_groups(c)
        self.assertEqual((rows.tolist(), numeric.tolist(), conflicts), ([0], [True], 1))
        self.assertEqual(torch.where(allowed[0])[0].tolist(), [2])

    def test_density_semantics_thresholds_and_gradients(self):
        text = ["exactly one red cube", "at least two red cubes",
                "exactly one red cube to the left of the blue sphere",
                "exactly one red cube to the right of the blue sphere"]
        n, side, width = len(text), 6, 8
        c = SimpleNamespace(program=torch.tensor([encode(t) for t in text]), scene=torch.zeros(n, dtype=torch.long),
                            tokens=torch.randn(1, side**2, width).half(), prior=torch.ones(n, BINS) / BINS,
                            features=torch.zeros(1, 1, 7), matches=torch.zeros(n, 1, 3))
        c.features[0, 0, :6] = torch.tensor([0.5, 0.5, 0.6, 0.15, 0.2, 0.03])
        model = DensityCounter(Prior(), width, side)
        rows = torch.arange(n)
        _, _, count = model.evidence(c, rows)
        torch.testing.assert_close(count[2:], torch.zeros(2))
        c.matches[:, 0, 1] = 1
        foot = model.xy[:, 1].expand(n, -1)
        gates = model.spatial_gate(c, rows, foot).reshape(n, side, side)
        torch.testing.assert_close(gates[2].flip((-1,)), gates[3])
        self.assertGreater(gates[2, :, 0].mean(), gates[2, :, -1].mean())
        mass = model(c, rows)
        torch.testing.assert_close(mass.sum(1), torch.ones(n))
        torch.testing.assert_close(mass[0], mass[1])
        prob = select_count(mass, c.program[:, 0], c.program[:, 1])
        self.assertLessEqual(float(prob[:2].detach().sum()), 1.000001)
        loss = -prob.clamp_min(1e-8).log().mean()
        loss.backward()
        grad = model.visual[0].weight.grad
        self.assertTrue(grad.isfinite().all() and grad.abs().sum() > 0)

    def test_pruned_routes_match_full_validation_inference(self):
        rng = np.random.default_rng(12)
        n = 10
        family = np.arange(n) % 4
        masks = [family == i for i in range(3)]
        views = [{**{head: rng.normal(size=n) for head in ("base", "legacy", "density", "grouped")},
                  "numeric": masks[1] | masks[2]} for _ in range(3)]
        crop = rng.normal(size=n)
        full, families = ensemble(views, masks, crop)
        for head in ("density", "grouped"):
            for mirror in (True, False):
                for plain, spatial in ((0, 0), (0.25, 0), (0, 0.5), (0.5, 0.25)):
                    route = dict(count_head=head, mirror_160=mirror, count_share_plain=plain, count_share_spatial=spatial)
                    kept = []
                    for index, v in enumerate(views):
                        partial = dict(base=v["base"], numeric=v["numeric"], legacy=np.where(masks[2], v["legacy"], v["base"]))
                        if plain or spatial:
                            partial[head] = np.where((masks[1] & bool(plain)) | (masks[2] & bool(spatial)), v[head], v["base"])
                        kept.append(None if index == 1 and not mirror else partial)
                    short, fam = ensemble(kept, masks, crop, route)
                    np.testing.assert_allclose(apply_route(short, fam, route), apply_route(full, families, route))

    def test_calibration_uses_positive_finite_scales(self):
        rng = np.random.default_rng(123)
        scenes = np.repeat(np.arange(50), 10)
        z = rng.normal(size=len(scenes))
        y = (rng.uniform(size=len(scenes)) < 1 / (1 + np.exp(-z))).astype(float)
        tags = np.where(np.arange(len(z)) % 2, "spatial", "count")
        scores = z * np.where(tags == "count", 4., 0.4)
        settings = choose_scales(scores, y, tags, scenes, 42)
        self.assertTrue(settings["enabled"])
        result = apply_scales(scores, tags, settings)
        for tag in np.unique(tags):
            np.testing.assert_array_equal(scores[tags == tag].argsort(), result[tags == tag].argsort())


if __name__ == "__main__":
    unittest.main()
