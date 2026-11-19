"""Regression checks for the 009 image hypotheses, mixture and symbolic semantics."""

import itertools
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from PIL import Image, ImageDraw
import torch

from semantics import CONCEPTS, encode
from vision import OBJECT_DIM
from world_model import WorldModel, best_worlds, pack_scenes
from world_regions import extract_worlds


class WorldTests(unittest.TestCase):
    def test_beam_matches_exhaustive_sum(self):
        energies = torch.tensor([[[0.2, 0.8], [-0.3, 0.4], [1.0, -torch.inf]]], requires_grad=True)
        options = torch.arange(1, 7).reshape(1, 3, 2, 1)
        scores, chosen = best_worlds(energies, options, 3)
        exhaustive = sorted(
            (
                sum(float(energies[0, g, a].detach()) for g, a in enumerate(combo)),
                sorted((2 * g + a + 1 for g, a in enumerate(combo)), reverse=True),
            )
            for combo in itertools.product(range(2), repeat=3)
        )
        torch.testing.assert_close(scores[0], torch.tensor([s for s, _ in exhaustive[-3:][::-1]]))
        self.assertEqual(chosen[0].tolist(), [ids for _, ids in exhaustive[-3:][::-1]])
        scores.sum().backward()
        self.assertTrue(torch.isfinite(energies.grad).all())

    def test_nine_families_and_shared_references(self):
        net = WorldModel(4)
        # Set explicit attributes for three objects and evaluate the executor in isolation.
        net.concepts = torch.nn.Identity()
        base = torch.zeros(3, len(CONCEPTS))
        for i, words in enumerate(("red cube", "blue sphere", "blue cube")):
            for word in words.split():
                base[i, CONCEPTS.index(word)] = 30
        geometry = torch.zeros(3, OBJECT_DIM)
        geometry[:, 0] = torch.tensor([0.1, 0.5, 0.9])
        depth = torch.tensor([0.9, 0.2, 0.3])
        sentences = [
            ("a red cube", 1),
            ("no blue sphere", 0),
            ("a red cube and a blue sphere", 1),
            ("a red cube and another red cube", 0),
            ("exactly two blue objects", 1),
            ("more blue objects than cubes", 0),
            ("the leftmost object is red", 1),
            ("a sphere to the right of the red cube", 1),
            ("exactly two blue objects behind the red cube", 1),
            ("no blue object in front of the red cube", 1),
        ]
        programs = torch.tensor([encode(q) for q, _ in sentences])
        self.assertTrue((programs[:, 0] != 0).all())
        n = len(sentences)
        pred, _ = net.execute(
            geometry.expand(n, -1, -1),
            base.expand(n, -1, -1),
            torch.ones(n, 3, dtype=torch.bool),
            programs,
            torch.ones(n, 3, dtype=torch.double),
            depth_order=depth.expand(n, -1),
            return_probability=True,
        )
        self.assertEqual((pred > 0.5).long().tolist(), [y for _, y in sentences])

    def test_empty_and_ambiguous_scenes(self):
        torch.manual_seed(3)
        with TemporaryDirectory() as directory:
            path = Path(directory) / "scene.png"
            image = Image.new("RGB", (96, 72), "white")
            image.save(path)
            empty = extract_worlds(path, [])
            draw = ImageDraw.Draw(image)
            draw.ellipse((15, 18, 45, 50), fill="red")
            draw.ellipse((44, 18, 74, 50), fill="red")
            image.save(path)
            scene = extract_worlds(path, [(34, 30, 32, 30), (34, 60, 32, 30)])
        self.assertTrue(any(len(g) > 1 for g in scene.groups))
        self.assertEqual(len(empty.patches), 0)
        net = WorldModel(4).eval()
        q = torch.tensor([encode("exactly two objects")])
        words = torch.tensor([[1]])

        def run(scenes, lookup):
            return net(
                pack_scenes(scenes, "cpu"),
                torch.tensor(lookup),
                q.expand(len(lookup), -1),
                words.expand(len(lookup), -1),
            )

        mixed, conditional, w, mass, recon, _ = run([empty, scene], [0, 1])
        alone = run([scene], [0])[0]
        torch.testing.assert_close(mixed[1:], alone, atol=1e-6, rtol=1e-5)
        torch.testing.assert_close(mixed, (conditional * w).sum(1))
        torch.testing.assert_close(mass.sum(1), torch.ones(2, dtype=torch.double))
        self.assertLess(mixed[0].item(), 1e-9)
        (mixed[1] + recon).backward()
        self.assertGreater(net.option_score[-1].weight.grad.norm().item(), 0)
        self.assertTrue(all(torch.isfinite(p.grad).all() for p in net.parameters() if p.grad is not None))


if __name__ == "__main__":
    unittest.main()
