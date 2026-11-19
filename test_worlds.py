"""Regression checks for the 009 image hypotheses, mixture and symbolic semantics."""

import itertools
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np
from PIL import Image, ImageDraw
import torch

from clip_candidates import attribute_prompts
from semantics import CONCEPTS, encode
from vision import OBJECT_DIM
from world_model import WorldModel, best_worlds, pack_scenes
from world_regions import extract_worlds


class WorldTests(unittest.TestCase):
    def test_clip_candidate_alignment_and_mirror(self):
        concepts, prompts = attribute_prompts({"red", "blocks", "metallic", "other"})
        self.assertEqual(concepts, ["red", "cube", "metal"])
        self.assertEqual(len(set(prompts)), 3)
        with TemporaryDirectory() as directory:
            path = Path(directory) / "crop.png"
            image = Image.new("RGB", (72, 64), "white")
            image.save(path)
            empty = extract_worlds(path, [])
            ImageDraw.Draw(image).rectangle((14, 17, 45, 40), fill="red")
            image.save(path)
            scene = extract_worlds(path, [])
        dim = 8
        rng = np.random.default_rng(42)
        bank = rng.normal(size=(2, len(scene.patches), dim)).astype(np.float16)
        packed = pack_scenes([empty, scene], "cpu", [bank[:, :0], bank])
        self.assertTrue((packed[-1][:, 0] == 0).all())
        torch.testing.assert_close(packed[-1][:, 1:], torch.from_numpy(bank))
        # Check that the actual adapter sees the orientation chosen by the augmentation.
        model = WorldModel(4, clip_dim=dim)
        seen = []
        hook = model.clip_adapter.register_forward_pre_hook(lambda module, inputs: seen.append(inputs[0]))
        try:
            for mirror in (False, True):
                pred = model(packed, torch.tensor([1]), torch.tensor([encode("a red cube")]),
                             torch.tensor([[1]]), mirror=mirror)[0]
                torch.testing.assert_close(seen[-1], packed[-1][int(mirror)].float())
                pred.sum().backward()
                self.assertGreater(model.clip_adapter[1].weight.grad.norm().item(), 0)
        finally:
            hook.remove()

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
