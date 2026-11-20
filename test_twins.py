"""Invariants for twin discovery, count evidence, ROI geometry and experiment selection."""

import unittest

import numpy as np
import pandas as pd
import torch
from torch import nn

from scene_data import training_vocabulary
from semantics import encode, parse, structure
from train_012 import Rows, choose_alpha, paraphrases, split_scenes
from twin_model import TwinDiscriminator, pair_loss, pool_regions
from twin_pairs import TwinMatcher, gold_partners


COLS = dict(image="image", caption="caption", type="category", label="label")


def pairs():
    return pd.DataFrame([(f"s{i}", "one", "counting", str(j), caption, "p", j % 2)
                         for i in range(3) for j, caption in enumerate(("exactly two red cubes", "exactly one red cube"))],
                        columns=["image", "level", "category", "id", "caption", "pair_id", "label"])


class TwinTests(unittest.TestCase):
    def test_inference_ignores_privileged_fields_and_ambiguous_edits(self):
        train = pairs()
        matcher = TwinMatcher.fit(train.iloc[:4], COLS)
        frame = train.iloc[4:].drop(columns=["pair_id", "label"]).iloc[::-1]
        np.testing.assert_array_equal(matcher.predict(frame, COLS), [1, 0])
        np.testing.assert_array_equal(matcher.predict(frame.assign(id="same", label=1, pair_id="bad"), COLS), [1, 0])
        repeated = pd.concat([frame, frame.iloc[:1]], ignore_index=True)
        np.testing.assert_array_equal(matcher.predict(repeated, COLS), [-1, -1, -1])
        np.testing.assert_array_equal(TwinMatcher.fit(train.iloc[:2], COLS).predict(frame, COLS), [-1, -1])
        np.testing.assert_array_equal(gold_partners(train, COLS), [1, 0, 3, 2, 5, 4])

    def test_count_margin_and_singleton_under_permutation(self):
        torch.manual_seed(42)
        model = TwinDiscriminator(12, nn.Identity()).eval()
        maps = [torch.randn(1, c, h, w) for c, h, w in [(96, 12, 16), (192, 6, 8), (384, 3, 4)]]
        texts = ["exactly two red cubes", "exactly one red cube", "a red sphere left of a cube",
                 "a red sphere right of a cube", "strange purple objects"]
        prog = torch.tensor([encode(t) for t in texts])
        tokens = torch.tensor([[1, 2], [5, 6], [1, 0], [3, 0], [9, 8]])
        twin = torch.tensor([1, 0, 3, 2, 4])
        lookup = torch.zeros(5, dtype=torch.long)
        with torch.no_grad():
            single, score, mass = model(maps, lookup, prog, tokens, twin)
            torch.testing.assert_close(mass[0], mass[1])
            torch.testing.assert_close(score[0], mass[0, 2].log() - mass[0, 1].log())
            torch.testing.assert_close(score[:4], -score[twin][:4])
            torch.testing.assert_close(score[4], single[4])
            order = torch.tensor([4, 1, 3, 0, 2])
            reverse = torch.argsort(order)
            other = reverse[twin[order]]
            _, new, _ = model(maps, lookup, prog[order], tokens[order], other)
            torch.testing.assert_close(new, score[order])

    def test_scene_split_rank_loss_and_alpha_tie(self):
        paths = np.repeat(np.arange(25), 4)
        folds = split_scenes(paths, np.random.default_rng(42))
        self.assertEqual(set(folds), {"fit", "epoch", "mix", "outer"})
        for path in np.unique(paths):
            self.assertEqual(len(set(folds[paths == path])), 1)
        alpha, _ = choose_alpha(np.array([0, 1]), np.tile(np.array([[-1.], [1.]]), (1, 4)))
        self.assertEqual(alpha, 0)
        logits = torch.tensor([-2., 2., 3., -3., 11.])
        labels = torch.tensor([0, 1, 1, 0, 1])
        m = torch.tensor([2., 3.])
        expected = torch.nn.functional.softplus(-m).mean() + .2 * torch.nn.functional.softplus(-m[:, None] - m).mean()
        torch.testing.assert_close(pair_loss(logits, torch.tensor([1, 0, 3, 2, 4]), labels, .2), expected)

    def test_normalized_roi_keeps_scene_and_axis_order(self):
        maps = torch.arange(12.).view(1, 1, 1, 12).expand(2, 1, 8, 12)
        a, b = pool_regions(maps, [[], [(0., 0., .5, 1.), (.5, 0., 1., 1.)]])
        self.assertEqual(tuple(a.shape), (0, 4))
        self.assertGreater(b[1].min(), b[0].max())
        self.assertGreater(b[0, 1], b[0, 0])
        torch.testing.assert_close(b[:, 0], b[:, 2])

    def test_probe_is_unseen_and_semantically_equivalent(self):
        texts = ["there is a red cube", "there are more red objects than blue objects", "unusual wording"]
        seen = {structure(t) for t in texts}
        alt, changed = paraphrases(texts, seen)
        np.testing.assert_array_equal(changed, [True, True, False])
        for a, b in zip(texts[:2], alt[:2]):
            self.assertEqual(parse(a), parse(b))
            self.assertNotIn(structure(b), seen)

    def test_rows_keep_local_partners_with_nonconsecutive_global_indices(self):
        frame = pairs().sample(frac=1, random_state=4).reset_index(drop=True)
        matcher = TwinMatcher.fit(frame, COLS)
        data = Rows(frame, frame.image, COLS, training_vocabulary(frame.caption), matcher, "cpu", training=True)
        for _, rows, _, local in data.batches(2, np.random.default_rng(3)):
            np.testing.assert_array_equal(rows[local.numpy()], data.other[rows])


if __name__ == "__main__":
    unittest.main()
