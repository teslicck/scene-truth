import ast
import json
from pathlib import Path
import unittest

import torch

from scene_truth.grounder import distribution
from scene_truth.semantics import OPS, encode, mirror_caption


ROOT = Path(__file__).resolve().parents[1]


class SceneTruthTests(unittest.TestCase):
    def test_exact_count(self):
        program = encode("there are exactly two small cubes")
        self.assertEqual(program[:2], (OPS.index("exact"), 2))

    def test_horizontal_flip(self):
        self.assertEqual(mirror_caption("a red cube left of a sphere"),
                         "a red cube right of a sphere")

    def test_count_distribution(self):
        actual = distribution(torch.tensor([[0.9, 0.8]]))
        torch.testing.assert_close(actual, torch.tensor([[0.02, 0.26, 0.72]]))

    def test_notebook_and_package_definitions_agree(self):
        def definitions(source):
            return {node.name: ast.dump(node) for node in ast.parse(source).body
                    if isinstance(node, (ast.ClassDef, ast.FunctionDef))}

        notebook = json.loads((ROOT / "notebooks/final_011.ipynb").read_bytes())
        expected = {}
        for cell in notebook["cells"]:
            if cell["cell_type"] == "code":
                expected.update(definitions("".join(cell["source"])))
        actual = {}
        for path in (ROOT / "src/scene_truth").glob("*.py"):
            actual.update(definitions(path.read_text(encoding="utf8")))
        self.assertEqual(actual.keys(), expected.keys())
        for name in expected:
            with self.subTest(name=name):
                self.assertEqual(actual[name], expected[name])
