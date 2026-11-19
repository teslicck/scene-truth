from collections import Counter, defaultdict
from functools import lru_cache
from pathlib import Path
import re

import numpy as np
import torch
from torch.nn.utils.rnn import pad_sequence

from semantics import clean, encode, structure
from augment import mirror_caption
from slots import cache_features
from vision import GRID, SIZE, extract


def find_root():
    roots = [
        p.parent for p in Path("/kaggle/input").rglob("train.csv") if (p.parent / "test.csv").is_file()
    ]
    if len(roots) != 1:
        raise ValueError(f"Expected one competition directory, found {roots}. Set SCENE_DATA_ROOT.")
    return roots[0]


def schema(frame):
    aliases = {
        "image": ["image_path", "image_filename", "image", "image_id", "filename"],
        "caption": ["caption", "text", "statement"],
        "type": ["statement_type", "type", "category", "caption_type"],
        "label": ["label", "target"],
    }
    result = {}
    for field, names in aliases.items():
        result[field] = next((name for name in names if name in frame), None)
        if result[field] is None:
            raise ValueError(f"Missing {field}, available columns: {list(frame)}")
    return result


class ImageFiles:
    def __init__(self, root):
        self.root = root
        self.exact, self.number = defaultdict(list), defaultdict(list)
        for p in root.rglob("*"):
            if p.suffix.lower() in (".png", ".jpg", ".jpeg", ".webp"):
                self.exact[p.stem].append(p)
                match = re.search(r"(\d+)$", p.stem)
                if match:
                    self.number[str(int(match[1]))].append(p)

    @lru_cache(maxsize=None)
    def locate(self, value, split):
        direct = self.root / value
        if direct.is_file():
            return direct
        stem = Path(value).stem
        found = self.exact.get(stem) or self.number.get(stem, [])
        if len(found) > 1:
            keys = {"val", "validation"} if split == "val" else {split}
            found = [
                p
                for p in found
                if any(s in keys for s in p.parts) or any(s in p.stem.lower() for s in keys)
            ]
        if len(found) != 1:
            raise ValueError(f"Cannot uniquely resolve {value!r} in {split}: {len(found)} candidates")
        return found[0]


def training_vocabulary(texts):
    return {w: i + 2 for i, w in enumerate(sorted({w for s in texts for w in clean(s).split()}))}


class Split:
    def __init__(self, frame, name, columns, files, vocab, types, device, encoder, mirror_eval=False):
        captions = frame[columns["caption"]]
        if captions.isna().any() or frame[columns["image"]].isna().any():
            raise ValueError(f"Missing image or caption in {name}")
        self.frame = frame
        paths = [files.locate(str(v), "train" if name == "dev" else name) for v in frame[columns["image"]]]
        self.paths = list(dict.fromkeys(paths))
        if name == "val":
            order = np.random.default_rng(174).permutation(len(self.paths))
            derangement = np.empty_like(order)
            derangement[order] = np.roll(order, 1)
            self.swapped_scenes = torch.as_tensor(derangement, device=device)
        index = {p: i for i, p in enumerate(self.paths)}
        self.scenes = torch.tensor([index[p] for p in paths], device=device)
        # Cache one fixed-size representation per distinct file, including for repeated captions.
        first_obj, first_grid = extract(self.paths[0])
        objs = np.empty((len(self.paths), *first_obj.shape), np.float32)
        grids = np.empty((len(self.paths), *first_grid.shape), np.float32)
        objs[0], grids[0] = first_obj, first_grid
        for i in range(1, len(self.paths)):
            objs[i], grids[i] = extract(self.paths[i])
            if i % 1000 == 0:
                print(f"{name}: extracted {i}/{len(self.paths)} images", flush=True)
        self.regions_per_scene = (objs[:, :, 5] > 0).sum(1)
        self.objects, self.grid = torch.from_numpy(objs), torch.from_numpy(grids)
        cache_bytes = objs.nbytes + grids.nbytes
        if device.type == "cuda" and cache_bytes < torch.cuda.mem_get_info()[0] * 0.3:
            self.objects, self.grid = self.objects.to(device), self.grid.to(device)
        self.name = name
        self.banks = []
        self.load_resolution(encoder, device, SIZE)
        def tokenize(texts):
            return pad_sequence([torch.tensor([vocab.get(w, 1) for w in clean(s).split()] or [1])
                                 for s in texts], batch_first=True).to(device)
        self.tokens = tokenize(captions)
        type_values = frame[columns["type"]] if columns["type"] in frame else [None] * len(frame)
        self.types = torch.tensor([types.get(v, 0) for v in type_values], device=device)
        self.program = torch.tensor([encode(s) for s in captions], device=device)
        if name == "train" or mirror_eval:
            mirrored = [mirror_caption(text) for text in captions]
            self.mirror_tokens = tokenize(mirrored)
            self.mirror_program = torch.tensor([encode(text) for text in mirrored], device=device)
        self.covered = (self.program[:, 0] != 0).cpu().numpy()
        self.y = None
        groups = [[] for _ in self.paths]
        for row, path in enumerate(paths):
            groups[index[path]].append(row)
        self.groups = groups
        if name != "test":
            labels = frame[columns["label"]].to_numpy(dtype=np.float32)
            if set(np.unique(labels)) != {0, 1}:
                raise ValueError(f"Expected binary labels in {name}")
            self.y = torch.as_tensor(labels, device=device)
            pair_labels = defaultdict(set)
            for path, text, label in zip(paths, captions, labels):
                pair_labels[(path, clean(text))].add(int(label))
            self.duplicate_pairs = len(labels) - len(pair_labels)
            self.contradictory_pairs = sum(len(values) > 1 for values in pair_labels.values())
        print(
            f"{name}: {len(frame)} rows / {len(self.paths)} images; grammar {self.covered.mean():.1%}",
            flush=True,
        )

    def load_resolution(self, encoder, device, image_size):
        self.banks.clear()
        for mirror in ([False, True] if self.name == "train" else [False]):
            self.banks.append(cache_features(self.paths, encoder, device, self.name, mirror, image_size))

    def load_mirrored_view(self, encoder, device, image_size):
        # Evaluation consumes one view at a time, including on the larger test split.
        self.banks.clear()
        self.banks.extend([None, cache_features(self.paths, encoder, device, self.name, True, image_size)])

    def batches(self, scenes_per_batch, rng=None):
        order = range(len(self.groups)) if rng is None else rng.permutation(len(self.groups))
        for start in range(0, len(order), scenes_per_batch):
            ids = [row for scene in order[start : start + scenes_per_batch] for row in self.groups[scene]]
            yield torch.as_tensor(ids, device=self.scenes.device)

    def inputs(self, indices, swap=False, mirror=False):
        scene = self.scenes[indices]
        if swap:
            scene = self.swapped_scenes[scene]
        unique, lookup = torch.unique(scene, return_inverse=True)
        source = unique.to(self.objects.device)
        shallow, deep, pixels = self.banks[int(mirror)]
        feature_source = unique.cpu()
        objects = self.objects[source].to(scene.device)
        grid = self.grid[source].to(scene.device)
        if mirror:
            objects[..., 0] = torch.where(objects[..., 5] > 0, 1 - objects[..., 0], 0)
            thumbs = objects[..., -128:].reshape(*objects.shape[:2], 2, 8, 8)
            objects[..., -128:] = thumbs.flip((-1,)).flatten(2)
            grid = grid.reshape(len(unique), GRID, GRID, -1).flip((2,)).flatten(1, 2)
            grid[..., 0] = 1 - grid[..., 0]
        return (
            objects, grid,
            (shallow[feature_source].to(scene.device), deep[feature_source].to(scene.device)),
            pixels[feature_source].to(scene.device),
            lookup,
            (self.mirror_tokens if mirror else self.tokens)[indices],
            self.types[indices],
            (self.mirror_program if mirror else self.program)[indices],
        )

    def summary(self, columns, include_patterns=False):
        result = dict(
            rows=len(self.frame),
            unique_images=len(self.paths),
            repeated_image_caption_rows=self.duplicate_pairs,
            conflicting_image_caption_pairs=self.contradictory_pairs,
            regions_median=float(np.median(self.regions_per_scene)),
            empty_scene_fraction=float(np.mean(self.regions_per_scene == 0)),
            region_cap_fraction=float(np.mean(self.regions_per_scene == self.objects.shape[1])),
            grammar_coverage=float(self.covered.mean()),
        )
        if include_patterns:
            counts = Counter(structure(s) for s in self.frame.loc[~self.covered, columns["caption"]])
            result["frequent_unparsed_train_patterns"] = {
                s: n for s, n in counts.most_common(15) if n >= 3
            }
        return result
