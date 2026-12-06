from collections import defaultdict
from functools import lru_cache
from pathlib import Path
import re
import numpy as np
from PIL import Image
from scipy import ndimage
import torch
from torch import nn
from torch.nn.utils.rnn import pad_sequence
from .config import INPUT
from .semantics import clean, encode, mirror_caption
from .vision import GRID, HUE_BINS, MAX_OBJECTS, OBJECT_DIM, SIZE, describe, extract
from .grounder import Grounder
from .slots import cache_features


# Подготовка сцен и фрагментов для ветви binding
def find_root():
    roots = [
        p.parent for p in INPUT.rglob("train.csv") if (p.parent / "test.csv").is_file()
    ]
    if len(roots) != 1:
        raise ValueError(f"Expected one competition directory, found {roots}. Set DATA_ROOT.")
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

    def inputs(self, indices, mirror=False):
        scene = self.scenes[indices]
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


IMAGE_SIDE = 256
PATCH_SIDE = 32


def extract_patches(path):
    with Image.open(path) as source:
        image = source.convert("RGB").resize((IMAGE_SIDE, IMAGE_SIDE), Image.Resampling.BILINEAR)
    rgb = np.asarray(image, dtype=np.float32) / 255
    hsv_bytes = np.asarray(image.convert("HSV"))
    hsv = hsv_bytes.astype(np.float32) / 255
    border = np.concatenate((rgb[:, :8], rgb[:, -8:]), axis=1)
    bg = ndimage.median_filter(np.median(border, axis=1), size=(11, 1))
    contrast = np.abs(rgb - bg[:, None]).max(-1)
    foreground = contrast > 0.10
    hue = np.where(hsv[..., 1] > 0.22, 1 + HUE_BINS[hsv_bytes[..., 0]], 0)
    regions = []
    for color in np.unique(hue[foreground]):
        pixels = foreground & (hue == color)
        # Erode thin bridges between touching shapes, then restore their visible silhouette.
        cores = ndimage.binary_opening(pixels, iterations=2)
        labels, count = ndimage.label(cores, structure=np.ones((3, 3)))
        if count == 0:
            continue
        distance, nearest = ndimage.distance_transform_edt(~cores, return_indices=True)
        labels = np.where(pixels & (distance <= 5), labels[tuple(nearest)], 0)
        for index, box in enumerate(ndimage.find_objects(labels), start=1):
            if box is None:
                continue
            mask = labels[box] == index
            area = int(mask.sum())
            if 30 <= area <= 0.55 * IMAGE_SIDE**2 and min(mask.shape) >= 4:
                regions.append((area, box, mask))
    objects = np.zeros((MAX_OBJECTS, OBJECT_DIM), np.float32)
    patches = np.zeros((MAX_OBJECTS, 4, PATCH_SIDE, PATCH_SIDE), np.uint8)
    for slot, (_, box, mask) in enumerate(sorted(regions, key=lambda region: -region[0])[:MAX_OBJECTS]):
        top, left = box[0].start, box[1].start
        height, width = mask.shape
        objects[slot] = describe(rgb, hsv, mask, left, top)
        # Square, padded RGB context and a separate silhouette retain aspect ratio.
        side = max(8, int(np.ceil(1.25 * max(width, height))))
        x0, y0 = left - (side - width) // 2, top - (side - height) // 2
        crop = image.crop((x0, y0, x0 + side, y0 + side)).resize((PATCH_SIDE, PATCH_SIDE), Image.Resampling.BILINEAR)
        canvas = np.zeros((side, side), np.uint8)
        canvas[top-y0:top-y0+height, left-x0:left-x0+width] = mask * 255
        patches[slot, :3] = np.asarray(crop).transpose(2, 0, 1)
        patches[slot, 3] = np.asarray(Image.fromarray(canvas).resize((PATCH_SIDE, PATCH_SIDE), Image.Resampling.BOX))
    return objects, patches


class PatchView:
    def __init__(self, data, scene_ids=None):
        self.data = data
        self.frame, self.y, self.scenes, self.types = data.frame, data.y, data.scenes, data.types
        self.batches = data.batches
        selected = range(len(data.paths)) if scene_ids is None else scene_ids
        self.scene_index = torch.full((len(data.paths),), -1, dtype=torch.long)
        self.objects = torch.empty(len(selected), MAX_OBJECTS, OBJECT_DIM)
        self.patches = torch.empty(len(selected), MAX_OBJECTS, 4, PATCH_SIDE, PATCH_SIDE, dtype=torch.uint8)
        for index, scene in enumerate(selected):
            self.scene_index[scene] = index
            path = data.paths[scene]
            raw, patches = extract_patches(path)
            self.objects[index].copy_(torch.from_numpy(raw))
            self.patches[index].copy_(torch.from_numpy(patches))
            if (index + 1) % 1000 == 0:
                print(f"RGB crops: {index + 1}/{len(data.paths)}", flush=True)

    def inputs(self, indices):
        scenes = self.scenes[indices]
        unique, lookup = torch.unique(scenes, return_inverse=True)
        source = self.scene_index[unique.cpu()]
        if (source < 0).any():
            raise ValueError("Missing requested scene in crop cache")
        grid = self.data.grid[unique.to(self.data.grid.device)]
        return (self.objects[source].to(scenes.device), self.patches[source].to(scenes.device),
                grid.to(scenes.device), lookup, self.data.tokens[indices], self.types[indices], self.data.program[indices])


class PatchGrounder(Grounder):
    def __init__(self, vocab_size, types, width=96):
        super().__init__(vocab_size, types, width)
        layers = []
        channels = 4
        for output in (24, 48, 64):
            layers.extend((nn.Conv2d(channels, output, 3, stride=2, padding=1, bias=False),
                           nn.GroupNorm(8, output), nn.GELU()))
            channels = output
        self.cnn = nn.Sequential(*layers, nn.AvgPool2d(kernel_size=2, stride=2), nn.Flatten(), nn.Linear(256, width))
        self.norm = nn.LayerNorm(width)
        self.context = nn.MultiheadAttention(width, 4, batch_first=True)

    def forward(self, raw, patches, grid, lookup, tokens, types, program):
        valid = raw[:, :, 5] > 0
        present_rows = torch.where(valid.flatten())[0]
        features = self.obj(raw).flatten(0, 1)
        if len(present_rows):
            crops = patches.flatten(0, 1)[present_rows].float() / 255
            features = features.index_add(0, present_rows, self.cnn(crops))
        features = self.norm(features.reshape(*valid.shape, -1))
        mask = valid.clone()
        mask[:, 0] |= ~valid.any(1)
        context, _ = self.context(features, features, features, key_padding_mask=~mask, need_weights=False)
        features = features + context
        result = self.score(raw[lookup], features[lookup], valid[lookup], self.grid(grid)[lookup], tokens, types, program)
        return result, features.new_zeros(())
