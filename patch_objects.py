"""Independent high-resolution region model for the 005 ensemble."""

import numpy as np
from PIL import Image
from scipy import ndimage
import torch
from torch import nn

from grounder import Grounder
from vision import HUE_BINS, MAX_OBJECTS, OBJECT_DIM, describe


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

    def inputs(self, indices, swap=False):
        scenes = self.scenes[indices]
        if swap:
            scenes = self.data.swapped_scenes[scenes]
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
