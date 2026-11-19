"""Image-only region proposals and dense appearance features. No fitted segmentation."""

import numpy as np
from PIL import Image
from scipy import ndimage

from semantics import GROUPS

SIZE, MAX_OBJECTS, GRID = 160, 20, 10
COLORS = GROUPS[0].split()
GEOMETRY_DIM = 6
# hue in turns, saturation, value. Appearance priors are refined from training labels.
HSV = np.array(
    [
        [0, 0.86, 0.80],
        [0.64, 0.86, 0.79],
        [0.34, 0.78, 0.69],
        [0.16, 0.84, 0.91],
        [0.77, 0.67, 0.71],
        [0.51, 0.79, 0.85],
        [0.065, 0.68, 0.43],
        [0, 0.07, 0.55],
        [0.085, 0.90, 0.92],
        [0.94, 0.43, 0.93],
        [0, 0.04, 0.91],
        [0, 0.04, 0.15],
        [0.48, 0.79, 0.49],
        [0.85, 0.88, 0.82],
    ],
    np.float32,
)
HUES = np.array([0, 0.09, 0.16, 0.34, 0.51, 0.64, 0.78, 0.90], np.float32)
OBJECT_DIM = GEOMETRY_DIM + len(COLORS) + 11 + 2 * 64
GRID_DIM = 13


def hue_distance(a, b):
    return np.abs((a - b + 0.5) % 1 - 0.5)


HUE_BINS = np.argmin(hue_distance(np.arange(256, dtype=np.float32)[:, None] / 255, HUES), axis=1)


def color_logits(hsv):
    h, s, v = hsv
    dh = hue_distance(h, HSV[:, 0])
    cost = 40 * dh**1.6 * np.minimum(s, HSV[:, 1]) + 4 * (s - HSV[:, 1]) ** 2 + 3 * (v - HSV[:, 2]) ** 2
    return np.clip(2 * (np.min(cost) - cost) + 1.75, -6, 2).astype("float32")


def describe(rgb, hsv, mask, x0, y0):
    h, w = mask.shape
    height, width = rgb.shape[:2]
    y, x = np.nonzero(mask)
    pixels = rgb[y + y0, x + x0]
    hs = hsv[y + y0, x + x0]
    bright = hs[hs[:, 2] >= np.median(hs[:, 2])]
    theta = 2 * np.pi * bright[:, 0]
    hue = (
        np.arctan2(np.mean(np.sin(theta) * bright[:, 1]), np.mean(np.cos(theta) * bright[:, 1]))
        / (2 * np.pi)
        % 1
    )
    prior = color_logits((hue, np.median(bright[:, 1]), np.median(bright[:, 2])))
    geom = [
        (x.mean() + x0 + 0.5) / width,
        (y.mean() + y0 + 0.5) / height,
        (y0 + h) / height,
        w / width,
        h / height,
        len(x) / (width * height),
    ]
    appearance = [
        *pixels.mean(0),
        *pixels.std(0),
        len(x) / (w * h),
        w / (w + h),
        *np.quantile(hs[:, 2], [0.1, 0.5, 0.9]),
    ]
    gray = np.zeros(mask.shape, np.float32)
    gray[y, x] = hs[:, 2]
    thumb = [
        np.asarray(Image.fromarray(a).resize((8, 8), Image.Resampling.BOX)).reshape(-1)
        for a in [mask.astype("float32"), gray]
    ]
    return np.concatenate([geom, prior, appearance, *thumb]).astype("float32")


def extract(path):
    with Image.open(path) as raw:
        im = raw.convert("RGB").resize((SIZE, SIZE), Image.Resampling.BILINEAR)
    rgb = np.asarray(im, dtype="float32") / 255
    encoded_hsv = np.asarray(im.convert("HSV"))
    hsv = encoded_hsv.astype("float32") / 255
    border = np.concatenate([rgb[:, :7], rgb[:, -7:]], axis=1)
    background = ndimage.median_filter(np.median(border, axis=1), size=(9, 1))
    diff = np.abs(rgb - background[:, None]).max(-1)
    foreground = diff > 0.09
    colored = hsv[:, :, 1] > 0.25
    hue_bin = HUE_BINS[encoded_hsv[:, :, 0]]
    bins = np.where(colored, hue_bin + 1, 0)
    regions = []
    for b in np.unique(bins[foreground]):
        active = (bins == b) & foreground
        active = ndimage.binary_closing(active, iterations=1)
        labels, _ = ndimage.label(active, structure=np.ones((3, 3)))
        for index, box in enumerate(ndimage.find_objects(labels), start=1):
            if box is None:
                continue
            mask = labels[box] == index
            area = int(mask.sum())
            if area < 16 or area > 0.6 * SIZE**2 or min(mask.shape) < 3:
                continue
            regions.append((area, box, mask))
    regions.sort(key=lambda row: -row[0])
    objects = np.zeros((MAX_OBJECTS, OBJECT_DIM), np.float32)
    for i, (_, box, mask) in enumerate(regions[:MAX_OBJECTS]):
        objects[i] = describe(rgb, hsv, mask, box[1].start, box[0].start)
    angle = hsv[:, :, 0] * 2 * np.pi
    local = np.dstack(
        [
            rgb,
            rgb**2,
            np.sin(angle) * hsv[:, :, 1],
            np.cos(angle) * hsv[:, :, 1],
            hsv[:, :, 1:],
            foreground,
        ]
    )
    patch = SIZE // GRID
    grid = local.reshape(GRID, patch, GRID, patch, -1).mean((1, 3))
    grid[:, :, 3:6] = np.sqrt(np.maximum(0, grid[:, :, 3:6] - grid[:, :, :3] ** 2))
    coords = (np.indices((GRID, GRID), dtype="float32")[::-1] + 0.5) / GRID
    grid = np.concatenate([np.moveaxis(coords, 0, -1), grid], axis=-1)
    return objects, grid.reshape(GRID**2, GRID_DIM).astype("float32")
