"""Image-only candidate instances and mutually exclusive local segmentations for experiment 009."""

from dataclasses import dataclass, field

import numpy as np
from PIL import Image
from scipy import ndimage as ndi

from vision import HUE_BINS, describe

PATCH = 48
RENDER = 12
CENTER_SIDE = 160
MIN_AREA = 12


def read_scene(path):
    with Image.open(path) as im:
        rgb = np.asarray(im.convert("RGB"))
    h, w = rgb.shape[:2]
    edge = max(1, w // 35)
    border = np.concatenate((rgb[:, :edge], rgb[:, -edge:]), axis=1)
    bg = ndi.median_filter(np.median(border, axis=1), size=(7, 1))
    delta = np.abs(rgb - bg[:, None]).max(-1)
    foreground = ndi.binary_closing(delta > 21, iterations=1)
    hsv = np.asarray(Image.fromarray(rgb).convert("HSV"))
    hue = np.where(hsv[..., 1] > 57, 1 + HUE_BINS[hsv[..., 0]], 0)
    return rgb, hsv, foreground, hue


def components(mask):
    labels, _ = ndi.label(mask, structure=np.ones((3, 3)))
    for i, box in enumerate(ndi.find_objects(labels), 1):
        if box is not None:
            part = labels[box] == i
            if part.sum() >= MIN_AREA and min(part.shape) >= 2:
                yield box, part


def center_image(rgb):
    h, w = rgb.shape[:2]
    scale = CENTER_SIDE / max(h, w)
    sh, sw = max(1, round(scale * h)), max(1, round(scale * w))
    buf = np.zeros((CENTER_SIDE, CENTER_SIDE, 3), np.uint8)
    buf[:sh, :sw] = Image.fromarray(rgb).resize((sw, sh), Image.Resampling.BILINEAR)
    return buf.transpose(2, 0, 1), (sh, sw)


def center_targets(path):
    rgb, _, fg, hue = read_scene(path)
    image, (sh, sw) = center_image(rgb)
    side = CENTER_SIDE // 4
    heat = np.zeros((side, side), np.float32)
    size = np.zeros((4, side, side), np.float32)
    known = np.zeros_like(heat, dtype=bool)
    known[: (sh + 3) // 4, : (sw + 3) // 4] = True
    yy, xx = np.mgrid[:side, :side]
    h, w = fg.shape
    for box, mask in components(fg):
        y, x = np.nonzero(mask)
        heights, widths = mask.shape
        fy = (box[0].start + y.mean() + 0.5) * sh / h / 4
        fx = (box[1].start + x.mean() + 0.5) * sw / w / 4
        cy, cx = int(fy), int(fx)
        # Ignore foreground where the classical algorithm cannot certify a single center.
        labels = hue[box][mask]
        purity = np.bincount(labels).max() / len(labels)
        if purity < 0.86 or mask.mean() < 0.48 or max(mask.shape) > 3 * min(mask.shape):
            known[
                box[0].start * sh // h // 4 : box[0].stop * sh // h // 4 + 1,
                box[1].start * sw // w // 4 : box[1].stop * sw // w // 4 + 1,
            ] = False
            continue
        peak = np.exp(-((yy - cy) ** 2 + (xx - cx) ** 2) / 2)
        heat = np.maximum(heat, peak).astype(np.float32)
        size[:, cy, cx] = widths / w, heights / h, fx - cx, fy - cy
    known |= heat == 1
    return image, heat, size, known


def partition(mask, points):
    if len(points) < 2:
        return []
    yy, xx = np.nonzero(mask)
    distances = [(yy - y) ** 2 + (xx - x) ** 2 for y, x in points]
    assignments = np.argmin(distances, axis=0)
    parts = []
    for i in range(len(points)):
        part = np.zeros_like(mask)
        sel = assignments == i
        if sel.sum() < MIN_AREA:
            return []
        part[yy[sel], xx[sel]] = True
        parts.append(part)
    return parts


def split_peaks(mask):
    distance = ndi.distance_transform_edt(np.pad(mask, 1))[1:-1, 1:-1]
    local = (distance == ndi.maximum_filter(distance, size=7)) & (distance >= max(2, 0.42 * distance.max()))
    labels, n = ndi.label(local)
    peaks = []
    for y, x in sorted(ndi.maximum_position(distance, labels, range(1, n + 1)), key=lambda p: -distance[p]):
        if all(np.hypot(y - a, x - b) > 1.35 * min(distance[y, x], distance[a, b]) for a, b in peaks):
            peaks.append((y, x))
        if len(peaks) == 4:
            break
    return partition(mask, peaks)


@dataclass
class RegionScene:
    patches: list
    descriptors: list
    projections: list
    groups: list
    targets: list
    boxes: list = field(default_factory=list)


def extract_worlds(path, centers):
    rgb, hsv, foreground, hues = read_scene(path)
    h, w = foreground.shape
    image = Image.fromarray(rgb)
    rgb_float, hsv_float = rgb.astype(np.float32) / 255, hsv.astype(np.float32) / 255
    scene = RegionScene([], [], [], [], [])
    # Bridge narrow gaps only for grouping; preserve the original visible mask.
    nearby = ndi.binary_dilation(foreground, iterations=max(1, round(min(h, w) / 180)))
    islands = ((box, expanded & foreground[box]) for box, expanded in components(nearby))
    assigned = set()

    # Each island has its own coordinate system for comparing rendered alternatives.
    def add_group(y0, x0, mask, layouts):
        gh, gw = mask.shape
        target_rgb = rgb_float[y0 : y0 + gh, x0 : x0 + gw].mean(-1)
        target = np.stack(
            [
                np.asarray(
                    Image.fromarray(ch.astype(np.float32)).resize((RENDER, RENDER), Image.Resampling.BOX)
                )
                for ch in (mask, target_rgb * mask)
            ]
        )
        gy, gx = np.mgrid[:RENDER, :RENDER]
        py, px = y0 + (gy + 0.5) * gh / RENDER, x0 + (gx + 0.5) * gw / RENDER
        candidates, choices = {}, []
        for layout in layouts:
            ids = []
            for part in layout:
                key = np.packbits(part).tobytes()
                if key not in candidates:
                    by, bx = np.nonzero(part)
                    top, left = int(by.min()), int(bx.min())
                    bh, bw = int(by.max()) - top + 1, int(bx.max()) - left + 1
                    tight = part[top : top + bh, left : left + bw]
                    top, left = top + y0, left + x0
                    side = max(6, int(np.ceil(1.2 * max(bw, bh))))
                    sy, sx = top - (side - bh) // 2, left - (side - bw) // 2
                    crop = image.crop((sx, sy, sx + side, sy + side)).resize(
                        (PATCH, PATCH), Image.Resampling.BILINEAR
                    )
                    canvas = np.zeros((side, side), np.uint8)
                    canvas[top - sy : top - sy + bh, left - sx : left - sx + bw] = tight * 255
                    alpha = np.asarray(Image.fromarray(canvas).resize((PATCH, PATCH), Image.Resampling.BOX))
                    candidates[key] = len(scene.patches)
                    scene.patches.append(np.dstack((crop, alpha)).transpose(2, 0, 1))
                    scene.boxes.append((left / w, top / h, (left + bw) / w, (top + bh) / h))
                    scene.descriptors.append(describe(rgb_float, hsv_float, tight, left, top))
                    iy, ix = np.floor((py - sy) * RENDER / side).astype(int), np.floor(
                        (px - sx) * RENDER / side
                    ).astype(int)
                    scene.projections.append(
                        np.where(
                            (iy >= 0) & (iy < RENDER) & (ix >= 0) & (ix < RENDER), iy * RENDER + ix, RENDER**2
                        )
                        .astype(np.int16)
                        .ravel()
                    )
                ids.append(candidates[key])
            choice = tuple(sorted(ids))
            if choice not in choices:
                choices.append(choice)
        scene.groups.append(choices)
        scene.targets.append(target.reshape(2, -1))

    for box, mask in islands:
        if mask.sum() < MIN_AREA:
            continue
        y0, x0 = box[0].start, box[1].start
        local_centers = []
        for i, (y, x, _, _) in enumerate(centers):
            ly, lx = y - y0, x - x0
            if 0 <= ly < mask.shape[0] and 0 <= lx < mask.shape[1] and mask[ly, lx]:
                local_centers.append((ly, lx))
                assigned.add(i)
        layouts = [[mask]]
        # Shadows can form separate components near a real object.
        light = hsv[box][mask]
        if np.median(light[:, 1]) < 40 and np.std(light[:, 2]) < 18:
            layouts.append([])
        fragments = []
        for subbox, sub in components(mask):
            part = np.zeros_like(mask)
            part[subbox] = sub
            fragments.append(part)
        if len(fragments) >= 2:
            layouts.append(fragments)
        color_parts = []
        for color in np.unique(hues[box][mask]):
            for subbox, sub in components(mask & (hues[box] == color)):
                part = np.zeros_like(mask)
                part[subbox] = sub
                color_parts.append(part)
        if len(color_parts) >= 2:
            layouts.append(color_parts)
        for parts in (split_peaks(mask), partition(mask, local_centers)):
            if parts:
                layouts.append(parts)
        add_group(y0, x0, mask, layouts)
    # Peaks outside visible foreground can supply a weak extra object or be rejected.
    for i, (y, x, bh, bw) in enumerate(centers):
        if i in assigned:
            continue
        ry, rx = max(2, bh // 2), max(2, bw // 2)
        y0, x0, y1, x1 = max(0, y - ry), max(0, x - rx), min(h, y + ry + 1), min(w, x + rx + 1)
        gy, gx = np.mgrid[y0:y1, x0:x1]
        mask = ((gy - y) / ry) ** 2 + ((gx - x) / rx) ** 2 <= 1
        if mask.any() and not foreground[y0:y1, x0:x1][mask].any():
            add_group(y0, x0, mask, [[], [mask]])
            scene.targets[-1][:] = 0  # no observed foreground support for the hypothesized object
    return scene
