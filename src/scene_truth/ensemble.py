import numpy as np
import torch
from .semantics import OPS
from .data import PatchView
from .counters import BASE_SHARE, CountCache, counter_predictions
from .training import predict


# Фиксированное смешивание и калибровка из исходного прогона 011
def categories(data, cols):
    # Some test releases omit the category field. Infer the same routes from the caption.
    program = data.program.cpu().numpy()
    numeric = (program[:, 0] >= OPS.index("exact")) & (program[:, 0] <= OPS.index("le"))
    masks = [program[:, 0] == OPS.index("binding"), numeric & (program[:, 2] == 0), numeric & (program[:, 2] > 0)]
    if cols["type"] in data.frame:
        tags = data.frame[cols["type"]]
        known = tags.isin(("binding", "counting", "spatial_counting", "spatial", "spatial_negation",
                           "negation", "attribute", "position", "comparison")).to_numpy()
        masks = [np.where(known, tags.eq(tag).fillna(False).to_numpy(dtype=bool), fallback)
                 for tag, fallback in zip(("binding", "counting", "spatial_counting"), masks)]
    return masks


def view_scores(cache, heads, needed=None):
    numeric = cache.route & (cache.program[:, 3] <= 6)
    scores = {"base": cache.base.cpu().double().numpy(), "numeric": numeric.cpu().numpy()}
    for name, model in heads.items():
        if needed is not None and name not in needed:
            continue
        mask = numeric if needed is None else numeric & torch.as_tensor(needed[name], device=numeric.device)
        rows = torch.where(mask)[0]
        values = counter_predictions(model, cache, rows) if model is not None else cache.base
        scores[name] = values.double().cpu().numpy()
    return scores


def crop_scores(model, data, cols):
    binding, _, _ = categories(data, cols)
    scores = np.zeros(len(binding))
    if binding.any():
        rows = torch.as_tensor(np.flatnonzero(binding), device=data.scenes.device)
        scenes = torch.unique(data.scenes[rows]).cpu().tolist()
        scores[binding] = predict(model, PatchView(data, scenes), indices=rows, logits=True)[:, 0]
    return scores


def score_split(data, cols, encoder, members, crop):
    binding, _, spatial = categories(data, cols)
    needed = {"legacy": spatial, "grouped": spatial}
    views = []
    for size, model, heads in members:
        if size == 224:
            data.load_resolution(encoder, data.scenes.device, size)
        views.append(view_scores(CountCache(model, data, cols), heads, needed))
        if size == 160:
            data.load_mirrored_view(encoder, data.scenes.device, size)
            views.append(view_scores(CountCache(model, data, cols, mirror=True), heads, needed))
    data.banks.clear()
    small, mirrored, large = views
    def average(key):
        return 0.5 * (0.5 * (small[key] + mirrored[key]) + large[key])
    spatial = spatial & small["numeric"] & large["numeric"]
    base = average("base")
    ref = np.where(spatial, BASE_SHARE * base + (1 - BASE_SHARE) * average("legacy"), base)
    ref = np.where(binding, 0.5 * (ref + crop_scores(crop, data, cols)), ref)
    half_grouped = 0.5 * (ref + average("grouped"))
    return np.where(spatial, ref + 0.5 * (half_grouped - ref), ref)


def program_families(program):
    op, k, rel, pos = program[:, :4].T
    numeric = (op >= OPS.index("exact")) & (op <= OPS.index("le"))
    zero = (op == OPS.index("exact")) & (k == 0)
    tags = np.full(len(op), "attribute", dtype="<U20")
    tags[op == OPS.index("unknown")] = "unknown"
    tags[rel > 0] = "spatial"
    tags[pos > 0] = "position"
    tags[numeric] = "count"
    tags[numeric & (rel > 0)] = "spatial_count"
    tags[zero] = "zero"
    tags[zero & (rel > 0)] = "spatial_zero"
    tags[(op >= OPS.index("more")) & (op <= OPS.index("equal"))] = "comparison"
    tags[op == OPS.index("binding")] = "binding"
    return tags


def apply_scales(logits, tags, config):
    if not config["enabled"]:
        return logits
    scales = np.full(len(logits), config["common"], dtype=np.float64)
    for tag, value in config["scales"].items():
        scales[tags == tag] = value
    return logits * scales
