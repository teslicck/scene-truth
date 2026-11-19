"""Train the multiscale slot ensemble and its density specialists with scene-held-out selection."""

from copy import deepcopy
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import platform
import random
from time import perf_counter
import uuid

import numpy as np
import pandas as pd
import PIL
import scipy
import sklearn
from scipy.special import expit
from sklearn.metrics import roc_auc_score
import torch
import torchvision

from augment import count_examples, mirror_caption
from counter import BASE_SHARE, CountCache, counter_predictions, fit_cached_counter
from density_counter import fit_grouped
from patch_objects import PatchGrounder, PatchView
from run_outputs import metrics, write_submission
from scene_data import ImageFiles, Split, find_root, schema, training_vocabulary
from score_calibration import apply_scales, choose_scales, program_families
from semantics import OPS
from slots import SlotGrounder, image_encoder
from train_008 import PATCH_SEED, SECOND_SEED, SEED, fit_member, predict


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


def ensemble(views, masks, crop, route=None):
    binding, plain, spatial = masks
    small, flipped, large = views
    active = small["numeric"] & large["numeric"]
    plain, spatial = plain & active, spatial & active
    scores = {}
    for mirror in ((False, True) if route is None else (route["mirror_160"],)):
        def average(name):
            first = 0.5 * (small[name] + flipped[name]) if mirror else small[name]
            return 0.5 * (first + large[name])
        base, legacy = average("base"), average("legacy")
        reference = np.where(spatial, BASE_SHARE * base + (1 - BASE_SHARE) * legacy, base)
        reference = np.where(binding, 0.5 * (reference + crop), reference)
        prefix = "mirror_" if mirror else ""
        scores[prefix + "control"] = reference
        if route is None:
            scores[prefix + "legacy_plain"] = np.where(plain, 0.5 * (reference + legacy), reference)
        count_heads = ("grouped", "density") if route is None else (route["count_head"],)
        for name in count_heads:
            if name not in small:
                continue
            scores[prefix + name] = np.where(plain | spatial, 0.5 * (reference + average(name)), reference)
    return scores, (plain, spatial)


def select_route(scores, families, labels):
    """Choose only on development scenes. Ties favor the simpler route."""
    def auc(logits):
        return roc_auc_score(labels, expit(logits))
    mirror = bool(auc(scores["mirror_control"]) > auc(scores["control"]))
    prefix = "mirror_" if mirror else ""
    reference = scores[prefix + "control"]
    best = auc(reference)
    route = dict(mirror_160=mirror, count_head="grouped", count_share_plain=0., count_share_spatial=0.)
    for head in ("grouped", "density"):
        # Both diagnostic candidates already include a 50% share of the control.
        difference = 2 * (scores[prefix + head] - reference)
        for plain in (0., 0.25, 0.50):
            for spatial in (0., 0.25, 0.50):
                share = np.where(families[0], plain, np.where(families[1], spatial, 0.))
                value = auc(reference + share * difference)
                if value > best:
                    best = value
                    route.update(count_head=head, count_share_plain=plain, count_share_spatial=spatial)
    return route


def apply_route(scores, families, route):
    prefix = "mirror_" if route["mirror_160"] else ""
    base = scores[prefix + "control"]
    if route["count_share_plain"] == route["count_share_spatial"] == 0:
        return base
    share = np.where(families[0], route["count_share_plain"], 0.)
    share = np.where(families[1], route["count_share_spatial"], share)
    return base + 2 * share * (scores[prefix + route["count_head"]] - base)


def score_split(data, cols, encoder, members, crop, route=None):
    views = []
    device = data.scenes.device
    masks = categories(data, cols)
    needed = None
    if route is not None:
        _, plain, spatial = masks
        needed = {"legacy": spatial}
        if route["count_share_plain"] or route["count_share_spatial"]:
            needed[route["count_head"]] = (plain & bool(route["count_share_plain"])) | (spatial & bool(route["count_share_spatial"]))
    dense_maps = needed is None or "density" in needed
    for size, model, heads in members:
        if size != 160:
            data.load_resolution(encoder, device, size)
        views.append(view_scores(CountCache(model, data, cols, dense_maps=dense_maps), heads, needed))
        if size == 160:
            if route is None or route["mirror_160"]:
                data.load_mirrored_view(encoder, device, size)
                views.append(view_scores(CountCache(model, data, cols, dense_maps=dense_maps, mirror=True), heads, needed))
            else:
                views.append(None)
    data.banks.clear()
    return ensemble(views, masks, crop_scores(crop, data, cols), route)


def validation_report(data, cols, scores):
    labels = data.y.cpu().numpy()
    by_type = {}
    groups = data.frame.groupby(cols["type"]).indices
    probabilities = {key: expit(value) for key, value in scores.items()}
    for tag, idx in groups.items():
        by_type[str(tag)] = dict(**metrics(labels[idx], probabilities["selected"][idx]), model_auc={
            k: metrics(labels[idx], p[idx])["auc"] for k, p in probabilities.items()})
    comparisons = [("selected", "control"), ("selected", "routed"), ("mirror_control", "control"), ("density", "grouped"),
                   ("density", "control"), ("mirror_density", "mirror_grouped")]
    bootstrap = {f"{a}-{b}": [] for a, b in comparisons}
    rng = np.random.default_rng(SEED)
    for _ in range(200):
        rows = np.concatenate([data.groups[i] for i in rng.integers(len(data.groups), size=len(data.groups))])
        if np.unique(labels[rows]).size != 2:
            continue
        auc = {key: roc_auc_score(labels[rows], probabilities[key][rows]) for key in {k for pair in comparisons for k in pair}}
        for a, b in comparisons:
            bootstrap[f"{a}-{b}"].append(auc[a] - auc[b])
    summary = {key: metrics(labels, p) for key, p in probabilities.items()}
    intervals = {}
    for a, b in comparisons:
        vals = bootstrap[f"{a}-{b}"]
        intervals[f"{a}-{b}"] = dict(delta=summary[a]["auc"] - summary[b]["auc"], scenes_replicates=len(vals),
                                     interval95=np.quantile(vals, [0.025, 0.975]).tolist() if vals else None)
    wrong_pairs = {}
    for key in ("control", "selected"):
        matrix = {}
        for pos, p in groups.items():
            positives = probabilities[key][p[labels[p] == 1]]
            row = {}
            for neg, n in groups.items():
                negatives = np.sort(probabilities[key][n[labels[n] == 0]])
                lo, hi = [np.searchsorted(negatives, positives, side=s) for s in ("left", "right")]
                row[str(neg)] = float(np.sum(len(negatives) - hi + 0.5 * (hi - lo)))
            matrix[str(pos)] = row
        wrong_pairs[key] = matrix
    return dict(validation=summary["selected"], ablations=summary, by_type=by_type,
                paired_scene_bootstrap=intervals, ranking_errors_by_positive_negative_type=wrong_pairs)


def run(start):
    exp = "011-multiscale-density-counts"
    limit = int(os.getenv("SCENE_EPOCHS", "42"))
    if limit < 1:
        raise ValueError("SCENE_EPOCHS must be positive")
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    torch.set_num_threads(min(4, os.cpu_count() or 1))
    torch.backends.cudnn.benchmark = False
    torch.use_deterministic_algorithms(True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats()
    root = Path(os.environ["SCENE_DATA_ROOT"]) if "SCENE_DATA_ROOT" in os.environ else find_root()
    out = Path(os.getenv("EXPERIMENT_OUTPUT", "."))
    out.mkdir(parents=True, exist_ok=True)
    raw = pd.read_csv(root / "train.csv", dtype={"id": "string"})
    cols, files = schema(raw), ImageFiles(root)
    paths = [files.locate(str(p), "train") for p in raw[cols["image"]]]
    unique = list(dict.fromkeys(paths))
    if len(unique) < 2:
        raise ValueError("Need at least two train scenes for development selection")
    dev_ids = np.random.default_rng(SEED).permutation(len(unique))[:max(1, round(0.08 * len(unique)))]
    heldout = {unique[i] for i in dev_ids}
    inside = np.array([p not in heldout for p in paths])
    fit = count_examples(raw.loc[inside], cols)
    captions = list(fit[cols["caption"]])
    vocab = training_vocabulary(captions + [mirror_caption(t) for t in captions])
    types = {tag: i + 1 for i, tag in enumerate(sorted(fit[cols["type"]].unique()))}
    local_weights = os.getenv("SCENE_CONVNEXT_WEIGHTS")
    if not local_weights and os.getenv("SCENE_OFFLINE") == "1":
        cached = Path(torch.hub.get_dir()) / "checkpoints" / "convnext_tiny-983f1562.pth"
        if not cached.is_file():
            raise FileNotFoundError("Set CONVNEXT_WEIGHTS to the attached convnext_tiny-983f1562.pth for offline training")
        local_weights = os.environ["SCENE_CONVNEXT_WEIGHTS"] = str(cached)
    if local_weights:
        import hashlib
        with open(local_weights, "rb") as stream:
            if hashlib.file_digest(stream, "sha256").hexdigest() != "983f1562536e84ff750a1576fb08e54de751dbf2e17c0d8a4a13704341fdcd3d":
                raise ValueError("011 requires the official torchvision ConvNeXt-Tiny ImageNet-1K V1 state dict")
    encoder, tail = image_encoder(device)
    def split(frame, name):
        return Split(frame.reset_index(drop=True), name, cols, files, vocab, types, device, encoder, mirror_eval=True)
    tr, dev = split(fit, "train"), split(raw.loc[~inside], "dev")
    report = dict(experiment=exp, run=datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ") + "-" + uuid.uuid4().hex[:8],
                  code_commit=os.getenv("EXPERIMENT_COMMIT"), seed=SEED, fit_split="train excluding 8% development scenes",
                  architecture="ConvNeXt-Tiny 160/224, grouped slot and dense attribute-conditioned count distributions, mirrored 160 view, binding crops",
                  backbone_weights="torchvision ConvNeXt_Tiny_Weights.IMAGENET1K_V1", slots={},
                  dev_scene_count=len(heldout), train_scene_count=len(tr.paths), original_fit_rows=int(inside.sum()),
                  augmented_fit_rows=len(fit), dev_rows=len(dev.frame), dev_train_shared_paths=len(set(tr.paths) & heldout),
                  device=torch.cuda.get_device_name() if device.type == "cuda" else "cpu",
                  versions=dict(python=platform.python_version(), torch=str(torch.__version__), torchvision=str(torchvision.__version__),
                                numpy=np.__version__, pandas=pd.__version__, pillow=PIL.__version__, scipy=scipy.__version__, sklearn=sklearn.__version__))
    times = {"initial_preparation": round(perf_counter() - start, 2)}
    members, dev_views = [], []
    for size, seed, epochs in ((160, SEED, 22), (224, SECOND_SEED, 20)):
        tick = perf_counter()
        if size != 160:
            tr.load_resolution(encoder, device, size)
            dev.load_resolution(encoder, device, size)
        torch.manual_seed(seed)
        model = SlotGrounder(len(vocab) + 2, len(types) + 1, deepcopy(tail), image_size=size).to(device)
        _, history = fit_member(model, tr, dev, np.random.default_rng(seed), f"slots {size}", np.inf, min(epochs, limit))
        train_cache = CountCache(model, tr, cols, fit=True, dense_maps=True)
        tr.banks.clear()
        dev_cache = CountCache(model, dev, cols, dense_maps=True)
        dev.banks.clear()
        # Restore the previous spatial expert and train two independent ablations on the same evidence.
        legacy, _, legacy_log = fit_cached_counter(train_cache, dev_cache, min(12, limit), np.inf,
                                                    spatial_only=bool((dev_cache.route & (dev_cache.program[:, 2] > 0)).any()))
        torch.manual_seed(seed + 1)
        grouped, group_log = fit_grouped(train_cache, dev_cache, epochs=min(12, limit))
        torch.manual_seed(seed + 2)
        density, dense_log = fit_grouped(train_cache, dev_cache, grouped=grouped, epochs=min(8, limit))
        heads = dict(legacy=legacy if legacy_log["best_epoch"] else None,
                     grouped=grouped if group_log["best_epoch"] else None,
                     density=density if dense_log["best_epoch"] else None)
        dev_views.append(view_scores(dev_cache, heads))
        del train_cache, dev_cache, _
        if size == 160:
            dev.load_mirrored_view(encoder, device, size)
            dev_views.append(view_scores(CountCache(model, dev, cols, dense_maps=True, mirror=True), heads))
            dev.banks.clear()
        members.append((size, model, heads))
        report["slots"][str(size)] = dict(seed=seed, base=history, legacy=legacy_log, grouped=group_log, density=dense_log)
        times[f"slots_and_counters_{size}"] = round(perf_counter() - tick, 2)
    tick = perf_counter()
    crop_train, crop_dev = PatchView(tr), PatchView(dev)
    torch.manual_seed(PATCH_SEED)
    crop = PatchGrounder(len(vocab) + 2, len(types) + 1).to(device)
    _, crop_history = fit_member(crop, crop_train, crop_dev, np.random.default_rng(PATCH_SEED), "binding crops",
                                 np.inf, min(16, limit))
    report["crop"] = dict(seed=PATCH_SEED, **crop_history)
    dev_scores, families = ensemble(dev_views, categories(dev, cols), predict(crop, crop_dev, logits=True)[:, 0])
    dev_y = dev.y.cpu().numpy()
    route = select_route(dev_scores, families, dev_y)
    dev_scores["routed"] = apply_route(dev_scores, families, route)
    dev_tags = program_families(dev.program.cpu().numpy())
    scales = choose_scales(dev_scores["routed"], dev_y, dev_tags, dev.scenes.cpu().numpy(), SEED)
    dev_scores["selected"] = apply_scales(dev_scores["routed"], dev_tags, scales)
    report["selection"] = dict(route=route, calibration=scales, development={k: metrics(dev_y, expit(v)) for k, v in dev_scores.items()})
    del tr, dev, crop_train, crop_dev
    times["crop_and_dev_selection"] = round(perf_counter() - tick, 2)
    print("Frozen development route", route, flush=True)
    checkpoint = dict(vocab=vocab, types=types, route=route, calibration=scales, crop=crop.state_dict(), members=[
        dict(size=size, model=model.state_dict(), heads={k: head.state_dict() if head is not None else None for k, head in heads.items()})
        for size, model, heads in members])
    torch.save(checkpoint, out / "best_model.pt")
    report["checkpoint_file"] = "best_model.pt"
    tick = perf_counter()
    val_file = next(root / n for n in ("val.csv", "validation.csv") if (root / n).is_file())
    val = pd.read_csv(val_file, dtype={"id": "string"})
    va = split(val, "val")
    if set(va.paths) & set(unique):
        raise ValueError("Training and official validation share image paths")
    scores, families = score_split(va, cols, encoder, members, crop)
    scores["routed"] = apply_route(scores, families, route)
    scores["selected"] = apply_scales(scores["routed"], program_families(va.program.cpu().numpy()), scales)
    report.update(validation_file=val_file.name, shared_train_val_image_paths=0, **validation_report(va, cols, scores))
    table = val[["id", cols["image"], cols["type"], cols["label"]]].copy()
    for name, value in scores.items():
        table["logit_" + name] = value
    table.to_csv(out / "validation_logits.csv", index=False)
    report["validation_logits_file"] = "validation_logits.csv"
    del va
    times["official_validation"] = round(perf_counter() - tick, 2)
    tick = perf_counter()
    test = pd.read_csv(root / "test.csv", dtype={"id": "string"})
    te = split(test, "test")
    scores, families = score_split(te, cols, encoder, members, crop, route)
    pred = expit(apply_scales(apply_route(scores, families, route), program_families(te.program.cpu().numpy()), scales))
    working = Path("/kaggle/working")
    report["submission"] = write_submission(test.id, pred, out, working if working.is_dir() else out)
    times["test_and_submission"] = round(perf_counter() - tick, 2)
    elapsed = perf_counter() - start
    report.update(stage_seconds=times, runtime_seconds=round(elapsed, 2), within_50_minutes=elapsed <= 3000,
                  peak_vram_mib=torch.cuda.max_memory_allocated() / 2**20 if device.type == "cuda" else None)
    (out / "report.json").write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf8")
    print(out / "report.json", report["validation"], "seconds", round(elapsed), flush=True)
