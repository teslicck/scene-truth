"""Experiment 008. Two ConvNeXt resolutions with fixed category-dependent blending."""

from time import perf_counter

START = perf_counter()
import os
from copy import deepcopy

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
from datetime import datetime, timezone
import json
from pathlib import Path
import platform
import random
import shutil
import tempfile
import uuid

import numpy as np
import pandas as pd
import PIL
import scipy
import sklearn
from scipy.special import expit
from sklearn.metrics import roc_auc_score, accuracy_score, log_loss
import torch
import torchvision
from torch.nn import functional as F

from counter import CountCache, combine, counter_predictions, fit_counter
from semantics import OPS
from augment import count_examples, mirror_caption
from patch_objects import IMAGE_SIDE, PATCH_SIDE, PatchGrounder, PatchView
from scene_data import ImageFiles, Split, find_root, schema, training_vocabulary
from slots import FREE_SLOTS, SLOT_STEPS, SlotGrounder, image_encoder
from vision import SIZE, MAX_OBJECTS

EXP = "008-multiscale-routed-ensemble"
SEED, SCENES_PER_BATCH, LR = 42, 32, 0.0008
SECOND_SIZE, SECOND_SEED = 224, 314
TAIL_LR = 0.000025
PATCH_SEED = 137
MAX_EPOCHS = int(os.environ.get("SCENE_EPOCHS", "42"))
PATIENCE = 8


def metrics(y, p):
    if not len(y):
        return {"n": 0, "auc": None}
    p = np.asarray(p, dtype=np.float64)
    return dict(
        n=len(y),
        positives=int(y.sum()),
        auc=float(roc_auc_score(y, p)) if np.unique(y).size == 2 else None,
        accuracy=float(accuracy_score(y, p >= 0.5)),
        log_loss=float(log_loss(y, p, labels=[0, 1])),
        score_std=float(p.std()),
    )


@torch.inference_mode()
def predict(model, data, swap=False, indices=None, logits=False):
    model.eval()
    predictions = np.empty((len(data.frame) if indices is None else len(indices), 3), dtype=np.float64)
    batches = data.batches(SCENES_PER_BATCH) if indices is None else indices.split(SCENES_PER_BATCH)
    offset = 0
    for ix in batches:
        scores, _ = model(*data.inputs(ix, swap=swap))
        values = torch.stack(scores, 1).double()
        probabilities = (values if logits else values.sigmoid()).cpu().numpy()
        rows = ix.cpu().numpy() if indices is None else slice(offset, offset + len(ix))
        predictions[rows] = probabilities
        offset += len(ix)
    if not np.isfinite(predictions).all():
        raise ValueError("Non-finite predictions")
    return predictions


def objective(model, tr, ix, mirror=False):
    inputs = tr.inputs(ix, mirror=True) if mirror else tr.inputs(ix)
    (fused, logic, direct), reconstruction = model(*inputs)
    y = tr.y[ix]
    supervised = F.binary_cross_entropy_with_logits(fused, y)
    mask = (inputs[-1][:, 0] != 0).float()
    auxiliary = (
        F.binary_cross_entropy_with_logits(logic, y, reduction="none") * mask
    ).sum() / mask.sum().clamp_min(1)
    # Both labels are observed training labels. Each validation/test row is scored independently.
    scenes, types = tr.scenes[ix], tr.types[ix]
    pairs = (
        (scenes[:, None] == scenes[None, :])
        & (types[:, None] == types[None, :])
        & (y[:, None] > y[None, :])
    )
    rank = (F.softplus(fused[None, :] - fused[:, None]) * pairs).sum() / pairs.sum().clamp_min(1)
    loss = (
        supervised
        + 0.35 * auxiliary
        + 0.20 * F.binary_cross_entropy_with_logits(direct, y)
        + 0.30 * rank
        + 0.45 * reconstruction
    )
    return loss, reconstruction.detach()


def fit_member(model, tr, va, rng, name, deadline):
    tune_backbone = isinstance(model, SlotGrounder)
    groups = model.parameters()
    if tune_backbone:
        groups = [{"params": [p for key, p in model.named_parameters() if not key.startswith("tail.")]},
                  {"params": model.tail.parameters(), "lr": TAIL_LR}]
    opt = torch.optim.AdamW(groups, lr=LR, weight_decay=0.001)
    schedule = torch.optim.lr_scheduler.ReduceLROnPlateau(
        opt, mode="max", factor=0.5, patience=2, threshold=0.0001, threshold_mode="abs"
    )
    history = []
    best_auc, best_epoch = -1.0, 0
    stop = "epoch limit"
    yval = va.y.cpu().numpy()
    for epoch in range(1, MAX_EPOCHS + 1):
        tick = perf_counter()
        model.train()
        losses, reconstructions = [], []
        mirrored_rows = 0
        for ix in tr.batches(SCENES_PER_BATCH, rng):
            opt.zero_grad(set_to_none=True)
            mirror = tune_backbone and rng.random() < 0.5
            loss, reconstruction = objective(model, tr, ix, mirror)
            mirrored_rows += len(ix) if mirror else 0
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0, error_if_nonfinite=True)
            opt.step()
            losses.append(loss.detach())
            reconstructions.append(reconstruction)
        val_probs = predict(model, va)
        vm = metrics(yval, val_probs[:, 0])
        record = dict(epoch=epoch, auc=vm["auc"], log_loss=vm["log_loss"],
                      train_objective=torch.stack(losses).mean().item(),
                      train_reconstruction=torch.stack(reconstructions).mean().item(),
                      mirrored_rows=mirrored_rows, lr=opt.param_groups[0]["lr"], seconds=round(perf_counter() - tick, 2))
        history.append(record)
        print(name, record, flush=True)
        if vm["auc"] > best_auc:
            best_auc, best_epoch, best_probs = vm["auc"], epoch, val_probs
            best = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        schedule.step(vm["auc"])
        if epoch - best_epoch >= PATIENCE:
            stop = "validation patience"
            break
        if perf_counter() + record["seconds"] > deadline:
            stop = "wall clock reserve"
            break
    model.load_state_dict(best)
    return best_probs, dict(history=history, best_epoch=best_epoch, stop_reason=stop)


def slot_logits(cache, counter, trained):
    rows = torch.where(cache.route & (cache.program[:, 2] > 0))[0]
    special = counter_predictions(counter, cache, rows) if trained else cache.base
    corrected = combine(cache, special)
    return cache.base.double().cpu().numpy(), corrected.double().cpu().numpy()


def routed_logits(data, columns, small, large, crop):
    program = data.program.cpu().numpy()
    binding = program[:, 0] == OPS.index("binding")
    spatial = (program[:, 2] > 0) & np.isin(program[:, 0], [OPS.index(op) for op in ("exact", "ge", "le")])
    if columns["type"] in data.frame:
        categories = data.frame[columns["type"]]
        known = categories.isin(("attribute", "binding", "comparison", "counting", "negation",
                                 "position", "spatial", "spatial_counting", "spatial_negation")).to_numpy()
        binding = np.where(known, categories.eq("binding").fillna(False).to_numpy(dtype=bool), binding)
        spatial = np.where(known, categories.eq("spatial_counting").fillna(False).to_numpy(dtype=bool), spatial)
    small_base, small_count = small
    large_base, large_count = large
    small_routed = np.where(spatial, small_count, small_base)
    large_routed = np.where(spatial, large_count, large_base)
    base_mean = (small_base + large_base) / 2
    slot_mean = (small_routed + large_routed) / 2
    scores = {
        "slots160_base": small_base, "slots224_base": large_base,
        "slots160_routed": small_routed, "slots224_routed": large_routed,
        "crop": crop, "dual_base": base_mean, "dual_spatial_counter": slot_mean,
        "dual_binding_crop": np.where(binding, (base_mean + crop) / 2, base_mean),
        "ensemble": np.where(binding, (slot_mean + crop) / 2, slot_mean),
    }
    return scores, binding, spatial


def write_submission(ids, predictions, out, output_dir):
    scores = np.asarray(predictions, dtype=np.float64)
    if ids.isna().any() or not ids.is_unique or scores.shape != (len(ids),):
        raise ValueError("Submission must contain one score per test sample ID")
    if not np.isfinite(scores).all() or np.any((scores < 0) | (scores > 1)):
        raise ValueError("Submission scores must be finite probabilities")
    run_file = out / "final_submission.csv"
    pd.DataFrame({"id": ids, "label": scores}).to_csv(run_file, index=False)
    destination = output_dir / "submission.csv"
    with tempfile.NamedTemporaryFile(dir=output_dir, delete=False) as handle:
        temporary = Path(handle.name)
    try:
        shutil.copyfile(run_file, temporary)
        temporary.replace(destination)
    finally:
        temporary.unlink(missing_ok=True)
    print(f"Kaggle submission: {destination} ({len(scores)} rows)", flush=True)
    return dict(file=str(destination), run_file=run_file.name, rows=len(scores))


def main():
    if MAX_EPOCHS < 1:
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
    out = Path(os.environ.get("EXPERIMENT_OUTPUT", "."))
    out.mkdir(parents=True, exist_ok=True)
    val_file = next(root / n for n in ["val.csv", "validation.csv"] if (root / n).exists())
    train = pd.read_csv(root / "train.csv")
    val = pd.read_csv(val_file, dtype={"id": "string"})
    columns = schema(train)
    original_rows = len(train)
    train = count_examples(train, columns)
    captions = train[columns["caption"]].tolist()
    vocab = training_vocabulary(captions + [mirror_caption(text) for text in captions])
    types = {name: i + 1 for i, name in enumerate(sorted(train[columns["type"]].unique()))}
    files = ImageFiles(root)
    encoder, tail = image_encoder(device)
    tr = Split(train, "train", columns, files, vocab, types, device, encoder)
    va = Split(val, "val", columns, files, vocab, types, device, encoder)
    yval = va.y.cpu().numpy()
    report = dict(
        experiment=EXP,
        code_commit=os.environ.get("EXPERIMENT_COMMIT"),
        run=datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ") + "-" + uuid.uuid4().hex[:8],
        architecture="Independent 160px/224px ConvNeXt-Tiny slot models, spatial-only count specialists, binding-only crop CNN",
        tail_learning_rate=TAIL_LR,
        augmentation=dict(original_train_rows=original_rows, derived_count_rows=len(train) - original_rows,
                          mirror_probability_slots=0.5),
        fit_split="train",
        selection="Checkpoint selection on validation. Submission always uses the predefined category-dependent ensemble.",
        scenes_per_batch=SCENES_PER_BATCH,
        seed=SEED,
        learning_rate=LR,
        max_epochs=MAX_EPOCHS,
        patience=PATIENCE,
        image_size=SIZE,
        max_regions=MAX_OBJECTS,
        free_object_slots=FREE_SLOTS,
        slot_iterations=SLOT_STEPS,
        backbone_weights="local state dict" if os.environ.get("SCENE_CONVNEXT_WEIGHTS") else "ConvNeXt_Tiny_Weights.IMAGENET1K_V1",
        validation_file=val_file.name,
        columns=columns,
        train_data=tr.summary(columns, True),
        val_data=va.summary(columns),
        shared_train_val_image_paths=len(set(tr.paths) & set(va.paths)),
        device=torch.cuda.get_device_name() if device.type == "cuda" else "cpu",
        versions=dict(
            python=platform.python_version(),
            torch=str(torch.__version__),
            torchvision=str(torchvision.__version__),
            numpy=np.__version__,
            pandas=pd.__version__,
            sklearn=sklearn.__version__,
            pillow=PIL.__version__,
            scipy=scipy.__version__,
        ),
    )
    report["preparation_seconds"] = round(perf_counter() - START, 2)
    members = []
    val_slots = []
    report["slot_members"] = {}
    for image_size, seed, fit_minutes, counter_minutes in [(SIZE, SEED, 14, 16), (SECOND_SIZE, SECOND_SEED, 30, 32)]:
        if image_size != SIZE:
            tr.banks.clear()
            va.banks.clear()
            tr.load_resolution(encoder, device, image_size)
            va.load_resolution(encoder, device, image_size)
        torch.manual_seed(seed)
        model = SlotGrounder(len(vocab) + 2, len(types) + 1, deepcopy(tail), image_size=image_size).to(device)
        _, history = fit_member(model, tr, va, np.random.default_rng(seed), f"slots {image_size}", START + fit_minutes * 60)
        counter, cache, counter_report = fit_counter(model, tr, va, columns, min(24, MAX_EPOCHS),
                                                    START + counter_minutes * 60, spatial_only=True)
        trained = counter_report["best_epoch"] > 0
        counter_report["improved_validation_auc"] = counter_report.pop("use_specialist")
        val_slots.append(slot_logits(cache, counter, trained))
        members.append((image_size, model, counter, trained))
        report["slot_members"][str(image_size)] = dict(seed=seed, feature_side=model.side, **history,
                                                      counter=counter_report, counter_applied_to_spatial=trained)
        del cache
    tr.banks.clear()
    va.banks.clear()
    tick = perf_counter()
    crop_train, crop_val = PatchView(tr), PatchView(va)
    crop_prep = perf_counter() - tick
    torch.manual_seed(PATCH_SEED)
    crop_model = PatchGrounder(len(vocab) + 2, len(types) + 1).to(device)
    _, crop_history = fit_member(crop_model, crop_train, crop_val, np.random.default_rng(PATCH_SEED),
                                 "crop CNN", START + 42 * 60)
    crop_val_logits = predict(crop_model, crop_val, logits=True)[:, 0]
    report["crop_model"] = dict(**crop_history, seed=PATCH_SEED, image_size=IMAGE_SIDE, patch_size=PATCH_SIDE,
                                preparation_seconds=round(crop_prep, 2))
    del crop_train, crop_val, tr

    scores, binding, spatial = routed_logits(va, columns, *val_slots, crop_val_logits)
    probabilities = {name: expit(values) for name, values in scores.items()}
    report["ensemble"] = dict(selected="ensemble", binding_rows=int(binding.sum()), spatial_count_rows=int(spatial.sum()),
                              validation={name: metrics(yval, p) for name, p in probabilities.items()})
    report["validation"] = report["ensemble"]["validation"]["ensemble"]
    report["by_type"] = {
        str(name): dict(**metrics(yval[rows], probabilities["ensemble"][rows]),
                        model_auc={key: metrics(yval[rows], p[rows])["auc"] for key, p in probabilities.items()})
        for name, rows in val.groupby(columns["type"]).indices.items()
    }
    pairs = val[["id", columns["image"], columns["type"], columns["label"]]].copy()
    for name, values in scores.items():
        pairs[f"logit_{name}"] = values
    pairs.to_csv(out / "validation_logits.csv", index=False)
    report["validation_logits_file"] = "validation_logits.csv"
    # Resample whole scenes to preserve dependence between captions from the same image.
    bootstrap = np.random.default_rng(SEED)
    deltas = []
    for _ in range(200):
        sampled = bootstrap.integers(len(va.groups), size=len(va.groups))
        rows = np.concatenate([va.groups[index] for index in sampled])
        if np.unique(yval[rows]).size == 2:
            deltas.append(roc_auc_score(yval[rows], scores["ensemble"][rows])
                          - roc_auc_score(yval[rows], scores["slots160_routed"][rows]))
    report["auc_delta_vs_160_spatial"] = dict(
        estimate=report["validation"]["auc"] - report["ensemble"]["validation"]["slots160_routed"]["auc"],
        bootstrap_scenes_95pct=np.quantile(deltas, [0.025, 0.975]).tolist() if deltas else None,
        replicates=len(deltas))
    del va
    test = pd.read_csv(root / "test.csv", dtype={"id": "string"})
    te = Split(test, "test", columns, files, vocab, types, device, encoder)
    test_slots = []
    for image_size, model, counter, trained in members:
        if image_size != SIZE:
            te.load_resolution(encoder, device, image_size)
        cache = CountCache(model, te, columns)
        test_slots.append(slot_logits(cache, counter, trained))
        del cache
    te.banks.clear()
    test_crop = predict(crop_model, PatchView(te), logits=True)[:, 0]
    test_scores, binding, spatial = routed_logits(te, columns, *test_slots, test_crop)
    pred = expit(test_scores["ensemble"])
    report["submission_input"] = dict(category_column_present=columns["type"] in test,
                                      binding_rows=int(binding.sum()), spatial_count_rows=int(spatial.sum()))
    kaggle_working = Path("/kaggle/working")
    report["submission"] = write_submission(test.id, pred, out, kaggle_working if kaggle_working.is_dir() else out)
    elapsed = perf_counter() - START
    report.update(
        runtime_seconds=round(elapsed, 2),
        within_50_minutes=elapsed <= 3000,
        peak_vram_mib=torch.cuda.max_memory_allocated() / 2**20 if device.type == "cuda" else None,
    )
    (out / "report.json").write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf8")
    print(out / "report.json", report["validation"], "seconds:", round(elapsed), flush=True)


if __name__ == "__main__":
    main()
