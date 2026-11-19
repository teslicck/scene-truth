"""Experiment 004. Train the 003b baseline, then fit a frozen-slot count specialist."""

from time import perf_counter

START = perf_counter()
import os

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
from datetime import datetime, timezone
import json
from pathlib import Path
import platform
import random
import uuid

import numpy as np
import pandas as pd
import PIL
import scipy
import sklearn
from sklearn.metrics import roc_auc_score, accuracy_score, log_loss
import torch
from torch.nn import functional as F

from counter import CountCache, combine, counter_predictions, fit_counter, inspect_disagreements
from scene_data import ImageFiles, Split, find_root, schema, training_vocabulary
from slots import FREE_SLOTS, SLOT_STEPS, SlotGrounder, image_encoder
from vision import SIZE, MAX_OBJECTS

EXP = "004-count-distribution"
SEED, SCENES_PER_BATCH, LR = 42, 32, 0.0008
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
def predict(model, data, swap=False, indices=None):
    model.eval()
    predictions = np.empty((len(data.frame) if indices is None else len(indices), 3), dtype=np.float64)
    batches = data.batches(SCENES_PER_BATCH) if indices is None else indices.split(SCENES_PER_BATCH)
    offset = 0
    for ix in batches:
        scores, _ = model(*data.inputs(ix, swap=swap))
        probabilities = torch.stack(scores, 1).double().sigmoid().cpu().numpy()
        rows = ix.cpu().numpy() if indices is None else slice(offset, offset + len(ix))
        predictions[rows] = probabilities
        offset += len(ix)
    if not np.isfinite(predictions).all():
        raise ValueError("Non-finite predictions")
    return predictions


def objective(model, tr, ix):
    inputs = tr.inputs(ix)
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


def main():
    if MAX_EPOCHS < 1:
        raise ValueError("SCENE_EPOCHS must be positive")
    random.seed(SEED)
    rng = np.random.default_rng(SEED)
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
    val = pd.read_csv(val_file)
    columns = schema(train)
    vocab = training_vocabulary(train[columns["caption"]])
    types = {name: i + 1 for i, name in enumerate(sorted(train[columns["type"]].unique()))}
    files = ImageFiles(root)
    encoder = image_encoder(device)
    tr = Split(train, "train", columns, files, vocab, types, device, encoder)
    va = Split(val, "val", columns, files, vocab, types, device, encoder)
    yval = va.y.cpu().numpy()
    report = dict(
        experiment=EXP,
        code_commit=os.environ.get("EXPERIMENT_COMMIT"),
        run=datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ") + "-" + uuid.uuid4().hex[:8],
        architecture="003b ResNet-34 slot grounder plus a count-distribution specialist with mask overlap attention and joint train constraints",
        fit_split="train",
        selection="Select base and specialist checkpoints by validation ROC-AUC. Keep baseline on tie or regression.",
        scenes_per_batch=SCENES_PER_BATCH,
        seed=SEED,
        learning_rate=LR,
        max_epochs=MAX_EPOCHS,
        patience=PATIENCE,
        image_size=SIZE,
        max_regions=MAX_OBJECTS,
        free_object_slots=FREE_SLOTS,
        slot_iterations=SLOT_STEPS,
        backbone_weights="local state dict" if os.environ.get("SCENE_RESNET_WEIGHTS") else "ResNet34_Weights.IMAGENET1K_V1",
        validation_file=val_file.name,
        columns=columns,
        train_data=tr.summary(columns, True),
        val_data=va.summary(columns),
        shared_train_val_image_paths=len(set(tr.paths) & set(va.paths)),
        history=[],
        device=torch.cuda.get_device_name() if device.type == "cuda" else "cpu",
        versions=dict(
            python=platform.python_version(),
            torch=str(torch.__version__),
            numpy=np.__version__,
            pandas=pd.__version__,
            sklearn=sklearn.__version__,
            pillow=PIL.__version__,
            scipy=scipy.__version__,
        ),
    )
    report["preparation_seconds"] = round(perf_counter() - START, 2)
    model = SlotGrounder(len(vocab) + 2, len(types) + 1).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=0.001)
    schedule = torch.optim.lr_scheduler.ReduceLROnPlateau(
        opt, mode="max", factor=0.5, patience=2, threshold=0.0001, threshold_mode="abs"
    )
    best_auc, best_epoch = -1.0, 0
    for epoch in range(1, MAX_EPOCHS + 1):
        tick = perf_counter()
        model.train()
        losses = []
        reconstructions = []
        for ix in tr.batches(SCENES_PER_BATCH, rng):
            opt.zero_grad(set_to_none=True)
            loss, reconstruction = objective(model, tr, ix)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0, error_if_nonfinite=True)
            opt.step()
            losses.append(loss.detach())
            reconstructions.append(reconstruction)
        val_probs = predict(model, va)
        vm = metrics(yval, val_probs[:, 0])
        record = dict(
            epoch=epoch,
            auc=vm["auc"],
            log_loss=vm["log_loss"],
            train_objective=torch.stack(losses).mean().item(),
            train_reconstruction=torch.stack(reconstructions).mean().item(),
            lr=opt.param_groups[0]["lr"],
            seconds=round(perf_counter() - tick, 2),
        )
        report["history"].append(record)
        print(record, flush=True)
        if vm["auc"] > best_auc:
            best_auc, best_epoch, best_probs = vm["auc"], epoch, val_probs
            best = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        schedule.step(vm["auc"])
        if epoch - best_epoch >= PATIENCE:
            report["stop_reason"] = "validation patience"
            break
        if perf_counter() - START + record["seconds"] > 32 * 60:
            report["stop_reason"] = "wall clock reserve for diagnostics and test inference"
            break
    model.load_state_dict(best)
    report.setdefault("stop_reason", "epoch limit")
    report["best_epoch"] = best_epoch
    counter, val_cache, count_report = fit_counter(model, tr, va, columns, min(24, MAX_EPOCHS), START + 42 * 60)
    specialized = counter_predictions(counter, val_cache, val_cache.rows)
    mix = combine(val_cache, specialized).double().sigmoid().cpu().numpy()
    pure = specialized.double().sigmoid().cpu().numpy()
    active = count_report["use_specialist"]
    final_val = mix if active else best_probs[:, 0]
    report["validation"] = metrics(yval, final_val)
    report["baseline_validation"] = metrics(yval, best_probs[:, 0])
    report["candidate_validation"] = metrics(yval, mix)
    count_report["disagreements"] = inspect_disagreements(out, model, counter, va, val_cache, specialized, columns)
    route = val_cache.route.cpu().numpy()
    count_report["numeric_rows"] = {
        name: metrics(yval[route], predictions[route])
        for name, predictions in (("baseline", best_probs[:, 0]), ("specialist", pure), ("combined", mix))
    }
    report["count_specialist"] = count_report
    report["by_type"] = {}
    for name, ix in val.groupby(columns["type"]).indices.items():
        numeric_ix = ix[route[ix]]
        report["by_type"][str(name)] = dict(
            **metrics(yval[ix], final_val[ix]), grammar_coverage=float(va.covered[ix].mean()),
            baseline_auc=metrics(yval[ix], best_probs[ix, 0])["auc"],
            candidate_auc=metrics(yval[ix], mix[ix])["auc"], numeric_rows=len(numeric_ix),
            specialist_auc_on_numeric=metrics(yval[numeric_ix], pure[numeric_ix])["auc"],
        )
    report["validation_diagnostics"] = dict(
        neural_branch=metrics(yval, best_probs[:, 2]),
        executor_on_parsed=metrics(yval[va.covered], best_probs[va.covered, 1]),
        fused_on_unparsed=metrics(yval[~va.covered], best_probs[~va.covered, 0]),
    )
    if len(va.paths) > 1:
        swapped = CountCache(model, va, columns, swap=True)
        swapped_scores = combine(swapped, counter_predictions(counter, swapped, swapped.rows)) if active else swapped.base
        report["validation_diagnostics"]["different_image"] = metrics(yval, swapped_scores.double().sigmoid().cpu().numpy())
        del swapped
    sample = np.sort(
        np.random.default_rng(SEED).choice(len(train), min(2048, len(train)), replace=False)
    )
    sample = torch.as_tensor(sample, device=device)
    report["baseline_train_diagnostic"] = metrics(
        tr.y[sample].cpu().numpy(), predict(model, tr, indices=sample)[:, 0]
    )
    del tr, va, val_cache
    test = pd.read_csv(root / "test.csv", dtype={"id": "string"})
    te = Split(test, "test", columns, files, vocab, types, device, encoder)
    if active:
        test_cache = CountCache(model, te, columns)
        test_logits = combine(test_cache, counter_predictions(counter, test_cache, test_cache.rows))
        pred = test_logits.double().sigmoid().cpu().numpy()
    else:
        pred = predict(model, te)[:, 0]
    if not np.isfinite(pred).all():
        raise ValueError("Non-finite submission scores")
    if not test.id.is_unique or test.id.isna().any() or len(pred) != len(test):
        raise ValueError("Invalid test IDs or submission size")
    pd.DataFrame({"id": test.id, "label": pred}).to_csv(out / "final_submission.csv", index=False)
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
