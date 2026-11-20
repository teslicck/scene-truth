"""Training entry point for the slot ensemble and scene-hypothesis experiments."""

import os
from time import perf_counter

START = perf_counter()
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

from collections import defaultdict
from copy import deepcopy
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
import torch
from torch.nn import functional as F
from torch.nn.utils.rnn import pad_sequence

from augment import mirror_caption
from run_outputs import metrics, write_submission
from scene_data import ImageFiles, find_root, schema, training_vocabulary
from semantics import OPS, clean, encode
from world_centers import fit_centers, propose_centers
from world_model import WorldModel, pack_scenes
from world_regions import extract_worlds


def resolve_paths(frame, columns, files, split):
    if frame[[columns["image"], columns["caption"]]].isna().any().any():
        raise ValueError(f"Missing images/captions in {split}")
    return [files.locate(str(v), split).resolve() for v in frame[columns["image"]]]


class SceneRows:
    def __init__(self, frame, paths, columns, center, vocab, device, split, clip=None):
        self.device = device
        self.paths = list(dict.fromkeys(paths))
        scene_id = {p: i for i, p in enumerate(self.paths)}
        self.groups = [[] for _ in self.paths]
        for row, p in enumerate(paths):
            self.groups[scene_id[p]].append(row)
        self.frame = frame.reset_index(drop=True)
        self.scenes = []
        for path, peaks in zip(self.paths, propose_centers(center, self.paths, device)):
            self.scenes.append(extract_worlds(path, peaks))
            if len(self.scenes) % 500 == 0:
                print(split, "parsed scenes", len(self.scenes), flush=True)
        self.clip_cache = clip.cache(self.scenes, split) if clip is not None else None
        self.programs, self.tokens = [], []
        captions = self.frame[columns["caption"]].tolist()
        for texts in [captions, [mirror_caption(t) for t in captions]]:
            self.programs.append(torch.tensor([encode(t) for t in texts], device=device))
            self.tokens.append(
                pad_sequence(
                    [torch.tensor([vocab.get(w, 1) for w in clean(t).split()] or [1]) for t in texts],
                    batch_first=True,
                ).to(device)
            )
        self.y = None
        self.constraints = {}
        self.unique = np.ones(len(frame), dtype=bool)
        if split != "test":
            labels = self.frame[columns["label"]].to_numpy(dtype=np.float64)
            if not np.isin(labels, [0, 1]).all():
                raise ValueError(f"Invalid binary labels in {split}")
            self.y = torch.tensor(labels, device=device)
            programs = self.programs[0].cpu().tolist()
            for rows in self.groups:
                seen, count_sets = set(), defaultdict(list)
                for r in rows:
                    op, k, *attrs = programs[r]
                    key = (tuple(programs[r]) if op else clean(captions[r]), int(labels[r]))
                    self.unique[r] = key not in seen
                    seen.add(key)
                    if self.unique[r] and OPS[op] in ("exists", "exact", "ge", "le"):
                        count_sets[tuple(attrs)].append((r, OPS[op], k, bool(labels[r])))
                for group in count_sets.values():
                    if len(group) > 1:
                        self.constraints[group[0][0]] = group

    def batches(self, batch_size, rng=None):
        order = np.arange(len(self.groups)) if rng is None else rng.permutation(len(self.groups))
        for start in range(0, len(order), batch_size):
            ids = order[start : start + batch_size]
            rows = np.concatenate([self.groups[i] for i in ids]).astype(np.int64)
            lookup = np.repeat(np.arange(len(ids)), [len(self.groups[i]) for i in ids])
            banks = [self.clip_cache[i] for i in ids] if self.clip_cache is not None else None
            packed = pack_scenes([self.scenes[i] for i in ids], self.device, banks)
            yield rows, torch.as_tensor(lookup, device=self.device), packed

    def summary(self):
        return dict(
            rows=len(self.frame),
            images=len(self.paths),
            grammar_coverage=(self.programs[0][:, 0] != 0).float().mean().item(),
            ambiguous_images=sum(any(len(g) > 1 for g in s.groups) for s in self.scenes),
            empty_images=sum(not s.patches for s in self.scenes),
            max_candidates=max(map(lambda s: len(s.patches), self.scenes)),
        )


def joint_count_loss(data, rows, mass):
    values = np.arange(mass.shape[1])
    positions, allowed = [], []
    for pos, row in enumerate(rows):
        group = data.constraints.get(row)
        if group:
            mask = np.ones(len(values), bool)
            for _, op, k, label in group:
                event = {"exists": values > 0, "exact": values == k, "ge": values >= k, "le": values <= k}[op]
                mask &= event if label else ~event
            if mask.any():
                positions.append(pos)
                allowed.append(mask)
    if not positions:
        return mass.new_zeros(())
    ok = torch.as_tensor(np.stack(allowed), device=mass.device)
    return -(mass[positions] * ok).sum(1).clamp_min(1e-12).log().mean()


def fit_epoch(model, data, opt, batch_size, rng, epoch):
    model.train()
    losses = []
    for rows, lookup, packed in data.batches(batch_size, rng):
        mirror = int(rng.random() < 0.5)
        prog = data.programs[mirror][rows]
        pred, per_world, w, mass, recon, backup = model(
            packed, lookup, prog, data.tokens[mirror][rows], bool(mirror)
        )
        y = data.y[rows]
        unique = torch.as_tensor(data.unique[rows], device=y.device)
        # Start with existence and plain counts, retaining a gradient for other captions.
        basic = (prog[:, 0] >= OPS.index("exists")) & (prog[:, 0] <= OPS.index("le")) & (prog[:, 2] == 0)
        row_weight = unique * (torch.where(basic, 1.0, 0.35) if epoch < 3 else 1.0)
        loss = (
            F.binary_cross_entropy(pred, y, reduction="none") * row_weight
        ).sum() / row_weight.sum().clamp_min(1)
        # Training-only posterior: observed statements identify useful visual parses.
        # Compute each scene's evidence from its own distinct original captions.
        with torch.no_grad():
            log_likelihood = torch.where(y[:, None] > 0, per_world.log(), torch.log1p(-per_world))
            joint = torch.stack(
                [(log_likelihood[lookup == i] * unique[lookup == i, None]).sum(0) for i in range(len(w))]
            )
            posterior = (w.clamp_min(1e-300).log().masked_fill(w == 0, -torch.inf) + joint).softmax(-1)
        teacher = -(posterior * w.clamp_min(1e-300).log()).sum(1).mean()
        logit = torch.logit(pred)
        pos, neg = logit[(y == 1) & unique], logit[(y == 0) & unique]
        rank = (
            F.softplus(neg[None, :] - pos[:, None]).mean()
            if pos.numel() and neg.numel()
            else pred.new_zeros(())
        )
        loss = (
            loss
            + 0.25 * teacher
            + 0.2 * rank
            + 0.25 * joint_count_loss(data, rows, mass)
            + 0.4 * recon
            + 0.12 * F.binary_cross_entropy(backup, y)
        )
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 4.0, error_if_nonfinite=True)
        opt.step()
        losses.append(loss.detach())
    return torch.stack(losses).mean().item()


@torch.inference_mode()
def evaluate(model, data, batch_size, diagnose=False):
    model.eval()
    predictions = np.empty((len(data.frame), 3 if diagnose else 2), np.float64)
    for rows, lookup, packed in data.batches(batch_size):
        pred, per_world, weights, *_ = model(packed, lookup, data.programs[0][rows], data.tokens[0][rows])
        # topk returns worlds in descending visual score, including the top-1 ablation.
        predictions[rows, :2] = torch.stack((pred, per_world[:, 0]), 1).cpu().numpy()
        if diagnose:
            # Upper diagnostic on the development split only; these scores never select checkpoints.
            labels = data.y[rows]
            likelihood = torch.where(labels[:, None] > 0, per_world.log(), torch.log1p(-per_world))
            for i, prior in enumerate(weights):
                use = lookup == i
                best = likelihood[use].sum(0).masked_fill(prior == 0, -torch.inf).argmax()
                predictions[rows[use.cpu().numpy()], 2] = per_world[use, best].cpu().numpy()
    if not np.isfinite(predictions).all():
        raise ValueError("Non-finite model output")
    return predictions


def ranking_errors(y, p):
    negatives = np.sort(p[y == 0])
    left = np.searchsorted(negatives, p[y == 1], side="left")
    right = np.searchsorted(negatives, p[y == 1], side="right")
    return dict(inversions=int((len(negatives) - right).sum()), ties=int((right - left).sum()))


def main():
    variant = os.getenv("SCENE_EXPERIMENT", "012").upper()
    if variant == "012":
        from train_012 import run
        return run(START)
    if variant == "011":
        from train_011 import run
        return run(START)
    if variant == "008":
        from train_008 import main as run_008
        return run_008()
    if variant not in {"009", "010C"}:
        raise ValueError("SCENE_EXPERIMENT must be 012, 011, 010C, 009 or 008")
    experiment = "010c-clip-scene-hypotheses" if variant == "010C" else "009-scene-hypotheses"
    seed = int(os.getenv("SCENE_SEED", "42"))
    epochs = int(os.getenv("SCENE_EPOCHS", "36"))
    center_epochs = int(os.getenv("SCENE_CENTER_EPOCHS", "5"))
    batch_size = int(os.getenv("SCENE_BATCH", "8"))
    width = int(os.getenv("SCENE_BEAM", "8"))
    if min(epochs, center_epochs, batch_size, width) < 1:
        raise ValueError("Epochs, beam width and scene batch size must be positive")
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.set_num_threads(min(4, os.cpu_count() or 1))
    torch.backends.cudnn.benchmark = False
    torch.use_deterministic_algorithms(True)
    rng = np.random.default_rng(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out = Path(os.getenv("EXPERIMENT_OUTPUT", "."))
    out.mkdir(parents=True, exist_ok=True)
    root = Path(os.environ["SCENE_DATA_ROOT"]) if "SCENE_DATA_ROOT" in os.environ else find_root()
    train = pd.read_csv(root / "train.csv", dtype={"id": "string"})
    val_path = next(root / n for n in ("val.csv", "validation.csv") if (root / n).exists())
    val = pd.read_csv(val_path, dtype={"id": "string"})
    cols, files = schema(train), ImageFiles(root)
    paths = resolve_paths(train, cols, files, "train")
    val_paths = resolve_paths(val, cols, files, "val")
    unique_paths = list(dict.fromkeys(paths))
    if set(paths) & set(val_paths) or len(unique_paths) < 2:
        raise ValueError("Need disjoint train/val images and at least two training scenes")
    holdout_ids = rng.permutation(len(unique_paths))[: max(1, round(0.08 * len(unique_paths)))]
    holdout = {unique_paths[i] for i in holdout_ids}
    inside = np.array([p not in holdout for p in paths])
    train_paths = [p for p in paths if p not in holdout]
    dev_paths = [p for p in paths if p in holdout]
    texts = train.loc[inside, cols["caption"]].tolist()
    vocab = training_vocabulary(texts + [mirror_caption(t) for t in texts])
    print(
        experiment,
        device,
        "train images",
        len(unique_paths) - len(holdout),
        "development",
        len(holdout),
        flush=True,
    )
    clip = None
    if variant == "010C":
        from clip_candidates import CandidateCLIP
        clip_batch = int(os.getenv("SCENE_CLIP_BATCH", "64"))
        if clip_batch < 1:
            raise ValueError("SCENE_CLIP_BATCH must be positive")
        clip = CandidateCLIP(vocab, device, clip_batch)
        print("Frozen CLIP:", clip.metadata, flush=True)
    clip_dim = clip.feature_dim if clip is not None else 0
    clip_info = clip.metadata if clip is not None else None
    center = fit_centers(list(dict.fromkeys(train_paths)), device, center_epochs, rng)
    tr = SceneRows(train.loc[inside], train_paths, cols, center, vocab, device, "train", clip)
    dev = SceneRows(train.loc[~inside], dev_paths, cols, center, vocab, device, "development", clip)
    model = WorldModel(len(vocab) + 2, width, clip_dim=clip_dim).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.0008, weight_decay=0.001)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="max", patience=2, factor=0.5)
    best, best_epoch, best_state, history = -np.inf, 0, None, []
    for epoch in range(1, epochs + 1):
        tick = perf_counter()
        loss = fit_epoch(model, tr, optimizer, batch_size, rng, epoch)
        pred = evaluate(model, dev, batch_size)[:, 0]
        result = metrics(dev.y.cpu().numpy(), pred)
        score = result["auc"] if result["auc"] is not None else -result["log_loss"]
        history.append(
            dict(epoch=epoch, train_loss=loss, development=result, seconds=round(perf_counter() - tick, 2))
        )
        print(history[-1], flush=True)
        scheduler.step(score)
        if score > best:
            best, best_epoch, best_state = score, epoch, deepcopy(model.state_dict())
        if epoch - best_epoch >= 8:
            break
    model.load_state_dict(best_state)
    torch.save(
        {
            "world_model": {k: v.detach().cpu() for k, v in best_state.items()},
            "center_model": {k: v.detach().cpu() for k, v in center.state_dict().items()},
            "vocabulary": vocab,
            "experiment": experiment,
            "clip_dim": clip_dim,
            "clip": clip_info,
            "beam_width": width,
            "seed": seed,
            "best_epoch": best_epoch,
        },
        out / "best_model.pt",
    )
    dev_result = evaluate(model, dev, batch_size, diagnose=True)
    dev_comparison = {
        name: metrics(dev.y.cpu().numpy(), dev_result[:, i])
        for i, name in enumerate(("mixture", "visual_top1", "label_selected_world_diagnostic"))
    }
    train_stats, dev_stats = tr.summary(), dev.summary()
    del tr, dev, best_state
    va = SceneRows(val, val_paths, cols, center, vocab, device, "val", clip)
    scores = evaluate(model, va, batch_size)
    val_stats = va.summary()
    yval = va.y.cpu().numpy()
    validation = metrics(yval, scores[:, 0])
    cols_out = [k for k in ("id", cols["image"], cols["type"], cols["label"]) if k in val]
    rows = val[cols_out].copy()
    for i, name in enumerate(("mixture", "top1")):
        rows[f"logit_{name}"] = np.log(scores[:, i]) - np.log1p(-scores[:, i])
    rows.to_csv(out / "validation_logits.csv", index=False)
    by_type = {
        str(k): metrics(yval[ix], scores[ix, 0]) for k, ix in val.groupby(cols["type"]).indices.items()
    }
    del va
    test = pd.read_csv(root / "test.csv", dtype={"id": "string"})
    te = SceneRows(test, resolve_paths(test, cols, files, "test"), cols, center, vocab, device, "test", clip)
    result = evaluate(model, te, batch_size)[:, 0]
    kaggle_work = Path("/kaggle/working")
    submission = write_submission(test.id, result, out, kaggle_work if kaggle_work.is_dir() else out)
    elapsed = perf_counter() - START
    report = dict(
        experiment=experiment,
        run=datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ") + "-" + uuid.uuid4().hex[:8],
        code_commit=os.getenv("EXPERIMENT_COMMIT"),
        architecture=("RGB proposals + learned centers, ranked local layouts and symbolic world mixture"
                      + (" + frozen CLIP ViT-B/16 crop and attribute features" if clip is not None else "")),
        clip=clip_info,
        fit_split="train excluding 8% development scenes",
        seed=seed,
        beam_width=width,
        scenes_per_batch=batch_size,
        max_epochs=epochs,
        center_epochs=center_epochs,
        learning_rate=0.0008,
        best_epoch=best_epoch,
        history=history,
        train_data=train_stats,
        development_data=dev_stats,
        development_world_comparison=dev_comparison,
        val_data=val_stats,
        shared_train_val_image_paths=0,
        validation=validation,
        top1_validation=metrics(yval, scores[:, 1]),
        by_type=by_type,
        validation_ranking_errors=ranking_errors(yval, scores[:, 0]),
        validation_logits_file="validation_logits.csv",
        checkpoint_file="best_model.pt",
        submission=submission,
        runtime_seconds=round(elapsed, 2),
        within_50_minutes=elapsed <= 3000,
        device=torch.cuda.get_device_name() if device.type == "cuda" else "cpu",
        peak_vram_mib=torch.cuda.max_memory_allocated() / 2**20 if device.type == "cuda" else None,
        versions=dict(
            python=platform.python_version(),
            torch=str(torch.__version__),
            numpy=np.__version__,
            pandas=pd.__version__,
            pillow=PIL.__version__,
            scipy=scipy.__version__,
            sklearn=sklearn.__version__,
        ),
    )
    (out / "report.json").write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf8")
    print(experiment, "validation", validation, "seconds", round(elapsed), "output", out, flush=True)


if __name__ == "__main__":
    main()
