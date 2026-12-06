import numpy as np
import torch
from torch.nn import functional as F
from .config import HALVE_LR_AT, LR, SCENES_PER_BATCH, TAIL_LR
from .slots import SlotGrounder


# Обучение зрительных ветвей на train + val
@torch.inference_mode()
def predict(model, data, indices=None, logits=False):
    model.eval()
    predictions = np.empty((len(data.frame) if indices is None else len(indices), 3), dtype=np.float64)
    batches = data.batches(SCENES_PER_BATCH) if indices is None else indices.split(SCENES_PER_BATCH)
    offset = 0
    for ix in batches:
        scores, _ = model(*data.inputs(ix))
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
    return loss


def fit_member(model, tr, rng, name, max_epochs):
    tune_backbone = isinstance(model, SlotGrounder)
    groups = model.parameters()
    if tune_backbone:
        groups = [{"params": [p for key, p in model.named_parameters() if not key.startswith("tail.")]},
                  {"params": model.tail.parameters(), "lr": TAIL_LR}]
    opt = torch.optim.AdamW(groups, lr=LR, weight_decay=0.001)
    for epoch in range(1, max_epochs + 1):
        if epoch in HALVE_LR_AT[name]:
            for group in opt.param_groups:
                group["lr"] *= 0.5
        model.train()
        for ix in tr.batches(SCENES_PER_BATCH, rng):
            opt.zero_grad(set_to_none=True)
            mirror = tune_backbone and rng.random() < 0.5
            loss = objective(model, tr, ix, mirror)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0, error_if_nonfinite=True)
            opt.step()
        print(f"{name}: epoch {epoch}/{max_epochs}", flush=True)
    model.eval()
