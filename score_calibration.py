"""Shrink program-family logit scales toward one shared scale on development scenes."""

import numpy as np
from scipy.optimize import minimize_scalar
from sklearn.metrics import roc_auc_score

from semantics import OPS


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


def nll(logits, labels):
    return np.logaddexp(0., (1. - 2. * labels) * logits)


def fit_scales(logits, labels, tags):
    common = float(minimize_scalar(lambda s: nll(s * logits, labels).sum(), bounds=(0.4, 2.5), method="bounded").x)
    scales = {}
    for tag in np.unique(tags):
        idx = tags == tag
        def loss(scale):
            return nll(scale * logits[idx], labels[idx]).sum() + 8. * (scale - common)**2
        scales[str(tag)] = float(minimize_scalar(loss, bounds=(0.4, 2.5), method="bounded").x)
    return dict(common=common, scales=scales)


def apply_scales(logits, tags, config):
    if not config["enabled"]:
        return logits
    scales = np.full(len(logits), config["common"], dtype=np.float64)
    for tag, value in config["scales"].items():
        scales[tags == tag] = value
    return logits * scales


def choose_scales(logits, labels, tags, scenes, seed):
    unique = np.unique(scenes)
    if len(unique) < 4:
        return dict(enabled=False, reason="fewer than four development scenes")
    folds = np.array_split(np.random.default_rng(seed).permutation(unique), 4)
    oof = np.empty(len(logits))
    for heldout in folds:
        check = np.isin(scenes, heldout)
        fitted = fit_scales(logits[~check], labels[~check], tags[~check])
        oof[check] = apply_scales(logits[check], tags[check], dict(enabled=True, **fitted))
    delta_auc = float(roc_auc_score(labels, oof) - roc_auc_score(labels, logits))
    delta_nll = float(np.mean(nll(oof, labels) - nll(logits, labels)))
    return dict(enabled=delta_auc > 0 and delta_nll < 0, oof_dev_auc_delta=delta_auc,
                oof_dev_log_loss_delta=delta_nll, folds=len(folds), **fit_scales(logits, labels, tags))
