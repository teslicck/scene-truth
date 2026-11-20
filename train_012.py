"""Experiment 012. Train D, freeze its image features, train S, select the mixture on separate scenes."""

from collections import defaultdict
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import random
import re
from time import perf_counter
import uuid
import zipfile

import numpy as np
import pandas as pd
from scipy.special import expit
from sklearn.metrics import roc_auc_score
import torch
from torch.nn import functional as F
from torch.nn.utils.rnn import pad_sequence

from run_outputs import metrics, write_submission
from scene_data import ImageFiles, find_root, schema, training_vocabulary
from semantics import OPS, clean, encode, parse, structure
from train import joint_count_loss, ranking_errors, resolve_paths
from twin_model import TwinDiscriminator, backbone, cache_pyramid, pair_loss, pool_regions
from twin_pairs import TwinMatcher, gold_partners, matching_stats
from world_centers import fit_centers, propose_centers
from world_model import WorldModel, pack_scenes
from world_regions import extract_worlds


ALPHAS = (0., .125, .25, .5, 1.)
NAMES = ("D_single", "D", "S_single", "S")


def split_scenes(paths, rng):
    unique = list(dict.fromkeys(paths))
    if len(unique) < 5:
        raise ValueError("012 requires at least five training scenes")
    order = rng.permutation(len(unique))
    n = max(1, round(.08 * len(order)))
    outer = max(1, round(.12 * len(order)))
    groups = np.split(order, (n, 2 * n, 2 * n + outer))
    assigned = {unique[i]: key for key, indices in zip(("epoch", "mix", "outer", "fit"), groups) for i in indices}
    return np.array([assigned[p] for p in paths])


class Rows:
    def __init__(self, frame, paths, cols, vocab, matcher, device, training=False):
        self.paths = list(dict.fromkeys(paths))
        groups = defaultdict(list)
        for row, path in enumerate(paths):
            groups[path].append(row)
        self.groups = list(groups.values())
        self.device = device
        self.auto = matcher.predict(frame, cols)
        self.other = gold_partners(frame, cols) if training else self.auto
        texts = frame[cols["caption"]]
        self.program = torch.tensor([encode(s) for s in texts], device=device)
        self.tokens = pad_sequence([torch.tensor([vocab.get(w, 1) for w in clean(s).split()] or [1])
                                    for s in texts], batch_first=True).to(device)
        self.y = None
        self.constraints = {}
        if training:
            labels = frame[cols["label"]].to_numpy(dtype=float)
            if not np.isin(labels, [0, 1]).all():
                raise ValueError("Invalid training labels")
            self.y = torch.tensor(labels, device=device)
            programs = self.program.cpu().tolist()
            for rows in self.groups:
                by_predicate = defaultdict(list)
                for r in rows:
                    op, k, *predicate = programs[r]
                    if OPS[op] in ("exists", "exact", "ge", "le"):
                        by_predicate[tuple(predicate)].append((r, OPS[op], k, bool(labels[r])))
                self.constraints.update({g[0][0]: g for g in by_predicate.values()})

    def batches(self, size, rng=None):
        order = np.arange(len(self.paths)) if rng is None else rng.permutation(len(self.paths))
        for start in range(0, len(order), size):
            ids = order[start:start + size]
            rows = np.concatenate([self.groups[i] for i in ids])
            local = {r: j for j, r in enumerate(rows)}
            twin = [local.get(self.other[r], j) for j, r in enumerate(rows)]
            lookup = np.repeat(np.arange(len(ids)), [len(self.groups[i]) for i in ids])
            yield ids, rows, torch.tensor(lookup, device=self.device), torch.tensor(twin, device=self.device)

    def features(self, ids):
        return [v[ids].to(self.device, dtype=torch.float32) for v in self.banks]

    @torch.no_grad()
    def prepare_worlds(self, center, direct, batch):
        direct.eval()
        self.scenes = [extract_worlds(p, peaks) for p, peaks in
                       zip(self.paths, propose_centers(center, self.paths, self.device), strict=True)]
        self.rois = []
        for start in range(0, len(self.paths), batch):
            ids = np.arange(start, min(start + batch, len(self.paths)))
            # ROI features are cached once on the host. Native CPU ROIAlign is deterministic
            # and does not require the CUDA/Inductor JIT in an offline notebook.
            high = direct.pyramid(self.features(ids))[0].cpu()
            for roi in pool_regions(high, [self.scenes[i].boxes for i in ids]):
                self.rois.append(roi.cpu().half())

    def packed(self, ids):
        fields = pack_scenes([self.scenes[i] for i in ids], self.device)
        bank = torch.cat([self.rois[ids[0]].new_zeros(1, 384), *[self.rois[i] for i in ids]])
        return (*fields, bank.to(self.device))


def structural(model, data, ids, rows, lookup, twin):
    program = data.program[rows]
    prob, per_world, prior, mass, recon, _ = model(data.packed(ids), lookup, program, data.tokens[rows])
    unary = torch.logit(prob)
    ix = torch.arange(len(rows), device=twin.device)
    covered = program[:, 0] != 0
    eligible = covered & covered[twin]
    effective = torch.where(eligible, twin, ix)
    margin = torch.where(effective != ix, unary - unary[effective], unary)
    return unary, margin, covered, eligible, effective, per_world, prior, mass, recon


def world_teacher(per_world, prior, lookup, labels, covered):
    with torch.no_grad():
        log_lik = torch.where(labels[:, None].bool(), per_world.log(), torch.log1p(-per_world))
        evidence = torch.stack([(log_lik * (covered & (lookup == i))[:, None]).sum(0) for i in range(len(prior))])
        posterior = (prior.log() + evidence).softmax(1)
    return -(posterior * prior.clamp_min(1e-300).log()).sum(1).mean()


def step(branch, model, data, item, weight):
    ids, rows, lookup, twin = item
    if branch == "D":
        single, score, mass = model(data.features(ids), lookup, data.program[rows], data.tokens[rows], twin)
        if weight is None:
            return single, score
        y = data.y[rows]
        return (pair_loss(score, twin, y, weight) + .5 * F.binary_cross_entropy_with_logits(single, y)
                + .25 * joint_count_loss(data, rows, mass))
    single, score, covered, eligible, twin, worlds, prior, mass, recon = structural(model, data, *item)
    if weight is None:
        backup = torch.as_tensor(data.direct[rows], device=score.device)
        return torch.where(covered, single, backup[:, 0]), torch.where(eligible, score, backup[:, 1])
    y = data.y[rows]
    bce = F.binary_cross_entropy_with_logits(single, y, reduction="none")
    return (pair_loss(score, twin, y, weight) + (bce * covered).sum() / covered.sum().clamp_min(1)
            + .25 * joint_count_loss(data, rows, mass) + .4 * recon
            + .25 * world_teacher(worlds, prior, lookup, y, covered))


@torch.no_grad()
def predict(branch, model, data, batch):
    model.eval()
    result = np.empty((len(data.other), 2), np.float64)
    for item in data.batches(batch):
        result[item[1]] = torch.stack(step(branch, model, data, item, None), 1).cpu().numpy()
    if not np.isfinite(result).all():
        raise ValueError(f"Non-finite {branch} logits")
    return result


def train_stage(branch, model, fit, dev, dev_y, epochs, batch, rng, rank_weight):
    params = model.parameters()
    if branch == "D":
        params = [{"params": model.tail.parameters(), "lr": 2.5e-5},
                  {"params": [p for name, p in model.named_parameters() if not name.startswith("tail.")]}]
    opt = torch.optim.AdamW(params, lr=.0008, weight_decay=.001)
    schedule = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, mode="max", patience=2, factor=.5)
    best, best_epoch, state, history = -np.inf, 0, None, []
    for epoch in range(1, epochs + 1):
        tick = perf_counter()
        model.train()
        losses = []
        for item in fit.batches(batch, rng):
            opt.zero_grad(set_to_none=True)
            loss = step(branch, model, fit, item, rank_weight)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 4., error_if_nonfinite=True)
            opt.step()
            losses.append(loss.detach())
        pred = predict(branch, model, dev, batch)[:, 1]
        stat = metrics(dev_y, expit(pred))
        score = stat["auc"] if stat["auc"] is not None else -stat["log_loss"]
        history.append(dict(epoch=epoch, loss=torch.stack(losses).mean().item(),
                            development=stat, seconds=round(perf_counter() - tick, 2)))
        print(branch, history[-1], flush=True)
        schedule.step(score)
        if score > best:
            best, best_epoch = score, epoch
            state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        if epoch - best_epoch >= 6:
            break
    model.load_state_dict(state)
    return dict(best_epoch=best_epoch, history=history)


def paraphrases(texts, seen):
    # Label-preserving changes verified by exact equality of the full semantic program.
    result, changed = [], []
    for t in texts:
        original = parse(t)
        body = re.sub(r"^(there (?:is|are)|the scene contains) ", "", clean(t))
        options = ["in this picture " + body, body + " in this picture", t + " in the image"]
        for pattern, direction in [(r"more (.+) than (.+)", "greater than"),
                                   (r"fewer (.+) than (.+)", "less than"),
                                   (r"as many (.+) as (.+)", "equal to")]:
            match = re.fullmatch(pattern, body)
            if match:
                options.insert(0, f"the number of {match[1]} is {direction} the number of {match[2]}")
        if clean(t).startswith(("there is ", "there are ")):
            verb = " is present" if clean(t).startswith("there is ") else " are present"
            options.insert(0, body + verb)
        alt = next((s for s in options if original and structure(s) not in seen and parse(s) == original), t)
        result.append(alt)
        changed.append(alt != t)
    return result, np.array(changed)


def evaluate_split(frame, paths, cols, vocab, matcher, device, prefix, direct, center, world, batch, seen=None):
    # Bound RAM on the larger test split. All rows of a scene stay in the same chunk.
    groups = defaultdict(list)
    for i, path in enumerate(paths):
        groups[path].append(i)
    scene_rows = list(groups.values())
    preds = np.empty((len(frame), 4), np.float64)
    stress = np.full_like(preds, np.nan) if seen is not None else None
    changed = np.zeros(len(frame), bool)
    for start in range(0, len(groups), 128):
        ix = np.concatenate(scene_rows[start:start + 128])
        part = frame.iloc[ix].reset_index(drop=True)
        path_part = [paths[i] for i in ix]
        rows = Rows(part, path_part, cols, vocab, matcher, device)
        rows.banks = cache_pyramid(rows.paths, prefix, device)
        rows.direct = predict("D", direct, rows, batch)
        rows.prepare_worlds(center, direct, batch)
        preds[ix] = np.column_stack((rows.direct, predict("S", world, rows, batch)))
        if seen is not None:
            alt, changed[ix] = paraphrases(part[cols["caption"]], seen)
            part[cols["caption"]] = alt
            probe = Rows(part, path_part, cols, vocab, matcher, device)
            probe.banks, probe.scenes, probe.rois = rows.banks, rows.scenes, rows.rois
            probe.direct = predict("D", direct, probe, batch)
            stress[ix] = np.column_stack((probe.direct, predict("S", world, probe, batch)))
    return preds, stress, changed


def blend(pred, alpha):
    return (1 - alpha) * pred[:, 1] + alpha * pred[:, 3]


def choose_alpha(y, pred):
    scores = [metrics(y, expit(blend(pred, a))) for a in ALPHAS]
    def criterion(i):
        s = scores[i]
        return s["auc"] if s["auc"] is not None else -s["log_loss"]
    return ALPHAS[max(range(len(scores)), key=criterion)], dict(zip(map(str, ALPHAS), scores))


def routing_stats(frame, cols, auto):
    known = np.fromiter((parse(t) is not None for t in frame[cols["caption"]]), bool, len(frame))
    usable = known & ((auto < 0) | known[auto.clip(0)])
    return dict(rows=len(frame), scenes=int(frame[cols["image"]].nunique()), parsed_rows=int(known.sum()),
                structural_rows=int(usable.sum()), direct_fallback_rows=int((~usable).sum()))


def diagnostics(frame, cols, matcher, pred, alpha):
    y = frame[cols["label"]].to_numpy(dtype=float)
    auto = matcher.predict(frame, cols)
    gold = gold_partners(frame, cols)
    selected = blend(pred, alpha)
    positive = np.flatnonzero((gold >= 0) & (y == 1))
    negative = gold[positive]
    margins = pred[positive, 1] - pred[negative, 1]
    out = {}
    posthoc = pred[:, 0].copy()
    found = auto >= 0
    posthoc[found] -= pred[auto[found], 0]
    for name, logits in [*zip(NAMES, pred.T), ("D_single_autopair", posthoc), ("selected", selected)]:
        delta = logits[positive] - logits[negative]
        prob = expit(logits)
        out[name] = dict(**metrics(y, prob), **ranking_errors(y, prob), pair_errors=int((delta < 0).sum()),
                         pair_ties=int((delta == 0).sum()), fixed_vs_D=int(((delta > 0) & (margins <= 0)).sum()),
                         broken_vs_D=int(((delta <= 0) & (margins > 0)).sum()))
    kinds = {str(k): metrics(y[ix], expit(selected[ix])) for k, ix in frame.groupby(cols["type"]).indices.items()}
    wrong = (selected[positive] <= selected[negative])
    errors = [dict(true_id=str(frame.id.iloc[a]), false_id=str(frame.id.iloc[b]),
                   category=str(frame[cols["type"]].iloc[a]), D=float(pred[a, 1] - pred[b, 1]),
                   S=float(pred[a, 3] - pred[b, 3]), selected=float(selected[a] - selected[b]))
              for a, b in zip(positive[wrong], negative[wrong])]
    errors.sort(key=lambda e: e["selected"])
    return dict(matching=matching_stats(auto, gold), routing=routing_stats(frame, cols, auto), branches=out, by_category=kinds,
                worst_twin_errors=errors[:50])


def bootstrap(frame, cols, pred, alpha, seed):
    groups = list(frame.groupby(cols["image"], sort=False).indices.values())
    y = frame[cols["label"]].to_numpy()
    a, b = expit(pred[:, 1]), expit(blend(pred, alpha))
    rng = np.random.default_rng(seed)
    differences = []
    for _ in range(200):
        ix = np.concatenate([groups[i] for i in rng.integers(len(groups), size=len(groups))])
        if len(np.unique(y[ix])) == 2:
            differences.append(roc_auc_score(y[ix], b[ix]) - roc_auc_score(y[ix], a[ix]))
    return dict(replicates=len(differences), delta_auc_interval_95=(
        np.quantile(differences, [.025, .975]).tolist() if differences else None))


def export(frame, cols, matcher, pred, alpha, path):
    other = matcher.predict(frame, cols)
    keep = [k for k in ("id", cols["image"], "level", cols["type"], cols["caption"], cols["label"], "pair_id") if k in frame]
    table = frame[keep].copy()
    table["auto_twin_id"] = frame.id.iloc[other.clip(0)].where(other >= 0).to_numpy()
    for name, z in zip(NAMES, pred.T):
        table["logit_" + name] = z
    table["logit_selected"] = blend(pred, alpha)
    table.to_csv(path, index=False)


def run(start):
    seed = int(os.getenv("SCENE_SEED", "42"))
    d_epochs = int(os.getenv("SCENE_D_EPOCHS", os.getenv("SCENE_EPOCHS", "20")))
    s_epochs = int(os.getenv("SCENE_S_EPOCHS", os.getenv("SCENE_EPOCHS", "14")))
    c_epochs = int(os.getenv("SCENE_CENTER_EPOCHS", "3"))
    batch = int(os.getenv("SCENE_BATCH", "8"))
    beam = int(os.getenv("SCENE_BEAM", "8"))
    rank_weight = float(os.getenv("SCENE_RANK_WEIGHT", ".2"))
    if min(d_epochs, s_epochs, c_epochs, batch, beam) < 1 or not np.isfinite(rank_weight) or rank_weight < 0:
        raise ValueError("Invalid settings for experiment 012")
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.set_num_threads(min(4, os.cpu_count() or 1))
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.use_deterministic_algorithms(True)
    rng = np.random.default_rng(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    root = Path(os.environ["SCENE_DATA_ROOT"]) if "SCENE_DATA_ROOT" in os.environ else find_root()
    out = Path(os.getenv("EXPERIMENT_OUTPUT", "."))
    out.mkdir(parents=True, exist_ok=True)
    def read(path):
        return pd.read_csv(path, dtype={"id": "string", "pair_id": "string", "level": "string"})
    raw = read(root / "train.csv")
    cols, files = schema(raw), ImageFiles(root)
    if not {"level", "pair_id"} <= set(raw.columns):
        raise ValueError("012 needs training columns level and pair_id to supervise the twin matcher")
    paths = resolve_paths(raw, cols, files, "train")
    assigned = split_scenes(paths, rng)
    def subset(key):
        mask = assigned == key
        return raw.loc[mask].reset_index(drop=True), [p for p, ok in zip(paths, mask) if ok]
    fit_frame, fit_paths = subset("fit")
    dev_frame, dev_paths = subset("epoch")
    vocab = training_vocabulary(fit_frame[cols["caption"]])
    seen = {structure(t) for t in fit_frame[cols["caption"]]}
    matcher = TwinMatcher.fit(fit_frame, cols)
    fit = Rows(fit_frame, fit_paths, cols, vocab, matcher, device, training=True)
    if not (fit.other >= 0).any():
        raise ValueError("No complete opposite-label training twins; check pair_id, level and category")
    dev = Rows(dev_frame, dev_paths, cols, vocab, matcher, device)
    prefix, tail = backbone(device)
    numeric_thresholds = fit.program[(fit.program[:, 0] >= OPS.index("exists")) &
                                     (fit.program[:, 0] <= OPS.index("le")), 1]
    max_exact = max(24, int(numeric_thresholds.max()) if numeric_thresholds.numel() else 0)
    direct = TwinDiscriminator(len(vocab) + 2, tail, max_exact).to(device)
    report = dict(experiment="012-paired-visual-worlds", run=datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
                  + "-" + uuid.uuid4().hex[:8], code_commit=os.getenv("EXPERIMENT_COMMIT"), seed=seed,
                  scenes={k: len(set(subset(k)[1])) for k in ("fit", "epoch", "mix", "outer")},
                  training_gold=matching_stats(fit.other), edit_rules=len(matcher.rules), rank_weight=rank_weight,
                  max_epochs=dict(D=d_epochs, S=s_epochs, center=c_epochs), beam=beam, scene_batch=batch,
                  count_max_exact=max_exact, device=torch.cuda.get_device_name() if device.type == "cuda" else "cpu",
                  torch_version=str(torch.__version__))
    print("012", report["scenes"], report["device"], "matching rules", len(matcher.rules), flush=True)
    for data in (fit, dev):
        data.banks = cache_pyramid(data.paths, prefix, device)
    dev_y = dev_frame[cols["label"]].to_numpy(dtype=float)
    report["D"] = train_stage("D", direct, fit, dev, dev_y, d_epochs, batch, rng, rank_weight)
    direct.eval().requires_grad_(False)
    center = fit_centers(fit.paths, device, c_epochs, rng)
    for data in (fit, dev):
        if data is dev:
            data.direct = predict("D", direct, data, batch)
        data.prepare_worlds(center, direct, batch)
        del data.banks
    world = WorldModel(len(vocab) + 2, width=beam, roi_dim=384).to(device)
    report["S"] = train_stage("S", world, fit, dev, dev_y, s_epochs, batch, rng, rank_weight)
    del fit, dev, data
    def evaluate(frame, resolved, stress=None):
        return evaluate_split(frame, resolved, cols, vocab, matcher, device, prefix, direct, center, world, batch, stress)
    mix_frame, mix_paths = subset("mix")
    mix, _, _ = evaluate(mix_frame, mix_paths)
    alpha, report["alpha_grid"] = choose_alpha(mix_frame[cols["label"]].to_numpy(), mix)
    report["alpha"] = alpha
    export(mix_frame, cols, matcher, mix, alpha, out / "mixture_logits.csv")
    torch.save(dict(experiment=report["experiment"], vocabulary=vocab, rules=sorted(matcher.rules), alpha=alpha,
                    max_exact=max_exact, beam=beam, prefix=prefix.state_dict(), D=direct.state_dict(),
                    S=world.state_dict(), centers=center.state_dict()), out / "best_model.pt")
    outer, outer_paths = subset("outer")
    pred, stress, changed = evaluate(outer, outer_paths, seen)
    report["outer"] = diagnostics(outer, cols, matcher, pred, alpha)
    report["outer"]["bootstrap_vs_D"] = bootstrap(outer, cols, pred, alpha, seed + 1)
    outer_y = outer[cols["label"]].to_numpy()
    report["outer"]["unseen_wording_probe"] = dict(changed=int(changed.sum()),
        original=metrics(outer_y[changed], expit(blend(pred, alpha)[changed])),
        rewritten=metrics(outer_y[changed], expit(blend(stress, alpha)[changed])))
    export(outer, cols, matcher, pred, alpha, out / "outer_logits.csv")
    val = read(next(root / n for n in ("val.csv", "validation.csv") if (root / n).is_file()))
    val_paths = resolve_paths(val, cols, files, "val")
    if set(paths) & set(val_paths):
        raise ValueError("Official validation overlaps the training scenes")
    pred, _, _ = evaluate(val, val_paths)
    report["official_validation"] = diagnostics(val, cols, matcher, pred, alpha)
    report["validation"] = report["official_validation"]["branches"]["selected"]
    export(val, cols, matcher, pred, alpha, out / "validation_logits.csv")
    tick = perf_counter()
    test = read(root / "test.csv").drop(columns=[cols["label"], "pair_id"], errors="ignore")
    sample_path = root / "sample_submission.csv"
    if sample_path.is_file():
        sample_ids = pd.read_csv(sample_path, dtype={"id": "string"}, usecols=["id"]).id
        if not sample_ids.is_unique or set(sample_ids) != set(test.id):
            raise ValueError("Test IDs differ from sample_submission.csv")
    test_paths = resolve_paths(test, cols, files, "test")
    if set(test_paths) & (set(paths) | set(val_paths)):
        raise ValueError("Test scenes overlap training or validation")
    pred, _, _ = evaluate(test, test_paths)
    export(test, cols, matcher, pred, alpha, out / "test_logits.csv")
    test_partners = matcher.predict(test, cols)
    report["test_matcher"] = matching_stats(test_partners)
    report["test_routing"] = routing_stats(test, cols, test_partners)
    destination = Path("/kaggle/working")
    report["submission"] = write_submission(test.id, expit(blend(pred, alpha)), out,
                                            destination if destination.is_dir() else out)
    report["test_seconds"] = round(perf_counter() - tick, 2)
    report["runtime_seconds"] = round(perf_counter() - start, 2)
    report["within_50_minutes"] = report["runtime_seconds"] <= 3000
    (out / "report.json").write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf8")
    with zipfile.ZipFile(out / "012-results.zip", "w", zipfile.ZIP_DEFLATED) as archive:
        for path in sorted(out.glob("*_logits.csv")) + [out / "report.json", out / "final_submission.csv"]:
            archive.write(path, path.name)
    print("012", "alpha", alpha, "validation", report["validation"], "results", out, flush=True)
