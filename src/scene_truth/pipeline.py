import os
from copy import deepcopy
from pathlib import Path
import random
import numpy as np
import pandas as pd
from scipy.special import expit
import torch
from .config import CALIBRATION, CROP_EPOCHS, DATA_ROOT, GROUPED_EPOCHS, LEGACY_EPOCHS, PATCH_SEED, SECOND_SEED, SEED, SLOT_EPOCHS, WORK
from .semantics import count_examples, mirror_caption
from .slots import SlotGrounder, image_encoder
from .data import ImageFiles, PatchGrounder, PatchView, Split, find_root, schema, training_vocabulary
from .counters import CountCache, fit_cached_counter, fit_grouped
from .training import fit_member
from .ensemble import apply_scales, program_families, score_split


# Финальное обучение на всех размеченных сценах train + val
def train_model():
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    torch.set_num_threads(min(4, os.cpu_count() or 1))
    torch.backends.cudnn.benchmark = False
    torch.use_deterministic_algorithms(True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    root = Path(DATA_ROOT) if DATA_ROOT is not None else find_root()
    val_csv = next((root / f for f in ("val.csv", "validation.csv") if (root / f).is_file()), None)
    if val_csv is None:
        raise FileNotFoundError(f"Для финального обучения нужен val.csv или validation.csv в {root}")
    files = ImageFiles(root)
    parts = []
    for name, path in (("train", root / "train.csv"), ("val", val_csv)):
        part = pd.read_csv(path, dtype={"id": "string"})
        fields = schema(part)
        if name == "train":
            cols = fields
        part = part.rename(columns={fields[k]: cols[k] for k in cols})
        if not part[cols["label"]].isin([0, 1]).all():
            raise ValueError(f"Invalid labels in {path.name}")
        # Разрешаем пути в исходной части до объединения: имена снимков могут повторяться.
        part[cols["image"]] = [str(files.locate(str(v), name).resolve()) for v in part[cols["image"]]]
        print(f"{name}: {len(part)} rows, {part[cols['image']].nunique()} scenes", flush=True)
        parts.append(part)
    fit = count_examples(pd.concat(parts, ignore_index=True), cols)
    captions = list(fit[cols["caption"]])
    vocab = training_vocabulary(captions + [mirror_caption(t) for t in captions])
    types = {tag: i + 1 for i, tag in enumerate(sorted(fit[cols["type"]].unique()))}
    encoder, tail = image_encoder(device)
    tr = Split(fit, "train", cols, files, vocab, types, device, encoder)
    members = []
    for size, seed in ((160, SEED), (224, SECOND_SEED)):
        if size == 224:
            tr.load_resolution(encoder, device, size)
        torch.manual_seed(seed)
        model = SlotGrounder(len(vocab) + 2, len(types) + 1, deepcopy(tail), image_size=size).to(device)
        fit_member(model, tr, np.random.default_rng(seed), size, SLOT_EPOCHS[size])
        cache = CountCache(model, tr, cols, fit=True)
        tr.banks.clear()
        legacy = fit_cached_counter(cache, LEGACY_EPOCHS[size])
        torch.manual_seed(seed + 1)
        grouped = fit_grouped(cache, GROUPED_EPOCHS)
        members.append((size, model, {"legacy": legacy, "grouped": grouped}))
        del cache
    torch.manual_seed(PATCH_SEED)
    crop = PatchGrounder(len(vocab) + 2, len(types) + 1).to(device)
    fit_member(crop, PatchView(tr), np.random.default_rng(PATCH_SEED), "crop", CROP_EPOCHS)
    return root, cols, files, vocab, types, device, encoder, members, crop



# Предсказание на test и запись единственного выходного файла
def make_submission(model):
    root, cols, files, vocab, types, device, encoder, members, crop = model
    test = pd.read_csv(root / "test.csv", dtype={"id": "string"})
    te = Split(test, "test", cols, files, vocab, types, device, encoder, mirror_eval=True)
    logits = score_split(te, cols, encoder, members, crop)
    probabilities = expit(apply_scales(logits, program_families(te.program.cpu().numpy()), CALIBRATION))
    if test.id.isna().any() or not test.id.is_unique or probabilities.shape != (len(test),):
        raise ValueError("Expected one prediction per unique test ID")
    if not np.isfinite(probabilities).all() or np.any((probabilities < 0) | (probabilities > 1)):
        raise ValueError("Invalid submission probabilities")
    path = WORK / "submission.csv"
    pd.DataFrame({"id": test.id, "label": probabilities}).to_csv(path, index=False)
    print(f"{path} ({len(test)} rows)")
