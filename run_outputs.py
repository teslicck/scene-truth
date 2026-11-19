from pathlib import Path
import shutil
import tempfile

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, log_loss, roc_auc_score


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
