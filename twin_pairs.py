"""Learn caption edits on annotated training scenes; match new scenes without labels or pair IDs."""

from collections import Counter, defaultdict
from difflib import SequenceMatcher
from itertools import combinations
import re

import numpy as np


def edit_key(first, second):
    a, b = sorted(tuple(re.findall(r"[a-z]+|\d+", str(s).lower())) for s in (first, second))
    return tuple((a[i:j], b[k:l]) for tag, i, j, k, l in
                 SequenceMatcher(None, a, b, autojunk=False).get_opcodes() if tag != "equal")


def gold_partners(frame, cols):
    other = np.full(len(frame), -1, dtype=np.int64)
    if "pair_id" not in frame:
        return other
    for rows in frame.groupby([cols["image"], "pair_id"], sort=False).indices.values():
        if len(rows) == 2:
            a, b = rows
            twins = frame.iloc[rows]
            if (twins[cols["label"]].nunique() == 2 and twins[cols["type"]].nunique() == 1
                    and twins["level"].nunique() == 1):
                other[a], other[b] = b, a
    return other


class TwinMatcher:
    def __init__(self, rules):
        self.rules = set(rules)

    @classmethod
    def fit(cls, frame, cols, min_support=2):
        partners = gold_partners(frame, cols)
        texts, kinds, levels = (frame[c].tolist() for c in (cols["caption"], cols["type"], "level"))
        counts = Counter()
        for a, b in enumerate(partners):
            if b > a:
                edit = edit_key(texts[a], texts[b])
                if edit:
                    counts[(levels[a], kinds[a], edit)] += 1
        return cls(k for k, n in counts.items() if n >= min_support)

    def predict(self, frame, cols):
        result = np.full(len(frame), -1, dtype=np.int64)
        texts = frame[cols["caption"]].tolist()
        for (_, level, kind), rows in frame.groupby([cols["image"], "level", cols["type"]], sort=False).indices.items():
            neighbors = defaultdict(list)
            for a, b in combinations(rows, 2):
                if (level, kind, edit_key(texts[a], texts[b])) in self.rules:
                    neighbors[a].append(b)
                    neighbors[b].append(a)
            for a, candidates in neighbors.items():
                if len(candidates) == 1 and len(neighbors[candidates[0]]) == 1:
                    result[a] = candidates[0]
        return result


def matching_stats(pred, gold=None):
    found = pred >= 0
    result = dict(found_pairs=int(found.sum() // 2), row_coverage=float(found.mean()))
    if gold is not None:
        correct = int((found & (pred == gold)).sum() // 2)
        total = int((gold >= 0).sum() // 2)
        result.update(gold_pairs=total, correct_pairs=correct,
                      precision=correct / result["found_pairs"] if found.any() else None,
                      recall=correct / total if total else None)
    return result
