"""Truth-preserving training transformations for the scene-caption task."""

import re

import pandas as pd

from semantics import NUM, OPS, clean, parse


MIRROR = {"left": "right", "right": "left", "leftmost": "rightmost", "rightmost": "leftmost"}


def mirror_caption(text):
    return " ".join(MIRROR.get(word, word) for word in clean(text).split())


def count_examples(train, columns):
    caption, image, label = (columns[name] for name in ("caption", "image", "label"))
    number_words = {number: word for word, number in NUM.items()}
    seen = {(scene, clean(text)) for scene, text in zip(train[image], train[caption])}
    additions = []
    for record in train.loc[train[label] == 1].to_dict("records"):
        text = clean(record[caption])
        match = re.search(r"\bexactly (\w+)\b", text)
        if not match:
            continue
        program = parse(text)
        if program is None or program[0] != OPS.index("exact"):
            continue
        number = program[1]
        for op, qualifier, threshold, truth in (
            ("ge", "at least", number, 1), ("ge", "at least", number + 1, 0),
            ("le", "at most", number, 1), ("le", "at most", number - 1, 0),
        ):
            if threshold < 0:
                continue
            numeral = number_words.get(threshold, str(threshold))
            sentence = text[:match.start()] + f"{qualifier} {numeral}" + text[match.end():]
            result = parse(sentence)
            key = (record[image], sentence)
            if result != (OPS.index(op), threshold, *program[2:]) or key in seen:
                continue
            seen.add(key)
            additions.append({**record, caption: sentence, label: truth})
    return pd.concat((train, pd.DataFrame(additions)), ignore_index=True) if additions else train
