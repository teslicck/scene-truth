import re
import pandas as pd


# Разбор утверждений и аугментация train
GROUPS = (
    "red blue green yellow purple cyan brown gray orange pink white black teal magenta",
    "cube sphere cylinder cone pyramid torus prism cuboid ellipsoid tetrahedron",
    "small large medium",
    "rubber metal plastic glass wood",
)
CONCEPTS = [c for group in GROUPS for c in group.split()]
ALIASES = {c: c for c in CONCEPTS}
ALIASES.update(
    {
        "grey": "gray",
        "violet": "purple",
        "aqua": "cyan",
        "golden": "yellow",
        "ball": "sphere",
        "block": "cube",
        "box": "cube",
        "ring": "torus",
        "tiny": "small",
        "little": "small",
        "big": "large",
        "shiny": "metal",
        "metallic": "metal",
        "matte": "rubber",
        "rubbery": "rubber",
        "wooden": "wood",
    }
)
for word, concept in list(ALIASES.items()):
    ALIASES.setdefault(word + "s", concept)
ALIASES.update({"boxes": "cube", "pyramids": "pyramid", "tori": "torus", "toruses": "torus"})
NUM = dict(zip("zero one two three four five six seven eight nine ten eleven twelve".split(), range(13)))
NUMBER_PATTERN = r"(?:\d+|" + "|".join(NUM) + ")"
FILLER = set(
    "a an the any some other another object objects thing things shape shapes figure figures item items solid solids colored coloured both that which is are has have color colour of and in".split()
)
RELATIONS = [
    ("left", r"(?:to (?:the )?|on (?:the )?)?left of"),
    ("right", r"(?:to (?:the )?|on (?:the )?)?right of"),
    ("front", r"(?:in (?:the )?front of|in front of|ahead of)"),
    ("behind", r"(?:behind|in (?:the )?back of)"),
    ("above", r"(?:above|over)"),
    ("below", r"(?:below|underneath|under)"),
]
REL_NAMES = [r[0] for r in RELATIONS]
POSITIONS = REL_NAMES + ["leftmost", "rightmost", "topmost", "bottommost"]
OPS = ["unknown", "exists", "exact", "ge", "le", "more", "fewer", "equal", "binding"]


def clean(s):
    return " ".join(
        re.findall(r"[a-z]+|\d+", str(s).lower().replace("isn't", "is not").replace("aren't", "are not"))
    )


def attributes(text):
    if not text.strip() or re.search(r"\band (?:a|an|the|another|some)\b", text):
        return None
    result = set()
    for token in text.split():
        if token in FILLER:
            continue
        if token not in ALIASES:
            return None
        result.add(ALIASES[token])
    if any(len(result.intersection(group.split())) > 1 for group in GROUPS):
        return None
    return result


def packed(op, count, left, right=None, relation=None, position=None, definite=False):
    if left is None or (relation is not None and right is None):
        return None
    return (
        OPS.index(op),
        count,
        REL_NAMES.index(relation) + 1 if relation else 0,
        POSITIONS.index(position) + 1 if position else 0,
        int(definite),
        *[int(c in left) for c in CONCEPTS],
        *[int(c in (right or set())) for c in CONCEPTS],
    )


def parse(sentence):
    text = clean(sentence)
    text = re.sub(r"^(?:in (?:the|this) (?:image|scene|picture) |the scene (?:contains|has) )", "", text)
    text = re.sub(
        r" (?:in (?:the|this) (?:scene|image|picture)|are present|is present|are visible|is visible)$",
        "",
        text,
    )
    text = re.sub(r"^there (?:is|are|exists|exist) ", "", text)
    text = re.sub(r" (?:exists|exist|is present|are present|is visible|are visible)$", "", text)
    text = re.sub(r"^at least a single ", "at least one ", text)
    text = re.sub(r"^not a single ", "no ", text)
    binding = re.fullmatch(r"((?:a|an) .+?) and ((?:a|an|another) .+)", text)
    if binding:
        left, right = map(attributes, binding.groups())
        if left is not None and right is not None:
            return packed("binding", 2, left, right)
    extreme = re.fullmatch(
        r"(?:the )?(leftmost|rightmost|topmost|bottommost) (?:object|shape|thing|figure) (?:is|has) (.+)",
        text,
    )
    if extreme:
        return packed("exists", 1, attributes(extreme[2]), position=extreme[1])
    comparison = re.fullmatch(
        r"(?:the )?number of (.+?) (?:is )?(greater than|larger than|more than|less than|smaller than|equal to|equals) (?:the )?(?:number of )?(.+)",
        text,
    )
    if comparison:
        desc_a, comp, desc_b = comparison.groups()
        op = (
            "more"
            if comp in ("greater than", "larger than", "more than")
            else "equal" if comp in ("equal to", "equals") else "fewer"
        )
        a, b = attributes(desc_a), attributes(desc_b)
        return packed(op, 0, a, b) if a is not None and b is not None else None
    for pattern, op in [
        (r"more (.+?) than (.+)", "more"),
        (r"(?:fewer|less) (.+?) than (.+)", "fewer"),
        (r"(?:as many|the same number of) (.+?) as (.+)", "equal"),
    ]:
        match = re.fullmatch(pattern, text)
        if match:
            first, second = map(attributes, match.groups())
            return packed(op, 0, first, second) if first is not None and second is not None else None
    op, count = "exists", 1
    # Keep the comparator and numeral separate; e.g. 'more than 2' means >=3.
    match = re.match(
        r"^(?:(exactly|at least|at most|more than|fewer than|less than|only) )?("
        + NUMBER_PATTERN
        + r") (.+)$",
        text,
    )
    if match:
        qualifier, number, text = match.groups()
        count = NUM[number] if number in NUM else int(number)
        op = {
            "at least": "ge",
            "at most": "le",
            "more than": "ge",
            "fewer than": "le",
            "less than": "le",
        }.get(qualifier, "exact")
        count += int(qualifier == "more than") - int(qualifier in ("fewer than", "less than"))
    elif text.startswith(("no ", "not a ", "not an ", "not any ")):
        op, count = "exact", 0
        text = re.sub(r"^(?:no|not a|not an|not any) ", "", text)
    position = re.fullmatch(
        r"(.+?) (?:on|in|at) (?:the )?(left|right|top|bottom|upper|lower)(?: hand)?(?: half| side| part)?(?: of the (?:image|scene|picture))?",
        text,
    )
    if position:
        text, side = position.groups()
        return packed(
            op,
            count,
            attributes(text),
            position={"top": "above", "bottom": "below", "upper": "above", "lower": "below"}.get(
                side, side
            ),
        )
    for direction, pattern in RELATIONS:
        parts = re.split(r"\b" + pattern + r"\b", text, maxsplit=1)
        if len(parts) == 2:
            left = re.sub(
                r"\b(?:(?:is|are) )?(?:located|positioned|standing|sitting|lies|lie|sits|sit)\s*$",
                "",
                parts[0],
            ).strip()
            return packed(
                op,
                count,
                attributes(left),
                attributes(parts[1]),
                relation=direction,
                definite=parts[1].strip().startswith("the "),
            )
    return packed(op, count, attributes(text))


def encode(sentence):
    program = parse(sentence)
    if program is not None:
        return program
    # Give the learned head visual evidence for recognizable words in uncovered syntax.
    # The first field stays 'unknown', so these hints never invoke a hard interpretation.
    text = clean(sentence)
    halves = [text, ""]
    relation = None
    for direction, pattern in RELATIONS:
        spans = re.split(r"\b" + pattern + r"\b", text, maxsplit=1)
        if len(spans) == 2:
            relation, halves = direction, spans
            break
    else:
        spans = re.split(r"\b(?:than|as many as|compared to)\b", text, maxsplit=1)
        if len(spans) == 2:
            halves = spans
    attrs = [{ALIASES[t] for t in half.split() if t in ALIASES} for half in halves]
    number = next(
        (NUM.get(t, int(t) if t.isdigit() else 1) for t in text.split() if t in NUM or t.isdigit()), 1
    )
    return packed("unknown", number, *attrs, relation=relation)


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
