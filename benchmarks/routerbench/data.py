"""Convert only the pinned RouterBench table into local, split JSON lines."""

import ast
import hashlib
import json
import math
import pickletools
import re
import unicodedata
from collections import Counter
from pathlib import Path

import numpy as np

from .protocol import MODELS, TASKS, UNITS, Outcomes

ROOT = Path("build/routerbench")
REFERENCE = Path(__file__).with_name("manifest.json")
REVISION = "784021482c3f320c6619ed4b3bb3b41a21424fcb"
SHA256 = "ba4f77f19517610a707c374e99322d7750c30fc4ae7ff5527888595a1e65d36d"
SOURCE = f"https://huggingface.co/datasets/withmartian/routerbench/resolve/{REVISION}/routerbench_0shot.pkl"
SPLITS = ("train", "validation", "test")


def digest(data):
    return hashlib.sha256(data).hexdigest()


def columns(data):
    """Read primitive values from this exact layout without executing pickle."""
    if digest(data) != SHA256:
        raise ValueError("Unexpected RouterBench SHA-256")
    # Pandas stored columns 0:24 and 24 as object blocks, 25:36 as
    # little-endian float64 buffers, then the oracle and the column names.
    lists, buffers, memo = [], [], []
    value = None
    for opcode, arg, _ in pickletools.genops(data):
        name = opcode.name
        if name == "MEMOIZE":
            memo.append(value)
        elif name == "EMPTY_LIST":
            values = []
            lists.append(values)
            value = None
        elif name == "BYTEARRAY8":
            buffers.append(np.frombuffer(arg, dtype="<f8"))
        elif name in (
            "SHORT_BINUNICODE",
            "BINUNICODE",
            "BINFLOAT",
            "BINGET",
            "LONG_BINGET",
        ):
            value = memo[arg] if name.endswith("GET") else arg
            if len(lists) in (1, 2, 5):
                values.append(value)
        elif name == "BUILD" and len(lists) in (1, 2, 5):
            # Seal the current block before subsequent metadata strings.
            values = []
        else:
            value = None

    n = 36497
    objects, extra, names = lists[0], lists[1], lists[4]
    if (len(objects), len(extra), len(buffers), len(names)) != (24 * n, n, 11, 37):
        raise ValueError("Unexpected column layout")
    cols = [objects[i : i + n] for i in range(0, len(objects), n)] + [extra] + buffers
    if any(len(col) != n for col in cols):
        raise ValueError("Unexpected column length")
    return dict(zip(names[:-1], cols, strict=True))


def unpack(text):
    if not isinstance(text, str):
        return None
    parts = ast.literal_eval(text)
    if not isinstance(parts, list) or len(parts) != 1:
        raise ValueError("Expected one 0-shot message")
    return parts[0]


def records(data):
    table = columns(data)
    for i, subject in enumerate(table["eval_name"]):
        task = "mmlu" if subject.startswith("mmlu-") else subject
        if task not in TASKS:
            continue
        scores, costs = [], []
        for model in MODELS:
            answer = unpack(table[model + "|model_response"][i])
            scores.append(table[model][i] if answer and answer.strip() else None)
            costs.append(float(table[model + "|total_cost"][i]))
        yield (table["sample_id"][i], task, unpack(table["prompt"][i]), scores, costs)


def group_key(text):
    stem = unicodedata.normalize("NFKC", text).casefold().strip()
    stem = stem.removeprefix("please answer with the letter of the correct answer.")
    stem = re.split(r"\n\s*a[.)]\s*", stem, maxsplit=1)[0]
    words = re.findall(r"\w+", re.sub(r"\d+", "0", stem))
    return digest(" ".join(words[:20]).encode())


def split_for(group):
    bucket = int(group[:16], 16) % 10
    return "train" if bucket < 6 else "validation" if bucket < 8 else "test"


def normalize(rows):
    by_id, stats = {}, Counter(rows=0, duplicate_ids=0, incomplete=0)
    for key, task, text, scores, costs in rows:
        stats["rows"] += 1
        if (
            not key
            or not text
            or not text.strip()
            or task not in TASKS
            or len(scores) != 2
            or len(costs) != 2
        ):
            raise ValueError("Invalid question or model panel")
        row = (task, text, scores, costs)
        if key in by_id:
            if by_id[key] != row:
                raise ValueError(f"Conflicting duplicate {key}")
            stats["duplicate_ids"] += 1
            continue
        by_id[key] = row
    parts = {split: [] for split in SPLITS}
    seen = set()
    for key, (task, text, scores, costs) in sorted(by_id.items()):
        missing = False
        for score, cost in zip(scores, costs):
            if score is None or math.isnan(score):
                missing = True
            elif score not in (0, 1):
                raise ValueError("Non-binary score")
            if cost is None or math.isnan(cost):
                missing = True
            elif not math.isfinite(cost) or cost < 0:
                raise ValueError("Invalid cost")
        if missing:
            stats["incomplete"] += 1
            continue
        group = group_key(text)
        parts[split_for(group)].append(
            (
                [key, task, group, text],
                [key, list(map(int, scores)), [round(c * UNITS) for c in costs]],
            )
        )
        seen.add(text)
    stats["kept"] = sum(map(len, parts.values()))
    stats["repeated_prompts"] = stats["kept"] - len(seen)
    return parts, dict(stats)


def store(parts, directory):
    directory.mkdir(exist_ok=True, parents=True)
    splits = {}
    groups = set()
    for name in SPLITS:
        if not parts[name]:
            raise ValueError(f"Empty split {name}")
        inputs, labels = zip(*parts[name])
        current = {row[2] for row in inputs}
        if current & groups:
            raise ValueError("Question group leaked across splits")
        groups.update(current)
        info = dict(
            rows=len(inputs),
            groups=len(current),
            families=dict(Counter(row[1] for row in inputs)),
        )
        for kind, rows in (("inputs", inputs), ("labels", labels)):
            path = directory / f"{name}.{kind}.jsonl"
            raw = "".join(
                json.dumps(row, ensure_ascii=False) + "\n" for row in rows
            ).encode()
            path.write_bytes(raw)
            info[kind] = digest(raw)
        splits[name] = info
    return splits


def read_table(directory, split, kind):
    manifest = json.loads((directory / "manifest.json").read_bytes())
    if split == "test" and kind == "labels":
        # Only the scoring step needs the trusted holdout label identity.
        if manifest != json.loads(REFERENCE.read_bytes()):
            raise ValueError("Holdout manifest differs from the reference")
    raw = (directory / f"{split}.{kind}.jsonl").read_bytes()
    if digest(raw) != manifest["splits"][split][kind]:
        raise ValueError(f"Changed {split} {kind}")
    return [json.loads(row) for row in raw.splitlines()]


def read_outcomes(directory, split, inputs):
    labels = read_table(directory, split, "labels")
    if [row[0] for row in labels] != [row[0] for row in inputs]:
        raise ValueError("Misaligned IDs")
    return Outcomes(np.array([r[1] for r in labels]), np.array([r[2] for r in labels]))


def prepare(directory=ROOT):
    source = directory / "routerbench_0shot.pkl"
    parts, stats = normalize(records(source.read_bytes()))
    manifest = dict(
        source=SOURCE,
        sha256=SHA256,
        models=MODELS,
        units_per_dollar=UNITS,
        source_rows=36497,
        selected=stats,
        splits=store(parts, directory),
    )
    (directory / "manifest.json").write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
        newline="\n",
    )
    print(stats)
    return manifest


if __name__ == "__main__":
    prepare()
