"""Post-hoc sensitivity checks on frozen actions. Never used for selection."""

import re
import unicodedata
from collections import Counter, defaultdict
from difflib import SequenceMatcher

import numpy as np

from .compare import load_frozen
from .data import ROOT, SPLITS, read_outcomes, read_table
from .protocol import BUDGETS, Outcomes
from .replay import saved
from .report import columns, name


def stem_words(text):
    stem = re.split(r"\n\s*A[.)]\s*", text, maxsplit=1)[0]
    stem = unicodedata.normalize("NFKC", stem).casefold()
    return re.findall(
        r"\w+",
        stem.removeprefix("please answer with the letter of the correct answer."),
    )


def related_pairs(tables):
    """Screen earlier splits for shared five-word sequences, then compare stems."""
    index = defaultdict(list)
    stems = {}
    for split in SPLITS:
        for key, _, _, prompt in tables[split]:
            words = stem_words(prompt)
            counts = Counter()
            for chunk in set(zip(words, words[1:], words[2:], words[3:], words[4:])):
                prior = index[chunk]
                if len(prior) < 100:
                    counts.update(k for k in prior if stems[k][0] != split)
                    prior.append(key)
            for other, count in counts.items():
                previous, earlier = stems[other]
                if count < min(28, 0.65 * max(len(words), len(earlier))):
                    continue
                match = SequenceMatcher(None, earlier, words, autojunk=False)
                if match.find_longest_match().size >= 35 or (
                    min(len(words), len(earlier)) >= 10 and match.ratio() >= 0.90
                ):
                    yield previous, other, split, key
            stems[key] = (split, words)


def diagnostics(tables, rows, masks, outcomes):
    pairs = list(related_pairs(tables))
    flagged = {key for _, _, split, key in pairs if split == "test"}
    ids = [row[0] for row in tables["test"]]
    law = np.array([key.startswith("mmlu-professional-law.") for key in ids])
    included = np.array([key not in flagged for key in ids])
    hits, prices = columns(masks, outcomes)
    by_policy = defaultdict(list)
    for i, row in enumerate(rows):
        if row["target"] == "quality":
            by_policy[name(row), row["budget"]].append(i)
    (length,) = by_policy["Length", 202]
    savings = outcomes.costs[:, 1] - prices[length]
    losses = outcomes.correct[:, 1] - hits[length]
    lines = [
        "# Sensitivity to shared contexts and subject mix",
        "",
        f"The screen flagged {len(pairs)} cross-split pairs involving {len(flagged)} distinct "
        "test questions. Two questions about the same passage may have different answers. "
        "The screen can miss paraphrases or flag unrelated questions.",
        "",
        f"The {law.sum()} professional law questions account for "
        f"{100 * savings[law].sum() / savings.sum():.2f}% of the length rule's savings "
        f"and {losses[law].sum()} of its {losses.sum()} net lost hits.",
        "",
        "These post-hoc slices keep every choice fixed. Each uses its own GPT-4 total "
        "and one-point accuracy allowance. Savings and accuracy loss describe the "
        "length rule. Counts show how many of ten runs reached the accuracy floor "
        "at each proposal budget. No slice was used to fit, tune or rank policies.",
        "",
        "| Test slice | Questions | Required hits | Savings | Loss (pp) | IWPSO (20 / 60 / 200) | TPE-10 (20 / 60 / 200) |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for label, keep in (
        ("All", np.ones(len(ids), dtype=bool)),
        ("Exclude flagged questions", included),
        ("Exclude professional law", ~law),
    ):
        subset = Outcomes(outcomes.correct[keep], outcomes.costs[keep])
        floor = subset.limits().floor
        passed = hits[:, keep].sum(axis=1) >= floor
        counts = [
            " / ".join(str(passed[by_policy[method, b]].sum()) for b in BUDGETS)
            for method in ("IWPSO", "TPE-10")
        ]
        lines.append(
            f"| {label} | {keep.sum():,} | {floor:,} | "
            f"{100 * savings[keep].sum() / subset.costs[:, 1].sum():.2f}% | "
            f"{100 * losses[keep].mean():.2f} | {counts[0]} | {counts[1]} |"
        )
    return "\n".join(lines) + "\n"


def audit(directory=ROOT):
    frozen = load_frozen(directory)
    tables = {split: read_table(directory, split, "inputs") for split in SPLITS}
    masks, _, _ = saved(directory, frozen, len(tables["test"]))
    outcomes = read_outcomes(directory, "test", tables["test"])
    text = diagnostics(tables, frozen["rows"], masks, outcomes)
    (directory / "contexts.md").write_text(text, encoding="utf-8", newline="\n")


if __name__ == "__main__":
    audit()
