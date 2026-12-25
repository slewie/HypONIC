import csv
import re
from itertools import islice, product
from pathlib import Path
from shutil import copyfile
from string import ascii_lowercase
from urllib.parse import unquote

import pytest

from benchmarks.routerbench import compare, contexts, data, policy, replay, report
from benchmarks.routerbench.protocol import TASKS, UNITS

pytestmark = [pytest.mark.integration, pytest.mark.slow]


def questions():
    # Identical length patterns across splits, unique stems and disjoint IDs.
    for split in data.SPLITS:
        for i in range(4):
            texts = (
                a + b + " detail" * (i + 1)
                for a, b in product(ascii_lowercase, repeat=2)
            )
            text = next(t for t in texts if data.split_for(data.group_key(t)) == split)
            yield (
                f"{split}-{i}",
                TASKS[i % len(TASKS)],
                text,
                [int(i == 0), 1],
                [1 / UNITS, 4 / UNITS],
            )


def check_links(path):
    links = re.findall(r"\]\(([^)]+)\)", path.read_text(encoding="utf-8"))
    assert len(links) >= 4
    for target in links:
        if target.startswith("file:"):
            assert target == Path(report.__file__).with_name("README.md").as_uri()
        else:
            assert (path.parent / unquote(target)).is_file(), target


def test_synthetic_pipeline_with_hidden_holdout(tmp_path, monkeypatch):
    source, work = tmp_path / "source", tmp_path / "run"
    work.mkdir()
    parts, stats = data.normalize(questions())
    manifest = dict(
        sha256="synthetic", selected=stats, splits=data.store(parts, source)
    )
    monkeypatch.setattr(data, "REFERENCE", source / "manifest.json")
    compare.write_json(data.REFERENCE, manifest)
    copyfile(data.REFERENCE, work / "manifest.json")
    for path in source.glob("*.jsonl"):
        if not path.name.startswith("test."):
            copyfile(path, work / path.name)

    # Real validation, ranking, journals and reports. Replace only the
    # expensive proposal generators with deterministic, distinct prefixes.
    propose = compare.propose

    def fixed(run, budget, evaluate):
        if run.method in {"random", "iwpso", "tpe"}:
            for candidate in islice(policy.grid(), budget):
                evaluate(candidate)
        else:
            propose(run, budget, evaluate)

    monkeypatch.setattr(compare, "propose", fixed)
    assert not list(work.glob("test.*"))
    frozen = compare.freeze(work)
    copyfile(source / "test.inputs.jsonl", work / "test.inputs.jsonl")
    assert not (work / "test.labels.jsonl").exists()
    replay.replay(work)
    assert (work / "choices.npz").is_file()
    copyfile(source / "test.labels.jsonl", work / "test.labels.jsonl")
    report.report(work)
    with (work / "runs.csv").open(encoding="utf-8") as file:
        scores = list(csv.DictReader(file))
    assert len(scores) == len(frozen["rows"]) == 268

    def check(method, target):
        (row,) = (r for r in scores if r["method"] == method and r["target"] == target)
        return tuple(
            int(row[k]) for k in ("hits", "nanodollars", "strong_calls", "feasible")
        )

    # Only the shortest question is correct with the cheap model.
    # A perfect score costs at least 1 + 3*4. The cap of 12 buys two strong calls.
    assert check("strong", "quality") == (4, 16, 4, 1)
    assert check("strong", "price") == (4, 16, 4, 0)
    assert check("cheap", "quality") == (1, 4, 0, 0)
    assert check("length", "quality") == (4, 13, 3, 1)
    assert check("length", "price") == (3, 10, 2, 1)
    text = (work / "results.md").read_text(encoding="utf-8")
    assert "IWPSO − TPE-10" in text and "Random − TPE-1" in text
    contexts.audit(work)
    slices = (work / "contexts.md").read_text(encoding="utf-8")
    assert "| All | 4 | 4 | 18.75% | 0.00 |" in slices
    check_links(work / "results.md")
    check_links(Path(report.__file__).with_name("results.md"))
