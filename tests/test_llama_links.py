import re
import sys
from pathlib import Path
from shutil import copyfile
from urllib.parse import unquote, urlsplit

import pytest

from benchmarks.llama_cpp import budget, report, serving, transfer

pytestmark = pytest.mark.integration


def test_replay_links_resolve_across_output_directories(tmp_path, monkeypatch):
    docs = tmp_path / "source #1 (local)"
    runs = tmp_path / "measurements"
    checks = tmp_path / "checks #2"
    costs = tmp_path / "cost"
    for folder in (docs, runs, checks, costs):
        folder.mkdir()
    root = report.ROOT
    for name in ("README.md", "dispatch.jsonl"):
        copyfile(root / name, docs / name)
    for name in ("short.csv", "transfer.csv", "serving.json"):
        copyfile(root / name, runs / name)
    copyfile(root / "reference.json", runs / "manifest.json")
    comparison = checks / "comparison.md"
    copyfile(root / "comparison.md", comparison)
    copyfile(root / "budget.json", costs / "budget.json")
    monkeypatch.setattr(report, "ROOT", docs)
    monkeypatch.setattr(serving, "ROOT", docs)
    monkeypatch.setattr(serving, "DATA", docs / "dispatch.jsonl")

    def run(module, name, *args):
        monkeypatch.setattr(sys, "argv", [module.__name__, *map(str, args)])
        module.main()
        text = name.read_text(encoding="utf-8")
        targets = set()
        for raw in re.findall(r"\]\(([^)]+)\)", text):
            url = urlsplit(raw)
            assert not url.scheme and not Path(url.path).is_absolute()
            path = (name.parent / unquote(url.path)).resolve()
            assert path.is_file()
            targets.add((path.name, url.fragment))
        return targets

    protocol = ("README.md", "")
    assert run(transfer, runs / "transfer.md", "replay", "--out", runs) == {
        protocol,
        ("transfer.csv", ""),
    }
    assert run(report, runs / "results.md", "--directory", runs) == {
        protocol,
        ("short.csv", ""),
    }
    assert run(transfer, runs / "transfer.md", "replay", "--out", runs) == {
        protocol,
        ("transfer.csv", ""),
        ("results.md", ""),
    }
    assert run(serving, runs / "serving.md", "replay", "--out", runs) == {
        ("README.md", "warm-server-workload"),
        ("dispatch.jsonl", ""),
        ("serving.json", ""),
    }
    args = ("replay", "--out", costs, "--source", root)
    assert not run(budget, costs / "budget.md", *args)
    assert run(budget, costs / "budget.md", *args, "--comparison", comparison) == {
        ("comparison.md", "")
    }
