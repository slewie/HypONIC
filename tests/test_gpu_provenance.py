import json
from pathlib import Path
from shutil import copyfile, copytree

import pytest

from benchmarks.gpu import repeat, transfer
from benchmarks.gpu.provenance import begin, frozen_selection, load_series, store_series

pytestmark = pytest.mark.integration
DATA = Path(__file__).parents[1] / "benchmarks" / "gpu" / "data"


def test_reject_swapped_archive(tmp_path):
    folder = tmp_path / "archive"
    copytree(DATA, folder)
    copyfile(folder / "repeat/transfer-small.json", folder / "repeat/source-small.json")
    with pytest.raises(ValueError, match="legacy"):
        repeat.render(folder)
    path = folder / "transfer-small.json"
    payload = json.loads(path.read_text())
    payload["checks"] = json.loads((folder / "small.json").read_text())["checks"]
    path.write_text(json.dumps(payload))
    with pytest.raises(ValueError, match="legacy"):
        transfer.render(folder)


def test_bind_session_role_and_decisions(tmp_path):
    primary = tmp_path / "a"
    other = tmp_path / "b"
    for folder in (primary, other):
        begin(folder, {"gpu": "example"})
        for role in ("source", "transfer"):
            store_series(folder, role, load_series(DATA, role, "small"), "small")
            if role == "source":
                frozen_selection(folder, "small", create_new=True)
        begin(folder, {"gpu": "example"}, repeat=True)
        for role in ("source", "transfer"):
            store_series(
                folder / "repeat",
                role,
                load_series(DATA / "repeat", role, "small"),
                "small",
            )
            assert load_series(folder / "repeat", role, "small") == load_series(
                DATA / "repeat", role, "small"
            )
    with pytest.raises(FileExistsError):
        begin(primary, {})
    copyfile(other / "repeat/source-small.json", primary / "repeat/source-small.json")
    with pytest.raises(ValueError, match="identity"):
        load_series(primary / "repeat", "source", "small")
    copyfile(
        primary / "repeat/transfer-small.json", primary / "repeat/source-small.json"
    )
    with pytest.raises(ValueError, match="identity"):
        load_series(primary / "repeat", "source", "small")
    path = primary / "selection-small.json"
    freeze = json.loads(path.read_text())
    freeze["decisions"][0]["winner"] = None
    path.write_text(json.dumps(freeze))
    with pytest.raises(ValueError, match="decisions"):
        load_series(primary, "transfer", "small")
    copyfile(other / "environment.json", primary / "environment.json")
    with pytest.raises(ValueError, match="identity"):
        load_series(primary, "source", "small")
