"""Check pilot receipts and reconstruct frozen decisions without model fits."""

import argparse
import json
from collections import deque
from math import isclose, isfinite, sqrt
from pathlib import Path

import numpy as np

from benchmarks.compare import single_worker

from .adapters import check_probe, feedback_probe, population, search, stream
from .objectives import choice, prepare, receipt_id, transfer
from .pilot import digest, sources
from .protocol import ARCHIVE, BATCH, BUDGET, PILOT_LIMIT, TASKS, VERSION, schedule

# The v1 manifest includes the original measurement source and journal hashes.
V1_MANIFEST = "29f16b62191f36a801f44a5c63b7a225f0c49dc103a7d097969bb01d7d277f4a"


def require(condition, why):
    if not condition:
        raise ValueError(why)


def duration(x):
    require(type(x) in (float, int) and isfinite(x) and x >= 0, "Invalid duration")
    return x


def check_fit(task, row, train, valid):
    require(type(row["train"]) is int and type(row["n"]) is int, "Invalid fit counts")
    require(row["train"] == train and row["n"] == valid, "Wrong fit split")
    duration(row["seconds"])
    total = row["total"]
    if row["error"] is not None:
        require(
            bool(row["error"]) and row["loss"] is None and total is None,
            "Invalid failure",
        )
        return
    require(
        type(total) in (int, float) and isfinite(total) and total >= 0, "Invalid total"
    )
    if task.name == "digits":
        require(type(total) is int and total <= valid, "Invalid error count")
        expected = total / valid
    else:
        expected = sqrt(total / valid)
    require(isclose(expected, row["loss"], rel_tol=1e-14), "Invalid fold loss")


def check_eval(task, data, row, params):
    require(row["params"] == params, "Changed parameters")
    folds = row["folds"]
    require(1 <= len(folds) <= len(data.folds), "Unexpected fit count")
    for i, fold in enumerate(folds):
        train, valid = data.folds[i]
        check_fit(task, fold, len(train), len(valid))
        if fold["error"]:
            require(
                i == len(folds) - 1 and row["score"] is None,
                "Invalid failed evaluation",
            )
            return
    require(len(folds) == 3, "Missing fold")
    value = sum(f["total"] for f in folds) / len(data.y)
    expected = value if task.name == "digits" else sqrt(value)
    require(isclose(expected, row["score"], rel_tol=1e-14), "Wrong pooled loss")


def read(task, root):
    meta = json.loads((root / "environment.json").read_text(encoding="utf-8"))
    path = root / (task.name + ".jsonl")
    hashes = meta.pop("journals")
    if meta["protocol"] == ARCHIVE:
        require(digest(root / "environment.json") == V1_MANIFEST, "Unknown v1 archive")
    else:
        require(
            meta["protocol"] == VERSION and meta["files"] == sources(),
            "Different measurement code",
        )
    require(hashes[path.name] == digest(path), "Changed journal")
    with path.open(encoding="utf-8") as file:
        events = [json.loads(line) for line in file]
    return reconstruct(task, events, meta)


def reconstruct(task, events, meta):
    items = deque(events)

    def take(name):
        event, row = items.popleft() if items else (None, None)
        require(event == name, f"Expected {name}, got {event}")
        return row

    require(take("environment") == meta, "Environment mismatch")
    require(meta["protocol"] in (ARCHIVE, VERSION), "Unknown protocol")
    historical = meta["protocol"] == ARCHIVE

    def measurement(stage, method, seed=None, call_id=None):
        if historical:
            return take(stage)
        key = take("begin")
        attempts = []
        while items and items[0][0] == "fit_start":
            sizes = take("fit_start")
            fit = take("fit_end")
            require(sizes == dict(train=fit["train"], n=fit["n"]), "Fit size mismatch")
            attempts.append(fit)
        row = take(stage)
        expected = dict(
            stage=stage, method=method, seed=seed, call_id=call_id, params=row["params"]
        )
        require(receipt_id(key) == receipt_id(expected), "Wrong evaluation key")
        if stage == "check":
            summary = [
                {k: row[k] for k in ("train", "n", "error", "total", "loss", "seconds")}
            ]
        else:
            summary = row["folds"]
        require(receipt_id(attempts) == receipt_id(summary), "Different fit receipts")
        return row

    train, check, full, _ = prepare(task, expected=take("split"))
    probe = None
    if not historical:
        probe = take("feedback_probe")
        check_probe(probe)
    choices = []
    controls, calibration, runs = {}, {}, []
    for name, params in task.controls().items():
        row = measurement("control", name)
        require(row["name"] == name, "Wrong control")
        check_eval(task, train, row, params)
        choices.append(choice(task, name, None, None, params, train, check))
        controls[name] = row

    starts = {}
    for seed, method in schedule(task, version=meta["protocol"]):
        start = take("start")
        require(
            type(start["seed"]) is int and start == dict(method=method, seed=seed),
            "Unpaired run",
        )
        initial = population(task, seed, 0)
        rows = []
        previous = 0
        successful = 0
        for index in range(BUDGET):
            if index % BATCH == 0:
                feedback = successful
            row = measurement("call", method, seed, index + 1)
            point = row["point"]
            require(
                all(type(row[k]) is int for k in ("id", "batch", "feedback"))
                and row["id"] == index + 1
                and row["batch"] == index // BATCH,
                "Wrong call order",
            )
            expected = (
                method != "Random"
                and index >= BATCH
                and (method != "TPE" or feedback >= BATCH)
            )
            require(
                row["feedback"] == feedback
                and row["adaptive" if historical else "feedback_ready"] is expected,
                "Wrong feedback",
            )
            params = task.decode(point)
            require(
                params.keys() == row["params"].keys()
                and all(
                    isclose(params[k], row["params"][k], rel_tol=1e-14) for k in params
                ),
                "Coordinate mismatch",
            )
            check_eval(task, train, row, row["params"])
            if index < BATCH:
                require(
                    np.allclose(point, initial[index], rtol=0, atol=1e-14),
                    "Different start",
                )
                key = (seed, index)
                pair = (row["params"], row["score"])
                require(
                    starts.setdefault(key, pair) == pair,
                    "Different starting observation",
                )
            elapsed = duration(row["elapsed"])
            seconds = duration(row["seconds"])
            require(
                elapsed - previous + 1e-8
                >= seconds
                >= sum(f["seconds"] for f in row["folds"]),
                "Impossible timing",
            )
            previous = elapsed
            rows.append(row)
            successful += row["score"] is not None
            if index + 1 == BATCH and not successful:
                break
            if method == "DE" and (index + 1) % BATCH == 0 and index + 1 < BUDGET:
                # A deferred generation may legitimately end early.
                if items and items[0][0] == "end":
                    break
        run = take("end")
        best = min(
            (r for r in rows if r["score"] is not None),
            key=lambda r: r["score"],
            default=None,
        )
        status = (
            "no_start"
            if best is None
            else ("complete" if len(rows) == BUDGET else "converged")
        )
        require(
            all(type(run[k]) is int for k in ("seed", "tail", "budget"))
            and (run["winner"] is None or type(run["winner"]) is int)
            and run["seed"] == seed
            and run["method"] == method
            and run["tail"] == stream(seed, method)
            and run["shift"] == 0
            and run["budget"] == BUDGET
            and run["status"] == status,
            "Invalid run identity",
        )
        require(run["winner"] == (best["id"] if best else None), "Wrong winner")
        require(duration(run["seconds"]) >= previous, "Incomplete timing")
        if best:
            choices.append(
                choice(task, method, seed, best["id"], best["params"], train, check)
            )
        runs.append(dict(**run, rows=rows, best=best, version=meta["protocol"]))

    frozen = take("frozen")
    expected = (
        [[c["method"], c["seed"], c["params"]] for c in choices]
        if historical
        else choices
    )
    require(receipt_id(frozen) == receipt_id(expected), "Different frozen choices")
    checks = {}
    for item in choices:
        method, seed = item["method"], item["seed"]
        row = measurement("check", method, seed, item["call_id"])
        require((row["method"], row["seed"]) == (method, seed), "Unexpected transfer")
        if not historical:
            verify_receipt(item, row)
        check_fit(task, row, len(train.y), len(check[1]))
        checks[method, seed] = row
    for name, params in task.controls().items():
        row = measurement("calibration", name)
        require(row["name"] == name, "Wrong calibration")
        check_eval(task, full, row, params)
        calibration[name] = row
    elapsed = duration(take("finish")["seconds"])
    require(not items and elapsed <= PILOT_LIMIT, "Incomplete pilot")
    work = sum(r["seconds"] for r in runs) + sum(c["seconds"] for c in checks.values())
    work += sum(
        f["seconds"]
        for c in [*controls.values(), *calibration.values()]
        for f in c["folds"]
    )
    require(work <= elapsed, "Invalid elapsed time")
    return dict(
        version=meta["protocol"],
        probe=probe,
        runs=runs,
        checks=checks,
        choices=choices,
        controls=controls,
        calibration=calibration,
        elapsed=elapsed,
        ratio=len(full.y) / len(train.y),
    )


def verify_receipt(item, row):
    require(
        item.keys() <= row.keys()
        and receipt_id({k: row[k] for k in item}) == receipt_id(item),
        "Refit does not match frozen choice",
    )
    require(
        row.get("receipt")
        == receipt_id({k: v for k, v in row.items() if k != "receipt"}),
        "Changed transfer result",
    )


def verify_transfers(task, panel):
    train, check, _, _ = prepare(task)
    for item in panel["choices"]:
        actual = transfer(task, train, check, item)
        expected = panel["checks"][item["method"], item["seed"]]
        require(
            actual["error"] is None
            and expected["error"] is None
            and isclose(actual["total"], expected["total"], rel_tol=1e-13),
            f"Refit mismatch for {item['method']} seed {item['seed']}",
        )
    return len(panel["choices"])


def replay(task, run):
    """Recreate even losing proposals from recorded feedback in the pinned environment."""
    pending = deque(run["rows"])

    def recorded(params):
        require(bool(pending), "Unexpected extra proposal")
        row = pending.popleft()
        require(params == row["params"], "Different physical proposal")
        return dict(params=params, score=row["score"], folds=row["folds"])

    result = search(
        task, run["method"], run["seed"], recorded, version=run.get("version", VERSION)
    )
    require(not pending and result["winner"] == run["winner"], "Different replay")
    for actual, expected in zip(result["rows"], run["rows"]):
        require(actual["point"] == expected["point"], "Different coordinates")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument(
        "--refit",
        action="store_true",
        help="Recheck frozen choices on the pilot transfer split",
    )
    with single_worker():
        args = parser.parse_args()
        for task in TASKS:
            panel = read(task, args.root)
            if panel["probe"] is not None:
                require(
                    feedback_probe(task) == panel["probe"],
                    "Different feedback response",
                )
            runs = panel["runs"]
            for run in runs:
                replay(task, run)
            print(task.name, len(runs), "trajectories verified")
            if args.refit:
                print(task.name, verify_transfers(task, panel), "pilot refits verified")
