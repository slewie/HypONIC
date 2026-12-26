"""Run one prefix per proposer and seed. Both possible last batches use real cells."""

import json
import random
from tempfile import TemporaryFile
from time import perf_counter_ns

import optuna

from benchmarks.discrete.search import TPE, axes, index, point
from hyponic import Measurement, Study, Trial

from .ledger import PLAN, duration
from .rules import allocation, decide, shortlist
from .workload import BASE, CAP, COLS, GRID, ROWS

SPACE = axes((len(ROWS), len(COLS)))
WIDTH = PLAN["width"]
PREFIX = PLAN["budget"] - PLAN["reserve"]


def start_ids(seed):
    return [
        BASE,
        random.Random(seed).choice([i for i in range(len(GRID)) if i != BASE]),
    ]


def order(block):
    methods = PLAN["methods"]
    for j, seed in enumerate(PLAN["seeds"]):
        k = (block + j) % len(methods)
        for method in methods[k:] + methods[:k]:
            yield method, seed


class Proposer:
    def __init__(self, method, seed):
        self.method = method
        self.seed = seed
        self.issued = []
        self.initial = [point(SPACE, i) for i in start_ids(seed)]
        self.tpe = method == "tpe"
        if self.tpe:
            self.engine = TPE(SPACE, seed, WIDTH, True)
        else:
            self.engine = self._study()

    def _study(self):
        return Study(
            SPACE,
            method=self.method,
            initial=() if self.issued else self.initial,
            forbidden=self.issued,
            population_size=WIDTH,
            limits=(0,),
            unique=True,
            seed=self.seed + len(self.issued),
            max_evals=PLAN["budget"] - len(self.issued),
        )

    def ask(self):
        if not self.tpe:
            # Study ends Random on a failed initial batch. The benchmark still
            # owes the unspent draws, even if several starts fail in a row.
            if (
                self.method == "random"
                and self.engine.done
                and len(self.issued) < PLAN["budget"]
            ):
                self.engine = self._study()
            self.pending = self.engine.ask(WIDTH)
            if self.method == "random":
                self.issued.extend(t.params for t in self.pending)
            return (
                [index(SPACE, t.params) for t in self.pending],
                [t.source for t in self.pending],
                [],
            )
        self.pending, audit = [], []
        for j in range(WIDTH):
            trial, duplicate = self.engine.ask(
                self.initial[j] if self.initial else None
            )
            self.pending.append(trial)
            raw = (
                self.engine.study.get_trials(deepcopy=False)[trial.number - 1]
                if duplicate
                else trial
            )
            audit.append([index(SPACE, raw.params), trial.number])
        self.initial = []
        ids = [index(SPACE, t.params) for t in self.pending]
        return (
            ids,
            ["tpe" if x[0] == i else "duplicate" for i, x in zip(ids, audit)],
            audit,
        )

    def tell(self, group):
        for trial, row in zip(self.pending, group, strict=True):
            if row["status"] != "ok":
                if self.tpe:
                    self.engine.study.tell(trial, state=optuna.trial.TrialState.FAIL)
                else:
                    self.engine.tell(trial.id, status="failed")
                continue
            excess = max(0, row["peak"] - CAP)
            value = row["latency"]
            if self.tpe:
                score = Trial(
                    0, {}, 0, value=value, constraints=(excess,), violation=excess
                )
                self.engine.study.tell(trial, score.feedback)
            else:
                self.engine.tell(trial.id, Measurement(value, 0, (excess,)))


def checkpoint(file, payload):
    file.write((json.dumps(payload) + "\n").encode())
    file.flush()


def batch(file, start, previous, lookup, proposal, engine=None):
    ids, sources, audit = proposal
    if len(ids) != WIDTH:
        raise ValueError("Incomplete proposal batch")
    group = [lookup[i] for i in ids]
    if engine is not None:
        engine.tell(group)
    record = dict(
        attempts=[r["attempt"] for r in group],
        sources=sources,
        tpe=audit,
        top=shortlist(previous + group),
    )
    checkpoint(file, [record, group])
    record["coordinator"] = perf_counter_ns() - start
    return record, group


def search(file, first, repeat, method, seed):
    tick = perf_counter_ns()
    checkpoint(file, [method, seed])
    engine = Proposer(method, seed)
    rows, prefix = [], []
    for _ in range(PREFIX // WIDTH):
        step, group = batch(file, tick, rows, first, engine.ask(), engine)
        prefix.append(step)
        rows.extend(group)
        tick = perf_counter_ns()

    # Lock every allocation before processing either suffix. A rule only pays
    # for its own decision and one suffix, even when two rules agree.
    decisions = {}
    for rule in PLAN["rules"]:
        tick = perf_counter_ns()
        reason, ids = decide(rows, rule)
        checkpoint(file, [rule, reason, ids])
        decisions[rule] = dict(
            reason=reason,
            branch="repeat" if ids else "new",
            coordinator=perf_counter_ns() - tick,
        )
    tick = perf_counter_ns()
    new, _ = batch(file, tick, rows, first, engine.ask(), engine)
    tails = dict(new=new)
    ids = shortlist(rows)
    if len(ids) == WIDTH:
        tick = perf_counter_ns()
        tails["repeat"], _ = batch(
            file, tick, rows, repeat, (ids, ["repeat"] * WIDTH, [])
        )
    return dict(
        method=method, seed=seed, prefix=prefix, decisions=decisions, tails=tails
    )


def compare(log):
    first, repeat = (
        {r["config"]: r for r in log.rows if r["role"] == role}
        for role in ("first", "repeat")
    )
    with TemporaryFile() as file:
        paths = [
            search(file, first, repeat, method, seed)
            for method, seed in order(log.key["block"])
        ]
        rows, grid = [], []
        for i in range(0, len(GRID), WIDTH):
            tick = perf_counter_ns()
            proposal = (range(i, i + WIDTH), ["grid"] * WIDTH, [])
            step, group = batch(file, tick, rows, first, proposal)
            rows.extend(group)
            grid.append(step)
    # Detect a malformed path before committing a panel to the search lock.
    for path in paths:
        for rule in PLAN["rules"]:
            replay(log, path, rule)
    return dict(paths=paths, grid=grid)


def replay(log, path, rule):
    """Check branch identity, ordering, and the raw/replacement TPE trial numbers."""
    prefix = path["prefix"]
    original = log.bill(prefix, PREFIX)["rows"]
    tail = path["tails"]["new"]
    new_ids = [log.rows[i]["config"] for i in tail["attempts"]]
    reason, expected = allocation(original, rule, new_ids)
    decision = path["decisions"][rule]
    branch = "repeat" if reason in ("close", "fixed") else "new"
    if decision["reason"] != reason or decision["branch"] != branch:
        raise ValueError("Invalid allocation")
    step = path["tails"][branch].copy()
    step["coordinator"] = duration(step["coordinator"]) + duration(
        decision["coordinator"]
    )
    batches = prefix + [step]
    rows = log.bill(batches, PLAN["budget"])["rows"]
    ids = [r["config"] for r in rows]
    if ids[:WIDTH] != start_ids(path["seed"]) or ids[PREFIX:] != expected:
        raise ValueError("Wrong start or finalists")
    seen, trial = set(), 0
    for j, item in enumerate(batches):
        end = (j + 1) * WIDTH
        group = rows[end - WIDTH : end]
        if len(group) != WIDTH or item["top"] != shortlist(rows[:end]):
            raise ValueError("Invalid batch or shortlist")
        fresh = j < len(prefix) or branch == "new"
        audit = fresh and path["method"] == "tpe"
        if len(item["sources"]) != WIDTH or len(item["tpe"]) != (WIDTH if audit else 0):
            raise ValueError("Missing proposal audit")
        for k, r in enumerate(group):
            if r["role"] != ("first" if fresh else "repeat"):
                raise ValueError("Invalid occurrence")
            if audit:
                raw, number = item["tpe"][k]
                duplicate = raw in seen
                if (raw != r["config"]) != duplicate or number != trial + duplicate:
                    raise ValueError("Invalid TPE replacement")
                trial = number + 1
            seen.add(r["config"])
    return batches
