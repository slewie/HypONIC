"""Round-robin, live paired searches with a shared two-point start."""

import json
import random

from . import calibrate
from . import scenario as s
from .observations import NS_PER_MS, number, read, require, stats, ticks


def order():
    rng = random.Random(s.SEED)
    for batch in range(s.BUDGET // s.WIDTH):
        for method in rng.sample(s.METHODS, len(s.METHODS)):
            yield batch, method


class Search:
    def __init__(self, method):
        from benchmarks.discrete.search import TPE, axes, point
        from hyponic import Study

        self.method = method
        self.space = axes(s.SHAPE)
        self.initial = [point(self.space, i) for i in (s.BASE, s.HAND)]
        if method == "tpe":
            self.engine = TPE(self.space, s.SEED, s.WIDTH, True)
        else:
            self.engine = Study(
                self.space,
                method=method,
                seed=s.SEED,
                initial=self.initial,
                max_evals=s.BUDGET,
                population_size=s.WIDTH,
                limits=(0,),
                unique=True,
            )

    def ask(self, batch):
        from benchmarks.discrete.search import index

        audit = []
        if self.method == "tpe":
            self.pending = []
            for j in range(s.WIDTH):
                trial, duplicate = self.engine.ask(
                    self.initial[j] if batch == 0 else None
                )
                raw = (
                    self.engine.study.get_trials(deepcopy=False)[trial.number - 1]
                    if duplicate
                    else trial
                )
                audit.append([index(self.space, raw.params), trial.number])
                self.pending.append(trial)
        else:
            self.pending = self.engine.ask(s.WIDTH)
        require(len(self.pending) == s.WIDTH, "Incomplete proposals")
        return dict(ids=[index(self.space, t.params) for t in self.pending], tpe=audit)

    def tell(self, runs):
        from hyponic import Measurement, Trial

        for t, r in zip(self.pending, runs, strict=True):
            # A failed deployment is a charged, infeasible observation. It has
            # no service score. All infeasible observations tie in feedback.
            ok = stats(r)["ok"]
            violation = int(not ok)
            value = r["wave"]["ms"] if ok else 0
            if self.method == "tpe":
                self.engine.study.tell(
                    t,
                    Trial(
                        0,
                        {},
                        0,
                        value=value,
                        constraints=(violation,),
                        violation=violation,
                    ).feedback,
                )
            else:
                self.engine.tell(t.id, Measurement(value, 0, (violation,)))


def execute(session):
    # Import the shared optimizer stack before timing any single method.
    import benchmarks.discrete.search  # noqa: F401

    from .live import clock, ms

    engines = {}
    batches = []
    for batch, method in order():
        tick = clock()
        if not batch:
            engines[method] = Search(method)
        engine = engines[method]
        proposal = engine.ask(batch)
        before = ms(tick)
        results = [
            session.attempt(0, f"{method}-{batch}-{i}", p)
            for i, p in enumerate(proposal["ids"])
        ]
        tick = clock()
        engine.tell(results)
        entry = dict(
            batch=batch, method=method, proposal=proposal, outcomes=s.digest(results)
        )
        path = session.root / f"{batch}-{method}.json"
        if path.exists():
            saved = json.loads(path.read_text())
            require(saved["entry"] == entry, "Changed batch on recovery")
            elapsed = session.charge(path)
        else:
            elapsed = session.commit(path, dict(entry=entry), tick, before)
        batches.append(dict(**entry, coordinator=elapsed))
        print(
            method, batch, proposal["ids"], [r["status"] for r in results], flush=True
        )
    return batches


def decision(groups, setup, deadline=None):
    """Charge completed pairs. A partial pair cannot affect the recommendation."""
    require(
        number(setup) and (deadline is None or number(deadline)),
        "Invalid search budget",
    )
    cost = ticks(setup)
    limit = ticks(deadline) if deadline is not None else None
    if limit is not None and cost >= limit:
        return dict(
            ids=[],
            cost=limit / NS_PER_MS,
            eligible=0,
            choice=None,
            keep=True,
            exhausted="setup",
        )
    eligible = []
    history = []
    for rows, overhead in groups:
        require(len(rows) == s.WIDTH, "Incomplete proposal pair")
        require(number(overhead), "Invalid coordinator cost")
        price = ticks(overhead) + sum(
            ticks(r["wall"]) + ticks(r["journal"]) for r in rows
        )
        if limit is not None and cost + price > limit:
            break
        cost += price
        for r in rows:
            point = r["key"]["point"]
            history.append(point)
            if stats(r)["ok"]:
                eligible.append((r["wave"]["ms"], point))
    pick = min(eligible)[1] if eligible else None
    return dict(
        ids=history,
        cost=cost / NS_PER_MS,
        eligible=len(eligible),
        **({"exhausted": "first pair"} if limit is not None and not history else {}),
        choice=pick,
        keep=pick is None or pick == s.BASE,
    )


def rounds(data):
    for j, ((batch, method), entry) in enumerate(
        zip(order(), data["batches"], strict=True)
    ):
        require((batch, method) == (entry["batch"], entry["method"]), "Wrong batch")
        yield batch, method, entry, data["runs"][j * s.WIDTH : (j + 1) * s.WIDTH]


def anchor_check(data, source):
    """Stop as soon as the recorded TPE evaluations no longer cover the proposals."""
    engine = Search("tpe")
    anchors = next(rows for i, m, _, rows in rounds(data) if i == 0 and m == source)
    for i, method, entry, rows in rounds(data):
        if method != "tpe":
            continue
        proposed = engine.ask(i)["ids"]
        if proposed != entry["proposal"]["ids"]:
            return i, proposed
        engine.tell(anchors if i == 0 else rows)
    return None


def selections(data, audit=False):
    runs = data["runs"]
    require(
        number(data["setup"]) and len(runs) == len(s.METHODS) * s.BUDGET,
        "Invalid search",
    )
    paths = {m: [] for m in s.METHODS}
    engines = {}
    seen = {m: set() for m in s.METHODS}
    trials = dict.fromkeys(s.METHODS, 0)
    for batch, method, entry, rows in rounds(data):
        proposal = entry["proposal"]
        ids = proposal["ids"]
        require(entry["outcomes"] == s.digest(rows), "Mismatched batch")
        require(batch != 0 or ids == [s.BASE, s.HAND], "Mismatched start")
        require(
            len(proposal["tpe"]) == (s.WIDTH if method == "tpe" else 0), "Invalid audit"
        )
        for i, (r, p) in enumerate(zip(rows, ids, strict=True)):
            key = r["key"]
            require(
                (key["label"], key["point"], key["block"])
                == (f"{method}-{batch}-{i}", p, 0)
                and p not in seen[method],
                "Wrong dispatch",
            )
            if method == "tpe":
                raw, num = proposal["tpe"][i]
                require(
                    type(raw) is int and 0 <= raw < len(s.POINTS) and type(num) is int,
                    "Invalid Optuna trial",
                )
                duplicate = raw in seen[method]
                require(
                    (raw != p) == duplicate and num == trials[method] + duplicate,
                    "Invalid Optuna trial",
                )
                trials[method] = num + 1
            seen[method].add(p)
        if audit:
            if not batch:
                engines[method] = Search(method)
            require(proposal == engines[method].ask(batch), "Changed proposals")
            engines[method].tell(rows)
        paths[method].append((rows, entry["coordinator"]))
    return {
        f"{m}-{mode}": decision(p, data["setup"], deadline)
        for m, p in paths.items()
        for mode, deadline in (("calls", None), ("time", s.DEADLINE_MS))
    }


def same_choices(saved, computed):
    # Older archives accumulated binary floats. Allow only sub-tick differences.
    def normalized(paths):
        return {
            key: dict(path, cost=ticks(path["cost"])) for key, path in paths.items()
        }

    return normalized(saved) == normalized(computed)


def load(directory, audit=False):
    calibration = calibrate.load(directory)
    data = read(directory, "search", calibration)
    choices = selections(data, audit)
    require(same_choices(data["choices"], choices), "Selection changed")
    require(
        data["margin"] == calibration["calibration"]["margin"], "Changed calibration"
    )
    require(
        ticks(data["setup"])
        + sum(
            ticks(c["cost"]) - ticks(data["setup"])
            for k, c in choices.items()
            if k.endswith("-calls")
        )
        <= ticks(data["elapsed"]),
        "Impossible charges",
    )
    return data


def main():
    from .live import collect, inputs

    args = inputs()
    cal = calibrate.load(args.out)
    with collect(args, "search", cal) as session:
        batches = execute(session)
        choices = selections(
            dict(runs=session.runs, setup=session.setup, batches=batches)
        )
        session.finish(
            batches=batches, choices=choices, margin=cal["calibration"]["margin"]
        )
    print(load(args.out, True)["choices"])


if __name__ == "__main__":
    main()
