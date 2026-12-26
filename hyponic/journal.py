"""Local single-writer journal. Replay optimizer events, never objective calls."""

import json
import secrets
import sqlite3
from contextlib import contextmanager
from dataclasses import dataclass

import numpy as np

from .space import Discrete


@dataclass(frozen=True)
class Measurement:
    """A score and a confirmed charge in integer units chosen by the caller."""

    value: int | float
    cost: int
    constraints: tuple[int | float, ...] = ()


@dataclass(frozen=True)
class Budget:
    confirmed: int
    reserved: int
    limit: int | None
    soft: bool
    overrun: bool


def units(value):
    if type(value) is not int or value < 0:
        raise ValueError("Costs must be non-negative integer units")
    return value


def _typed(obj):
    # Preserve list/tuple, integer/boolean and mapping order across restarts.
    if isinstance(obj, np.generic):
        value = obj.item()
        if isinstance(value, np.generic):
            raise TypeError(f"Unsupported journal scalar: {obj.dtype}")
        return [str(obj.dtype), _typed(value)]
    if type(obj) in (str, bool, int, float, type(None)):
        return obj
    if type(obj) in (list, tuple):
        return [type(obj).__name__, [_typed(v) for v in obj]]
    if type(obj) is dict:
        return ["dict", [[_typed(k), _typed(v)] for k, v in obj.items()]]
    raise TypeError(f"Unsupported journal parameter type: {type(obj).__name__}")


def encode(obj):
    return json.dumps(_typed(obj), allow_nan=False, separators=(",", ":"))


class Journal:
    """Own one SQLite file exclusively for the lifetime of a study."""

    def __init__(
        self,
        path,
        *,
        versions,
        run_id="default",
        deterministic=False,
        max_cost=None,
        cost_bound=None,
    ):
        if not isinstance(run_id, str) or not run_id.strip():
            raise ValueError("run_id must be a nonempty string")
        if (
            not isinstance(versions, dict)
            or not {"data", "model", "evaluator"} <= versions.keys()
        ):
            raise ValueError("Provide data, model and evaluator versions")
        if not all(
            isinstance(s, str) and s.strip() for pair in versions.items() for s in pair
        ):
            raise ValueError("Version names and values must be nonempty strings")
        if type(deterministic) is not bool:
            raise TypeError("deterministic must be a boolean")
        self.path = path
        self.run_id = run_id
        self._context = encode(dict(sorted(versions.items())))
        self._cache = deterministic
        self._limit = None if max_cost is None else units(max_cost)
        self._bound = None if cost_bound is None else units(cost_bound)
        self._db = None
        self._bound_study = False
        self._spent = self._reserved = 0
        self._overrun = False
        self._new_config = None

    def __enter__(self):
        if self._db is not None or self._bound_study:
            raise RuntimeError("Use a new Journal for each session")
        db = sqlite3.connect(self.path, timeout=0)
        try:
            db.execute("PRAGMA locking_mode=EXCLUSIVE")
            db.execute("PRAGMA synchronous=FULL")
            db.executescript("""
                BEGIN EXCLUSIVE;
                CREATE TABLE IF NOT EXISTS runs (
                    run_id TEXT PRIMARY KEY, config TEXT NOT NULL, seed TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS cost_stops (
                    run_id TEXT PRIMARY KEY, generation INTEGER NOT NULL,
                    batch_size INTEGER NOT NULL
                );
                CREATE TABLE IF NOT EXISTS trials (
                    run_id TEXT, id INTEGER, generation INTEGER, params TEXT, seed INTEGER,
                    repeat INTEGER, cache_key TEXT, status TEXT, reply TEXT,
                    PRIMARY KEY (run_id, id)
                );
                CREATE INDEX IF NOT EXISTS lookup ON trials(cache_key, status);
                COMMIT;
            """)
        except Exception:
            db.close()
            raise
        self._db = db
        return self

    def __exit__(self, *exc):
        self._db.close()
        self._db = None

    @property
    def db(self):
        if self._db is None:
            raise RuntimeError("Open the Journal with a context manager")
        return self._db

    @property
    def budget(self):
        return Budget(
            self._spent,
            self._reserved,
            self._limit,
            self._limit is not None and self._bound is None,
            self._overrun,
        )

    def bind(self, space, method, max_evals, seed, options):
        if self._bound_study:
            raise RuntimeError("A Journal can only own one study")
        if seed is not None and (
            isinstance(seed, bool)
            or not isinstance(seed, (int, np.integer))
            or seed < 0
        ):
            raise ValueError("seed must be a non-negative integer or None")
        if options.get("limits"):
            self._context = encode(
                ("constraints-v2", self._context, options["limits"], options["scales"])
            )
        axes = [
            (k, "choice", d.values)
            if isinstance(d, Discrete)
            else (k, "float", d.bounds)
            for k, d in space.dimensions.items()
        ]
        config = encode(
            (
                1,
                np.__version__,
                self._context,
                self._cache,
                self._limit,
                self._bound,
                axes,
                method.__name__,
                max_evals,
                seed,
                dict(sorted(options.items())),
            )
        )
        row = self.db.execute(
            "SELECT config, seed FROM runs WHERE run_id=?", (self.run_id,)
        ).fetchone()
        if row is None:
            seed = secrets.randbits(64) if seed is None else int(seed)
            # Do not claim a run ID until the optimizer accepts its settings.
            self._new_config = (self.run_id, config, str(seed))
        else:
            if row[0] != config:
                raise ValueError(
                    "Incompatible run configuration or versions. Choose a new run_id"
                )
            seed = int(row[1])
        self._bound_study = True
        return seed

    def restore(self):
        if self._new_config is not None:
            with self.db:
                self.db.execute("INSERT INTO runs VALUES (?, ?, ?)", self._new_config)
            self._new_config = None
            return
        rows = self.db.execute(
            "SELECT id, generation, params, seed, repeat, reply FROM trials WHERE run_id=? ORDER BY id",
            (self.run_id,),
        )
        for trial_id, generation, params, seed, repeat, reply in rows:
            fields = json.loads(reply)
            if fields["status"] == "pending":
                fields["status"] = "unknown"
            self._account(fields)
            yield trial_id, generation, params, seed, bool(repeat), fields

    @contextmanager
    def issuing(self):
        """Commit all reservations, cache hits and the stop marker of one ask."""
        reserved = self._reserved
        try:
            with self.db:
                yield
        except BaseException:
            self._reserved = reserved
            raise

    def record_stop(self, generation, batch_size):
        self.db.execute(
            "INSERT INTO cost_stops VALUES (?, ?, ?)",
            (self.run_id, generation, batch_size),
        )

    def cost_stop(self):
        return self.db.execute(
            "SELECT generation, batch_size FROM cost_stops WHERE run_id=?",
            (self.run_id,),
        ).fetchone()

    def _account(self, fields):
        self._reserved += fields["reserved"]
        self._spent += fields["cost"] or 0
        if (self._limit is not None and self._spent > self._limit) or (
            self._bound is not None and (fields["cost"] or 0) > self._bound
        ):
            self._overrun = True

    def plan(self, params, repeat):
        key = None
        if self._cache and not repeat:
            key = encode((self._context, params))
            row = self.db.execute(
                "SELECT reply FROM trials WHERE cache_key=? AND status='completed' ORDER BY rowid DESC LIMIT 1",
                (key,),
            ).fetchone()
            if row:
                return "cached", key, json.loads(row[0])
            if self.db.execute(
                "SELECT 1 FROM trials WHERE cache_key=? AND run_id=? AND status='pending'",
                (key, self.run_id),
            ).fetchone():
                return "wait", None, None
        if self._overrun:
            return "stop", None, None
        if self._limit is not None:
            available = self._limit - self._spent - self._reserved
            if (self._bound is None and available <= 0) or (
                self._bound or 0
            ) > available:
                return "wait" if self._reserved else "stop", None, None
        return "pending", key, None

    @staticmethod
    def _fields(trial):
        return {
            key: value
            for key, value in vars(trial).items()
            if key not in ("id", "params", "seed", "repeat")
        }

    def reserve(self, trial, generation, key):
        fields = self._fields(trial)
        self.db.execute(
            "INSERT INTO trials VALUES (?,?,?,?,?,?,?,?,?)",
            (
                self.run_id,
                trial.id,
                generation,
                encode(trial.params),
                trial.seed,
                trial.repeat,
                key,
                trial.status,
                json.dumps(fields, allow_nan=False),
            ),
        )
        self._reserved += trial.reserved

    @property
    def reservation(self):
        return self._bound or 0

    @property
    def priced(self):
        return self._bound is not None or self._limit is not None

    def settle(self, previous, trial):
        fields = self._fields(trial)
        with self.db:
            cursor = self.db.execute(
                "UPDATE trials SET status=?, reply=? WHERE run_id=? AND id=? AND status IN ('pending','unknown')",
                (
                    trial.status,
                    json.dumps(fields, allow_nan=False),
                    self.run_id,
                    trial.id,
                ),
            )
            if cursor.rowcount != 1:
                raise RuntimeError("Trial was already settled")
        self._reserved -= previous.reserved
        self._account(fields)
