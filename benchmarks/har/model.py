"""Training-only input, fold-local PCA and group ridge."""

from dataclasses import dataclass
from hashlib import sha256
from io import BytesIO
from zipfile import ZipFile

import numpy as np

ARCHIVE = "c00b803081a5c797cd5e4b83700a9810b38d53d9d84e01917e090e1fdbc81031"
FEATURES = "b384889885b1c8680ecf250e0e605b4c79536cdf09ce9f2fa7225a3c6773b5c7"
GROUPS = ((30, 1, 22, 27, 16), (14, 3, 19, 7, 21), (26, 5, 28, 6, 23))
DEV = sum(GROUPS, ())
TRANSFER = (8, 15, 29, 11, 25, 17)
PREFIX = "UCI HAR Dataset/"


def require(condition, message):
    if not condition:
        raise ValueError(message)


@dataclass
class Sample:
    x: np.ndarray
    y: np.ndarray
    people: np.ndarray

    def subset(self, ids):
        keep = np.isin(self.people, ids)
        return Sample(self.x[keep], self.y[keep], self.people[keep])

    def counts(self):
        return {
            str(p): self.y[self.people == p].sum(0).astype(int).tolist()
            for p in np.unique(self.people)
        }


def read_rows(archive, ids):
    raw = archive.read_bytes()
    require(sha256(raw).hexdigest() == ARCHIVE, "Unexpected UCI archive")
    with ZipFile(BytesIO(raw)) as outer:
        inner = outer.read("UCI HAR Dataset.zip")
    with ZipFile(BytesIO(inner)) as z:
        require(
            sha256(z.read(PREFIX + "features.txt")).hexdigest() == FEATURES,
            "Unexpected feature order",
        )
        root = PREFIX + "train/"
        people = np.loadtxt(z.open(root + "subject_train.txt"), dtype=int)
        require(
            people.shape == (7352,) and set(people) == set(DEV + TRANSFER),
            "Training IDs",
        )
        keep = np.isin(people, ids)

        def selected(name):
            # Skip unselected rows as bytes. Never parse their labels or features.
            with z.open(root + name + "_train.txt") as f:
                return np.loadtxt(
                    line for line, use in zip(f, keep, strict=True) if use
                )

        x = selected("X")
        labels = selected("y")
    require(x.shape == (keep.sum(), 561) and np.isfinite(x).all(), "Training features")
    require(
        labels.shape == (len(x),) and np.isin(labels, np.arange(1, 7)).all(),
        "Training labels",
    )
    sample = Sample(x, np.eye(6)[labels.astype(int) - 1], people[keep])
    require(
        set(sample.people) == set(ids) and np.min(list(sample.counts().values())) > 0,
        "Missing subject or class",
    )
    return sample


@dataclass
class Fold:
    train: np.ndarray
    targets: np.ndarray
    valid: np.ndarray
    mean: np.ndarray
    actual: np.ndarray
    variance: np.ndarray
    cross: np.ndarray

    @classmethod
    def fit(cls, train, valid):
        require(not set(train.people).intersection(valid.people), "Subject overlap")
        mu, scale = train.x.mean(0), train.x.std(0)
        scale[scale == 0] = 1
        a = (train.x - mu) / scale
        axes = np.linalg.svd(a, full_matrices=False)[2][:100].T
        z = a @ axes
        v = ((valid.x - mu) / scale) @ axes
        ybar = train.y.mean(0)
        y = train.y - ybar
        return cls(z, y, v, ybar, valid.y, (z * z).mean(0), z.T @ y / len(z))

    def solve(self, point):
        penalty = 10.0 ** (-2 + 4 * np.repeat(point, 100 // len(point)))
        return self.cross / (self.variance + penalty)[:, None], penalty

    def evaluate(self, point, gradient=False):
        w, lam = self.solve(point)
        residual = self.valid @ w + self.mean - self.actual
        loss = float(np.sum(residual**2) / len(self.valid))
        if not gradient:
            return loss
        dw = -4 * np.log(10) * w * (lam / (self.variance + lam))[:, None]
        derivative = 2 * (self.valid.T @ residual) / len(self.valid) * dw
        return loss, derivative.reshape(len(point), -1).sum(axis=1)

    def verify(self):
        # Preflight on a training-only slice, not validation or transfer labels.
        z, y = self.train, self.targets
        x = np.linspace(-0.7, 0.7, 10)
        expanded = x.repeat(5)
        w, lam = self.solve(x)
        require(np.array_equal(w, self.solve(expanded)[0]), "Nested penalties")
        direct = np.linalg.solve(z.T @ z / len(z) + np.diag(lam), z.T @ y / len(z))
        error = float(np.max(abs(direct - w)))
        check = Fold(
            z, y, z[:128], self.mean, y[:128] + self.mean, self.variance, self.cross
        )
        finite = np.array(
            [
                (check.evaluate(expanded + h) - check.evaluate(expanded - h)) / 2e-5
                for h in np.eye(50) * 1e-5
            ]
        )
        grad_error = float(np.max(abs(finite - check.evaluate(expanded, True)[1])))
        require(error < 1e-9 and grad_error < 1e-7, "Ridge preflight")
        return [error, grad_error]

    def transfer(self, point, people):
        w, _ = self.solve(point)
        pred = self.valid @ w + self.mean
        errors = ((pred - self.actual) ** 2).sum(1)
        actual = self.actual.argmax(1)
        correct = pred.argmax(1) == actual

        def balanced(mask):
            return float(
                np.mean([correct[mask & (actual == k)].mean() for k in range(6)])
            )

        subjects = {
            str(p): [float(errors[people == p].mean()), balanced(people == p)]
            for p in np.unique(people)
        }
        return dict(
            subjects=subjects,
            loss=float(np.mean([v[0] for v in subjects.values()])),
            accuracy=balanced(np.ones(len(people), dtype=bool)),
        )
