"""Training sees paired labels. Routing receives prompt text only."""

from dataclasses import dataclass
from itertools import product

import numpy as np
from scipy.sparse import hstack
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler

from .protocol import Limits, Outcomes

# Bump when feature extraction, threshold semantics or random streams change.
TRANSFORM_VERSION = 1
VOCAB = (256, 1024, 4096, 16384)
PENALTY = (0.1, 1.0, 10.0, 100.0)
CUTS = (-np.inf, *(i / 80 for i in range(-20, 21)), np.inf)
SPACE = {
    "vocab": range(len(VOCAB)),
    "alpha": range(len(PENALTY)),
    "cut": range(len(CUTS)),
}


def definition():
    """Bind policy indices to their meanings, including both infinite endpoints."""
    return dict(
        transform_version=TRANSFORM_VERSION,
        vocabulary=list(VOCAB),
        ridge_penalty=list(PENALTY),
        thresholds=[str(t) for t in CUTS],
        axes=list(SPACE),
    )


@dataclass(frozen=True)
class Policy:
    kind: str
    cut: int = 0
    vocab: int = 0
    alpha: int = 0
    seed: int = 0


def decode(params):
    if set(params) != set(SPACE) or any(
        type(params[name]) is not int or params[name] not in choices
        for name, choices in SPACE.items()
    ):
        raise ValueError("Invalid policy coordinates")
    return Policy("ridge", **params)


def grid():
    for coords in product(*SPACE.values()):
        yield decode(dict(zip(SPACE, coords)))


def lengths(texts):
    return np.array([len(text) for text in texts])


class Router:
    def __init__(self, texts, outcomes):
        if len(texts) != len(outcomes.correct):
            raise ValueError("Training labels do not match questions")
        y = outcomes.correct.astype(float)
        gain = y[:, 1] - y[:, 0]
        size = lengths(texts)
        self.quantiles = np.percentile(size, np.arange(101))
        self.quantiles[[0, -1]] = [-np.inf, np.inf]
        self.scale = StandardScaler().fit(np.log1p(size[:, None]))
        self.words, self.models = {}, {}
        for v, limit in enumerate(VOCAB):
            vectorizer = TfidfVectorizer(
                max_features=limit, ngram_range=(1, 2), min_df=2
            )
            self.words[v] = vectorizer.fit(texts)
            x = self._features(v, texts)
            for a, alpha in enumerate(PENALTY):
                self.models[v, a] = Ridge(alpha=alpha, solver="lsqr", tol=1e-6).fit(
                    x, gain
                )

    def _features(self, v, texts):
        size = self.scale.transform(np.log1p(lengths(texts)[:, None]))
        return hstack((self.words[v].transform(texts), size), format="csr")

    def decide(self, texts, policy, *, stream=0):
        """One deployed policy. No other predictions or outcomes are needed."""
        if policy.kind == "ridge":
            v = policy.vocab
            model = self.models[v, policy.alpha]
            return model.predict(self._features(v, texts)) >= CUTS[policy.cut]
        if policy.kind == "mix":
            return (
                np.random.default_rng([policy.seed, stream]).random(len(texts))
                < policy.cut / 100
            )
        if policy.kind in ("long", "short"):
            mask = lengths(texts) >= self.quantiles[policy.cut]
            return mask if policy.kind == "long" else ~mask
        if policy.kind in ("cheap", "strong"):
            return np.full(len(texts), policy.kind == "strong")
        raise ValueError(policy.kind)

    def predict_grid(self, texts):
        """Share training and feature transforms across validation proposals."""
        estimates = {}
        for v in self.words:
            x = self._features(v, texts)
            for a in range(len(PENALTY)):
                estimates[v, a] = self.models[v, a].predict(x)
        return estimates


@dataclass
class Validation:
    router: Router
    prompts: list[str]
    estimates: dict
    outcomes: Outcomes
    limits: Limits

    @classmethod
    def prepare(cls, router, prompts, outcomes):
        return cls(
            router, prompts, router.predict_grid(prompts), outcomes, outcomes.limits()
        )

    def score(self, policy):
        if policy.kind == "ridge":
            choices = self.estimates[policy.vocab, policy.alpha] >= CUTS[policy.cut]
        else:
            choices = self.router.decide(self.prompts, policy)
        return self.outcomes.score(choices)

    def __call__(self, params):
        return self.limits.loss(self.score(decode(params)))
