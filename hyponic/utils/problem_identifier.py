import numpy as np
from enum import Enum


class ProblemType(Enum):
    """
    This class is used to identify the problem type using dataset. It can be used for regression and classification only
    """

    REGRESSION = 1
    BINARY_CLASSIFICATION = 2
    MULTICLASS_CLASSIFICATION = 3


class ProblemIdentifier:
    """Infer a single-output task, preferring explicit hints and estimator tags."""

    def __init__(self, y, problem_type=None, model=None):
        self.y = np.asarray(y)
        self.problem_type = problem_type
        self.model = model

    def get_problem_type(self):
        hint = self.problem_type
        if isinstance(hint, ProblemType):
            return hint
        if hint is not None and hint != "classification":
            try:
                return ProblemType[hint.upper()]
            except (KeyError, AttributeError) as exc:
                raise ValueError(f"Unknown problem_type {hint!r}") from exc
        if hint is None and hasattr(self.model, "__sklearn_tags__"):
            hint = self.model.__sklearn_tags__().estimator_type
        if hint is None:
            hint = getattr(self.model, "_estimator_type", None)
        if hint == "regressor" or (hint is None and self.y.dtype.kind == "f"):
            return ProblemType.REGRESSION
        if len(np.unique(self.y)) == 2:
            return ProblemType.BINARY_CLASSIFICATION
        return ProblemType.MULTICLASS_CLASSIFICATION
