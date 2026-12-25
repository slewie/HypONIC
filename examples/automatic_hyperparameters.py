"""Tune a classifier on training folds, then score it on a separate test set."""

from sklearn.datasets import load_wine
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier

from hyponic import HypONIC

X, y = load_wine(return_X_y=True)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, stratify=y, test_size=0.2, random_state=42
)
model = DecisionTreeClassifier(random_state=42)
search = HypONIC(
    model,
    X_train,
    y_train,
    scoring="accuracy",
    cv=3,
    max_evals=15,
    seed=42,
    refit=True,
)
params, validation_accuracy = search.optimize()
winner = search.get_optimized_model()
assert winner is search.get_optimized_model()
assert search.n_fits_ == 3 * len(search.cv_results_["params"]) + 1
assert not hasattr(model, "tree_")
print(params, validation_accuracy, search.n_fits_)
print(accuracy_score(y_test, winner.predict(X_test)))
