Simple guide
============

Installation
------------

From a source checkout, install the model search dependencies.

.. code-block:: sh

   python -m pip install ".[sklearn]"

Function search and SQLite recovery use the base installation. The finite
grid methods in the 0.2.0 candidate support measured limits and duplicate
repair. Use a list, range or Choice for every axis with ``unique=True``.

.. code-block:: python

   import hyponic as hp

   result = hp.minimize(
       lambda p: hp.Measurement(8 - p["size"], 1, (100 * p["size"],)),
       {"size": range(1, 5)}, method="local", unique=True,
       initial=[{"size": 4}], limits=(300,), max_evals=4, seed=7,
   )
   assert result.best_params == {"size": 3}

Memory budget example
---------------------

After installing from the checkout, run the archived SmolLM2 example
with the same interpreter. It uses only the base package. The first
pass chooses from 20 visited settings. A second pass checks the winner.

.. code-block:: sh

   python -I examples/memory_budget.py
   python -I examples/memory_budget.py --memory 800 --requests 20000

The cap filters measured settings. Individual trials can exceed it.
At 737 MiB the original configuration and four other trials exceed the cap.
At 800 MiB both settings fit, so the example can estimate break-even
from the recorded process costs and the per-request time saved.
See the `walkthrough <https://github.com/slewie/HypONIC/blob/main/docs/finite-search.md#memory-budget-walkthrough>`_
for the measurement units and journal recovery.

Model selection
---------------

Keep the test set separate until the search is complete. Use an estimator
that supports ``sklearn.base.clone``. Put any learned preprocessing in a
pipeline so that each training fold fits its own transformations.

.. code-block:: python

   from sklearn.datasets import load_iris
   from sklearn.model_selection import train_test_split
   from sklearn.tree import DecisionTreeClassifier

   import hyponic as hp

   X, y = load_iris(return_X_y=True)
   X_train, X_test, y_train, y_test = train_test_split(
       X, y, stratify=y, test_size=0.2, random_state=42
   )
   model = DecisionTreeClassifier(random_state=42)
   search = hp.HypONIC(
       model, X_train, y_train, metric="accuracy", optimizer=hp.Random,
       cv=3, refit=True, seed=42, max_evals=3,
   )
   params, score = search.optimize({"max_depth": [1, 2, 3]})
   winner = search.get_optimized_model()
   assert search.n_fits_ == 3 * 3 + 1
   assert winner is search.get_optimized_model()
   assert not hasattr(model, "tree_")
   print(params, score, winner.score(X_test, y_test))

Migration from 0.1.1
--------------------

The return value of ``optimize`` is still a pair of parameters and a score.
The score is now the mean on validation folds. Establish a fresh baseline
before comparing results with older runs that measured training performance.

All candidates share the same splits. The default is five folds. Here three
candidates and three folds cost nine top-level fits. With ``refit=True`` a
tenth fit trains the winner on all training rows. By default this fit happens
on the first call to ``get_optimized_model()``. Both paths cache the winner.

Use ``metric`` for a HypONIC metric or ``scoring`` for a scikit-learn scorer.
Scorers are maximized. Use accuracy for label-only classifiers and
an estimator with ``predict_proba`` for probability losses. HypONIC reads
the probability column order from ``classes_``. For binary F1 with string
labels, import ``make_scorer`` from ``sklearn.metrics`` and pass
``scoring=make_scorer(hp.f1_score, pos_label="dog")`` to ``HypONIC``.

Search controls
---------------

All built-in numeric optimizers accept ``seed``, ``population_size`` and
``max_evals``. Set the estimator's random state separately. The budget
includes initialization. For model search each evaluation covers a whole
candidate across folds. For a Study, cached proposals and cancellations
before execution take a slot without increasing ``n_evals``.

Model search and low-level ``solve`` evaluate objectives sequentially. For a function
objective, install the ``parallel`` extra to use worker processes with
``minimize``, or use ``minimize_async`` for awaitable objectives.
SA, ABC, ACO, CS and GWO remain experimental. Use them with ``solve`` or
``HypONIC``. Each has a local generator, so pass ``seed`` directly. Both
execution modes draw the initial points in a single array.
