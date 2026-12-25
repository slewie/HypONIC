Advanced guide
==============

Installation
------------

Install model search and plotting dependencies from a source checkout.
The example uses the experimental ABC optimizer.

::

    $ python -m pip install ".[sklearn,plot]"

Example
-------

.. code-block:: python

   from sklearn.svm import SVC
   from sklearn.datasets import load_wine

   from hyponic.optimizers.swarm_based.ABC import ABC
   from hyponic.hyponic import HypONIC

   X, y = load_wine(return_X_y=True)
   model = SVC()

   hyperparams = {
       "C": (0.01, 1),
       "kernel": ["linear", "poly", "rbf", "sigmoid"],
       "degree": [2, 3, 4, 5],
   }

   optimizer_kwargs = {
       "epoch": 10,
       "population_size": 10,
   }

   hyponic = HypONIC(model, X, y, metric="accuracy", optimizer=ABC, **optimizer_kwargs)
   hyponic.optimize(hyperparams, verbose=True)
   print(hyponic.get_optimized_parameters())
   print(hyponic.get_optimized_metric())
   print(hyponic.get_optimized_model())
   hyponic.visualize_history_time()
   hyponic.visualize_history_fitness()

Models
------

Use estimators that support ``sklearn.base.clone``. Each fold starts from
an independent instance. Models that cannot be cloned are rejected before
training. A precomputed kernel must be square. Both training and validation
inputs use training columns only.

We have implemented default hyperparameters for several sklearn models. You can check them in the config/sklearn_models.py. For example, if you want to optimize the hyperparameters of the SVC model:

.. code-block:: python

   hyponic = HypONIC(SVC(), X, y, metric="accuracy")
   hyponic.optimize()
   print(hyponic.get_optimized_parameters())
   print(hyponic.get_optimized_metric())
   print(hyponic.get_optimized_model())

Each candidate is fitted on fresh clones using the same validation splits.
Keep a test partition outside the search. Calling get_optimized_model fits
the winner once on all supplied training data and caches the result.
Changing the returned parameter dictionary leaves the selected model and
its pending refit unchanged. A generator of train and validation indices is
saved for repeated searches. Splitter objects generate splits once per search.

Metrics
-------

Use accuracy with classifiers that only predict labels. By default, classifiers
use binary cross-entropy or multiclass log loss and must provide class
probabilities. Regressors default to mean squared error. The metric is
averaged over validation folds.

Precision, recall, F1 and F-beta use a positive label of 1 by default.
For other labels, pass a scorer with the positive class specified.

.. code-block:: python

   from hyponic import f1_score
   from sklearn.metrics import make_scorer

   dog_f1 = make_scorer(f1_score, pos_label="dog")

Use ``scoring=dog_f1`` with a binary dataset containing the label "dog".
For multiclass data choose an averaging strategy such as ``scoring="f1_macro"``.

::

   from sklearn.calibration import CalibratedClassifierCV
   from hyponic import log_loss

   model = CalibratedClassifierCV(SVC(), cv=3)
   HypONIC(model, X, y, metric="log_loss")
   HypONIC(model, X, y, metric=log_loss)

Also, you can create your custom metric function and pass it to the HypONIC class, you can mark it with @minimize_metric or @maximize_metric decorator. If you don't mark it, it will be considered as a metric to minimize.

.. code-block:: python

   from hyponic import minimize_metric
   from sklearn.metrics import accuracy_score

   @minimize_metric
   def custom_metric(y_true, y_pred):
       return 1 - accuracy_score(y_true, y_pred)

   HypONIC(model, X, y, metric=custom_metric)

Optimizers
----------

HypONIC supports several swarm-based, physic-based and genetic-based algorithms. You can use them by passing them as a parameter to the HypONIC class, by default it uses Inertia Weight PSO. You can also pass the parameters of the optimizer as a dictionary to the HypONIC class.

Use ``early_stopping`` to stop when the best score stays constant. PSO, IWPSO
and GA also accept ``seed`` and ``max_evals``. These optimizers initialize the
population in one vectorized step and evaluate candidates sequentially.
They accept ``mode="multithread"`` and ``n_workers`` for compatibility only.

.. code-block:: python

   from hyponic import GA

   solver = GA(seed=7, population_size=4, epoch=3, max_evals=9)
   point, score = solver.solve({
       "fit_func": lambda x: x @ x,
       "lb": [-2.0], "ub": [2.0], "minmax": "min",
   })
   history = solver.history
   assert solver.n_evals == 9
   assert history.get_global_best()[1] == score

This run evaluates four initial candidates, four offspring and one final
candidate. Each objective call receives an independent copy of the point.
If the initial batch has no finite score, the solver raises ``ValueError``.
For a later batch without a finite score, ``history.get_current_best()``
returns ``(None, None)`` and the current history arrays record ``NaN``.
The global best remains available. A new call to ``solve`` starts a fresh
history and leaves the previous history's results intact.

You can create your own optimizers by inheriting the BaseOptimizer class and overriding the evolve method. This method used for one iteration on the meta heuristic algorithm.
