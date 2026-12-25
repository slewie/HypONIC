Simple Guide
============

Installation
------------

Install model search dependencies from a source checkout.

::

    $ python -m pip install ".[sklearn]"

Example
-------

.. code-block:: python

   from sklearn.datasets import load_diabetes
   from sklearn.ensemble import RandomForestRegressor

   from hyponic.metrics.regression import mse
   from hyponic.optimizers.swarm_based.PSO import PSO
   from hyponic.hyponic import HypONIC

   X, y = load_diabetes(return_X_y=True)
   model = RandomForestRegressor()

   hyperparams = {
       "min_samples_split": (0.01, 0.9),
       "min_samples_leaf": (0.01, 0.9),
       "min_weight_fraction_leaf": (0.0, 0.5),
       "min_impurity_decrease": (0.0, 0.9),
       "criterion": ["absolute_error", "squared_error"],
   }

   optimizer_kwargs = {
       "population_size": 4,
       "max_evals": 8,
       "seed": 42
   }

   hyponic = HypONIC(model, X, y, mse, PSO, **optimizer_kwargs)
   hyponic.optimize(hyperparams, verbose=True)

   print(hyponic.get_optimized_parameters())
   print(hyponic.get_optimized_metric())
   print(hyponic.get_optimized_model())

Models
------

The models must be a scikit-learn compatible model. It must have a fit method and a predict method. In the future, we will add support for other frameworks.

Metrics
-------

In the library we have implemented the most common metrics for classification and regression. They can be passed to optimizer as a function or as a string.

Optimizers
----------

We have implemented swarm-based, physics-based and genetic algorithms. These algorithms have their parameters that can be passed to the optimizer as a dictionary.
All optimizers have a common parameters, such as:

   + epoch: number of iterations
   + population_size: number of individuals in the population
   + early_stopping: number of iterations without improvement to stop the optimization
   + minmax: 'min' or 'max', depending on whether the problem is a minimization or maximization problem
   + verbose: True or False, depending on whether you want to print the progress of the optimization
   + mode: 'single' or 'multithread'
   + n_workers: positive worker count for optimizers that use threaded initialization

PSO, IWPSO and GA evaluate objectives sequentially in both modes. They also
accept a local random seed (``seed``) and an objective call limit
(``max_evals``). The limit includes the initial population and failed calls.

Optimization
------------

Pass the training partition to HypONIC and call optimize with a parameter
space. Each candidate is evaluated on the same validation folds. Use
``cv`` to select a splitter or a number of folds. The default is five.
The optimized metric is the mean validation score. To evaluate the selected
model on a separate test partition, call get_optimized_model. This fits one
clone on the complete training partition and caches it for later calls.
