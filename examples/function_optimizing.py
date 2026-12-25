import hyponic as hp

result = hp.minimize(
    lambda cfg: (cfg["x"] - 0.3) ** 2,
    space={"x": hp.Float(-1, 1)},
    method="iwpso",
    max_evals=60,
    seed=42,
)
print(result.best_params, result.best_value, result.n_evals)
