"""Replay a memory-constrained llama.cpp search on CPU with no model or network.

The rows come from benchmarks/discrete/smol.json, in grid ID order.
Each recorded process ran PG1536+24 and PG128+96. We minimize the long
request latency and charge the full original evaluation, including both
profiles. Reading this table incurs no real GPU time or service charges.
A full sweep needs 24 slots. If the grid fits your budget, comparing every
row avoids missing a feasible setting.
"""

import argparse
from itertools import product

import hyponic as hp

SPACE = {
    "threads": [2, 8],
    "layers": [32, 33],
    "flash": ["off", "on"],
    "batch_ubatch": [(128, 128), (256, 128), (2048, 512)],
}
GRID = [dict(zip(SPACE, values)) for values in product(*SPACE.values())]
BASE = 23  # Effective default on the measurement host.
SLOTS = 20

# pass0: latency (nearest us), peak device memory (ceiling MiB), cost (nearest ms).
SEARCH = [
    (318438, 709, 3618),
    (344049, 701, 3660),
    (241105, 809, 3138),
    (235269, 681, 3007),
    (268277, 673, 2987),
    (167021, 761, 2609),
    (326877, 715, 3636),
    (353846, 711, 4080),
    (214191, 813, 2960),
    (210512, 691, 2798),
    (239169, 685, 2911),
    (130230, 767, 2440),
    (335000, 709, 3862),
    (358410, 701, 3659),
    (240979, 809, 3473),
    (244482, 681, 2884),
    (268813, 673, 3008),
    (151504, 761, 2504),
    (295864, 715, 3553),
    (346642, 711, 3786),
    (220784, 813, 3784),
    (216318, 691, 2845),
    (319048, 685, 3937),
    (134788, 767, 2381),
]
# pass1: a separate latency and peak reading. Used only after selection.
CHECK = [
    (302849, 709),
    (331040, 701),
    (235992, 809),
    (236437, 681),
    (275977, 673),
    (174240, 761),
    (265101, 715),
    (303042, 711),
    (217103, 813),
    (196757, 691),
    (232833, 685),
    (129981, 767),
    (315035, 709),
    (358872, 701),
    (231960, 809),
    (248419, 681),
    (270620, 673),
    (144194, 761),
    (293796, 715),
    (336906, 711),
    (217494, 813),
    (201741, 691),
    (221421, 685),
    (134625, 767),
]


def evaluate(params):
    latency, peak, cost = SEARCH[GRID.index(params)]
    return hp.Measurement(latency, cost, constraints=(peak,))


def search(memory):
    study = hp.Study(
        SPACE,
        method="local",
        initial=[GRID[BASE]],
        limits=(memory,),
        seed=42,
        population_size=5,
        max_evals=SLOTS,
        unique=True,
    )
    study.run(evaluate)
    return study


def report(study, requests):
    result = study.result
    (memory,) = study.limits
    trials = study.trials
    cost = sum(t.cost for t in trials)
    print(
        f"SmolLM2 replay | {memory} MiB cap | {len(trials)}/{SLOTS} slots | "
        f"{result.n_evals} evaluations | recorded search cost {cost / 1000:.3f} s"
    )
    if result.best_params is None:
        print("No feasible setting among the evaluated points.")
        return
    winner = GRID.index(result.best_params)
    print(
        f"Selected ID {winner} | {result.best_value / 1000:.3f} ms in search | {result.best_params}"
    )
    base_us, base_peak = CHECK[BASE]
    check_us, check_peak = CHECK[winner]
    print(
        f"Check | baseline ID {BASE}: {base_us / 1000:.3f} ms, {base_peak} MiB | "
        f"ID {winner}: {check_us / 1000:.3f} ms, {check_peak} MiB"
    )
    if check_peak > memory:
        print("The selection failed the independent memory check.")
    elif base_peak > memory:
        print("Selection fits. Baseline exceeds the cap. Payback is undefined.")
    else:
        saving = base_us - check_us
        net = saving * requests - cost * 1000
        print(f"Net time saved over {requests} requests: {net / 1e6:+.3f} s")
        if saving > 0:
            print(f"Break-even: {(cost * 1000 + saving - 1) // saving} requests")
        else:
            print("No faster than baseline. No finite break-even.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--memory", type=int, default=737, help="peak device MiB")
    parser.add_argument("--requests", type=int, default=20000, help="serial requests")
    args = parser.parse_args()
    if args.memory < 0 or args.requests < 1:
        parser.error("Use a nonnegative MiB cap and a positive number of requests.")
    report(search(args.memory), args.requests)


if __name__ == "__main__":
    main()
