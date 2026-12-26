"""A fixed single-GPU service with disjoint, generated document families."""

import hashlib
import json
import random
from itertools import product

from .. import grid, protocol, serving

CLIENTS = 2
SIZE = 32
WAVES = 100
WINDOWS = 10
TTFT_MS, END_MS = 150, 350
RAM_MIB, VRAM_MIB = 2048, 1536
BLOCKS = 6
LIMITS = {"calibration": 120, "search": 240, "holdout": 300}
METHODS = ("random", "local", "tpe")
SEED = 3701
BUDGET, WIDTH, DEADLINE_MS = 8, 2, 18_000
# M6 IDs encode threads, offload, attention, then the batch pair.
SHAPE = (2, 2, 2, 3)
POINTS = tuple(8 * i + j for i, j in product(range(8), (0, 3, 7)))
BASE, HAND = POINTS.index(63), POINTS.index(27)
ROOTS = {
    "warm": ("Warehouse copy", "Unload the following cartons", "Register"),
    "calibration": (
        "Incoming goods note",
        "Check items against the manifest",
        "Receive",
    ),
    "search": ("Supplier confirmation", "The shipment contains these lines", "Pack"),
    "holdout": (
        "Delivery reconciliation",
        "Quantities verified at the loading bay",
        "Counted",
    ),
}
ITEMS = (
    "safety labels",
    "shipping cartons",
    "metal clips",
    "paper rolls",
    "cable ties",
    "plastic trays",
    "brass fittings",
    "cotton gloves",
    "sealing tape",
    "storage bins",
)


def digest(data):
    raw = json.dumps(data, sort_keys=True, allow_nan=False, separators=(",", ":"))
    return hashlib.sha256(raw.encode()).hexdigest()


def documents(stage, block=0):
    """IDs never overlap across families or blocks. Answers are generated offline."""
    title, intro, action = ROOTS[stage]
    key = 100 + 10 * list(ROOTS).index(stage) + block
    rng = random.Random(key)
    records = []
    for i, suffix in enumerate(
        rng.sample(range(100000), SIZE if stage != "warm" else CLIENTS)
    ):
        answer = f"{key}{suffix:05d}"
        lines = [
            f"{title} for depot {rng.randrange(10, 99)}. Dispatch ticket {rng.randrange(10000, 99999)}.",
            intro + ".",
        ]
        for _ in range(2 if i % 2 == 0 else 24):
            lines.append(
                f"{action} {rng.randrange(1, 90)} units of {rng.choice(ITEMS)} from aisle {rng.randrange(1, 30)}."
            )
        lines.append(f"Purchase order number: {answer}")
        records.append(dict(text="\n".join(lines), answer=answer))
    rng.shuffle(records)
    return records


def payload(text):
    return dict(
        serving.request(text),
        prompt=(
            "<|im_start|>system\nExtract the purchase order number. Return only the eight digits.<|im_end|>\n"
            "<|im_start|>user\n" + text + "<|im_end|>\n<|im_start|>assistant\n"
        ),
        grammar="root ::= [0-9]{8}",
    )


def setting(point, threads):
    if type(point) is not int or not 0 <= point < len(POINTS):
        raise ValueError("Invalid service setting")
    return None if point == BASE else grid.settings(threads)[POINTS[point]]


def design(threads):
    return dict(
        version=1,
        workload="orders-v1",
        model=protocol.MODEL_SHA256,
        template=payload(""),
        families=ROOTS,
        items=ITEMS,
        flags=serving.flags(),
        clients=CLIENTS,
        requests=SIZE,
        windows=WINDOWS,
        waves=WAVES,
        blocks=BLOCKS,
        caps=[TTFT_MS, END_MS, RAM_MIB, VRAM_MIB],
        options=[grid.settings(threads)[i].options() for i in POINTS],
        base=BASE,
        hand=HAND,
        shape=SHAPE,
        methods=METHODS,
        seed=SEED,
        budget=BUDGET,
        width=WIDTH,
        deadline_ms=DEADLINE_MS,
        limits=LIMITS,
    )
