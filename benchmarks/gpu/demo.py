"""One small GPU search with an independent check. Run from the repository root."""

from .kernel import Product, inputs, isolated_kernel
from .protocol import SOURCES, grid
from .tune import tune


def main():
    shape = SOURCES["small"]
    with isolated_kernel() as kernel:
        result = tune(Product(*inputs(shape, 42)), kernel, "small", "iwpso", 0, "cold")
        if result["winner"] is None:
            raise RuntimeError("No valid candidate")
        tile = grid("small")[result["winner"]]
        check = Product(*inputs(shape, 1000))
        candidate = check.evaluate(kernel, tile)
        torch_mm = check.baseline()
        if candidate["error"] or torch_mm["error"]:
            raise RuntimeError("Independent validation failed")
        print(tile)
        print(f"Search {result['ms']:.1f} ms for {len(result['trials'])} tiles")
        print(f"Triton {candidate['us']:.3f} us, torch.mm {torch_mm['us']:.3f} us")


if __name__ == "__main__":
    main()
