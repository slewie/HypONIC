"""Read the bundled synthetic llama-bench sample with the standard library."""

from pathlib import Path

from benchmarks.llama_cpp.runner import SHORT, parse


def main():
    path = (
        Path(__file__).resolve().parents[1]
        / "benchmarks"
        / "llama_cpp"
        / "sample.jsonl"
    )
    result = parse(path.read_text(encoding="utf-8"))
    print(f"Synthetic PP{SHORT.prompt}: {result['pp']:,.0f} tokens/s")
    print(f"Synthetic TG{SHORT.generation}: {result['tg']:,.0f} tokens/s")


if __name__ == "__main__":
    main()
