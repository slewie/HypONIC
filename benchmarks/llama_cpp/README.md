# Local llama.cpp throughput benchmark

From the repository root, point the standard-library runner at a local executable and model.
Use a fresh output directory for each run.

```sh
python -m benchmarks.llama_cpp.runner --bench /path/to/llama-bench --model /path/to/model.gguf --out build/initial
```

The runner checks the installed help, forces offline execution on CUDA0, records
`raw.jsonl`, `stderr.log` and `process.json` (including local paths), and checks
token counts, repetition counts and tokens/s against nanoseconds. Keep those files local.
The two-line [synthetic sample](sample.jsonl) is for parser tests only.

## Reference environment

- [llama.cpp b13368](https://github.com/ggml-org/llama.cpp/releases/tag/b13368),
  commit `7b923e60af99239b876f33c192b736623ab573cf`, x64 Release, Clang 22.1.8.
  The [release workflow](https://github.com/ggml-org/llama.cpp/blob/b13368/.github/workflows/release.yml)
  builds the CUDA module with `GGML_CUDA=ON GGML_BACKEND_DL=ON GGML_NATIVE=OFF GGML_CPU=OFF LLAMA_BUILD_BORINGSSL=ON`.
  CPU kernels ship separately in the binary archive.
- SHA-256 for `llama-b13368-bin-win-cuda-12.4-x64.zip` is
  `3295675782a69300436556f588fc56c3bd09200c6c9a259aca1114c0bcd56654`.
  For `cudart-llama-bin-win-cuda-12.4-x64.zip` it is
  `8c79a9b226de4b3cacfd1f83d24f962d0773be79f1e7b75c6af4ded7e32ae1d6`.
- [Qwen2.5-0.5B-Instruct-GGUF](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct-GGUF/tree/9217f5db79a29953eb74d5343926648285ec7e67),
  [Q4_K_M weights](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct-GGUF/resolve/9217f5db79a29953eb74d5343926648285ec7e67/qwen2.5-0.5b-instruct-q4_k_m.gguf), Apache-2.0, SHA-256
  `74a4da8c9fdbcd15bd1f6d01d621410d31c6fc00986f5eb687824e7b93d7a9db`.
  Use the file digest for identification. The build prints a rounded model class of `qwen2 1B`.
- Ryzen 7 7735HS (8 cores, 16 threads), 15,608 MiB RAM, GeForce RTX 4060 Laptop GPU
  (8,188 MiB reported by NVML), CUDA 12.4, driver 617.14, AC power, balanced plan.
  Clocks were not pinned. No executable, runtime libraries or weights are distributed here.

One initial default run took 2.034 s including process startup. The medians of
three repetitions were 18,545 prompt tokens/s (14,088–19,387) and 361.5 generated
tokens/s (354.9–367.4). [llama-bench](https://github.com/ggml-org/llama.cpp/blob/b13368/tools/llama-bench/README.md)
times a 256-token prompt (PP) and 64-token generation (TG) independently at depth zero.
These synthetic tests exclude tokenization and serving overhead. TG starts with an empty
context. A server test must measure real prompt lengths, time to first token, inter-token
latency, queueing and concurrency separately.
