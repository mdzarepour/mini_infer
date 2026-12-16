# mini_infer

mini_infer is a small, deliberately unoptimized language-model inference engine
for CPUs. It is an **educational tutorial project**: its purpose is to make the
fundamentals of LLM inference easier to understand by implementing the model's
forward pass instead of hiding it behind a high-level inference runtime.

The project accompanies a tutorial series on LLM inference. The first part is
available here: [Watch Part 1](https://youtu.be/ASsL_czEuLA).

## Why I Built This

I built mini_infer to learn how a language model turns weights and input tokens
into the next-token scores—and to share that learning process. Starting with a
simple scalar CPU backend makes the individual operations visible and gives
future tutorial steps a clear baseline to profile and optimize.

This is a learning project, not a production inference runtime. Performance,
memory use, model coverage, and generation features are intentionally limited.

## What I Learned

By building mini_infer, I learned:

- How GGUF stores model metadata and tensors, and how memory-mapped files can
  expose large weight files without copying all their contents.
- How tokenizers encode prompts and decode generated token IDs.
- How the Transformer forward pass is assembled from embeddings, RMSNorm,
  linear projections, RoPE, causal attention, residual connections, and the
  SwiGLU feed-forward network.
- How model dimensions, tensor shapes, and weight layouts fit together.
- How to compare logits against a reference implementation and use profiling
  to find where inference time is spent.
- Why a correct, understandable baseline is useful before introducing
  architecture-specific optimizations.

## Learning Path

For a hands-on walkthrough, follow the inference flow through the code:

1. `src/gguf.cpp` reads GGUF metadata and maps the model file; `src/tokenizer.cpp`
   uses the model vocabulary to encode prompts and decode tokens.
2. `src/model.cpp` turns GGUF tensors and metadata into model configuration and
   weight views.
3. `src/backend_scalar.cpp` implements the individual CPU operations used by
   the Transformer.
4. `src/engine.cpp` assembles those operations into the forward pass.
5. `src/main.cpp` runs greedy generation; use `--profile` and the scripts in
   `tools/` to inspect performance and compare logits with a reference.

## Architecture

![mini_infer architecture](docs/architecture.svg)

The engine applies the Transformer layers to the input sequence and returns
logits for its final token. The command-line program selects the highest-score
token (greedy decoding), appends it to the sequence, and runs the forward pass
again. It currently recomputes the full sequence for each generated token; it
does not implement a KV cache.

## What Is Implemented

- GGUF metadata and tensor access, using memory mapping for model data.
- Prompt tokenization and token-piece decoding through llama.cpp's vocabulary
  API.
- A scalar CPU implementation of the main Transformer operations:
  embeddings, RMSNorm, Q/K/V and feed-forward projections, RoPE, grouped-query
  causal attention, residual additions, SwiGLU, and the language-model head.
- Greedy token generation, optional operation timing, and an option to save
  the first forward pass's logits for comparison.
- Python scripts for comparing logits with a Transformers reference and
  small CPU hardware probes under `bench/`.

The scalar backend currently requires **F32 weights**. Although the GGUF model
loader recognizes some additional tensor formats, those formats are not
implemented by the scalar math backend and cannot be used for inference yet.
Model compatibility is also limited to configurations and tensor layouts
handled by the loader; for example, partial RoPE and models with Q/K/V
attention biases are not supported.

## Build

The project uses CMake and C++20. CMake fetches pinned llama.cpp, CLI11, and
unordered_dense dependencies during configuration. The implementation uses
POSIX APIs for memory mapping and resource usage; Linux, particularly ARM
CPUs, is the primary target.

```sh
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build --config Release
```

The executable is typically produced at `build/mini_infer` on Linux. With a
multi-configuration generator, it may instead be under a configuration
directory such as `build/Release/`.

## Run

Use a compatible **F32 GGUF** model:

```sh
./build/mini_infer --model path/to/model-f32.gguf \
  --prompt "The capital of France is" \
  --max-tokens 16
```

Available options:

| Option | Description |
| --- | --- |
| `--model PATH` | Required path to a GGUF model file. |
| `--prompt TEXT` | Prompt to continue (default: `The capital of France is`). |
| `--max-tokens N` | Maximum number of tokens to generate (default: `16`). |
| `--profile` | Print per-operation timing and peak resident memory (MiB). |
| `--dump-logits PATH` | Save the first forward pass's logits as binary F32 values. |

For example, add `--profile` to inspect the time spent in operations such as
attention and matrix projections. The logits dump can be compared with a
reference run; `tools/reference.py` uses PyTorch and Hugging Face Transformers,
and `tools/compare.py` reports numerical and top-token differences. These
Python tools require their respective packages to be installed separately.

## Project Layout

| Path | Purpose |
| --- | --- |
| `src/` | GGUF access, tokenizer integration, model loading, scalar backend, inference engine, and CLI. |
| `include/mini_infer/` | Public interfaces and shared model, backend, and profiling types. |
| `tools/` | Reference-logit generation and comparison scripts. |
| `bench/` | CPU hardware probe programs. |
| `cmake/` | Dependency setup and the llama.cpp patch used by the build. |

## Tutorial Mindset

The baseline is intentionally simple and can be very slow. That is useful for
the tutorial: the aim is to understand what inference does, establish
correctness, measure the costs, and then explore optimizations without
obscuring the underlying operations.
