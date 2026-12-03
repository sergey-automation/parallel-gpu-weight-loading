# TurboPrefill_b12939_v2.2m

For llama.cpp b12939 (`0df40737cdbfc607aab2f21a5b75eec6d36be656`).

TurboPrefill v2.2 with optional parallel CUDA weight loading. Copy these files over the b12939 source tree, preserving paths:

- `ggml/include/ggml-backend.h`
- `ggml/src/ggml-backend.cpp`
- `src/llama-batch.cpp`
- `src/llama-batch.h`
- `src/llama-context.cpp`
- `src/llama-context.h`
- `tools/server/server-context.cpp`
- `common/arg.cpp`
- `common/common.cpp`
- `common/common.h`
- `include/llama.h`
- `src/llama-model.cpp`
- `src/llama-model-loader.cpp`
- `src/llama-model-loader.h`

## Parallel weight loading

`--parallel-load` requires `--split-mode layer` and file-backed mmap loading. Each eligible CUDA context uploads in a separate worker while the remaining buffers are prepared. Loading finishes before inference starts. The default is off; `LLAMA_ARG_PARALLEL_LOAD=1` also enables it.

Without TurboPrefill:

```bash
./llama-server -m model.gguf --split-mode layer --tensor-split 1,1,1 --load-mode mmap --parallel-load
```

With TurboPrefill:

```bash
TURBOPREFILL=1 ./llama-server -m model.gguf --split-mode layer --tensor-split 1,1,1 --load-mode mmap --parallel-load
```

When upload workers start, the log contains:

```text
TurboPrefill_b12939_v2.2m: parallel GPU weight loading active: N layer-split worker(s)
```
