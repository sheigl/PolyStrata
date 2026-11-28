# engine/vulkan

PolyStrata's Vulkan engine port. This folder is a project of its own, like `engine/sycl/` and `engine/metal/`; the
root engine build does not include it. Milestone 1 was the compute runtime and the first decode kernels; milestone
2 reads a GGUF and runs an Inkling 2 Mini file's own forward pass on the card — the 48 visits of its loop, the
controllers, the messages, the per-visit state, the output head and the soft cap — one token after another, against a
CPU reference for every stage, down to the next token's id. The file's own tokenizer (byte-level BPE, 200,058 tokens,
ids matching llama.cpp's) encodes and decodes text. A runner that glues them (load once, prompt in, text out, a
sampler beyond the argmax) is the next piece.

The status, the measurements and the next steps are in [docs/VULKAN.md](../../docs/VULKAN.md).

## Build

The Vulkan loader and headers and `glslc` are needed. On Ubuntu, `sudo apt install libvulkan-dev glslc`; for the
newest tools install the [Vulkan SDK](https://vulkan.lunarg.com/sdk/home) and set `VULKAN_SDK`.

```sh
cmake -S engine/vulkan -B build-vulkan -DCMAKE_BUILD_TYPE=Release
cmake --build build-vulkan -j
./build-vulkan/strata_vulkan_kernels_test          # checks, then the benchmark
./build-vulkan/strata_vulkan_kernels_test --no-bench
./build-vulkan/strata_vulkan_gguf_test             # the GGUF reader, no model needed
ctest --test-dir build-vulkan --output-on-failure  # kernels, reader, loop plan, attention
```

A tensor from a real model, on the card:

```sh
./build-vulkan/strata_vulkan_real_test --model MODEL.gguf --tensor blk.0.attn_q.weight
./build-vulkan/strata_vulkan_real_test --model MODEL.gguf --tensor blk.0.ffn_down_exps.weight --expert 0
./build-vulkan/strata_vulkan_router_test --model MODEL.gguf   # every layer's top-8 router
./build-vulkan/strata_vulkan_layer_test --model MODEL.gguf --layers 24 --tokens 2
./build-vulkan/strata_vulkan_plan_test --model MODEL.gguf     # the 24-as-48 visit plan, no GPU
```

Exit codes: 0 all checks match the CPU reference, 1 a mismatch, 77 no Vulkan compute device or no subgroup
arithmetic for the attention test. `--device N` picks a card; `STRATA_VK_VALIDATE=1` enables the validation layer
when it is installed.

## Shaders

`src/shaders/*.comp` are GLSL compute shaders, compiled to SPIR-V by `glslc` at build time and embedded as headers
in the build folder. Add one to `STRATA_VK_SHADERS` in `CMakeLists.txt`; the test program includes its header.

- The Q4_K, Q8_0, Q5_0, Q6_K and NVFP4 matvecs read the GGUF blocks in place. Rows must be whole blocks and a multiple of
  64 values. Each takes a row range (`row0`), an input offset and an output offset, so an expert's slice of a stacked
  tensor needs no copy.
- The Q4_K, Q8_0 and Q5_0 kernels stage one row in shared memory; the NVFP4 kernel stages `64 / blocks` rows (three
  1,152-wide rows for an Inkling expert). The shared array is a specialization constant, so the caller passes the
  staged word count when it creates the pipeline (`create_kernel(..., {words})`).
- `attention_rel.comp` needs subgroup arithmetic; `tests/attention_test.cpp` skips with 77 when the device has none.
  Its keyword limit is the specialization constant 0 (`SCORES`, the slot's capacity).
- Weight buffers need 16 bytes of padding past their last row.
- `dispatch` submits and waits per kernel, which costs about as much as a small kernel. A layer's kernels go in one
  submission with `sequence_begin` / `sequence_dispatch` / `sequence_end`; each recorded dispatch gets a fresh
  descriptor set, so one kernel can run over different buffers in the same sequence.
- The reader in `src/gguf.*` parses one GGUF file; `strata_vulkan_gguf_test` checks it without a model. `loop.hpp`
  and `kv_cache.hpp` are the 24-as-48 plan and its 48 KV slots.
