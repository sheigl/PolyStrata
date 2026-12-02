# engine/vulkan

PolyStrata's Vulkan engine port. This folder is a project of its own, like `engine/sycl/` and `engine/metal/`; the
root engine build does not include it.

Two models run on it. `strata_vulkan_run` runs **Inkling 2 Mini**: the 48 visits of its loop, the controllers, the
messages, the per-visit state, the output head and the soft cap, with the file's own tokenizer, a sampler and text
out. `strata_vulkan_gemma4_run` runs **Gemma 4 26B-A4B**: thirty layers, 128 experts of which eight answer each
token, the file's tokenizer, a sampler, a host preload of the 14.1 GiB of experts and a per-layer device cache for
the ones that fit. Gemma 4's greedy text is compared byte for byte with llama.cpp's on four prompts
(`tools/golden_check.py`). Both runners prefill a prompt one token at a time.

The status, the measurements, the command lines and the limits are in [docs/VULKAN.md](../../docs/VULKAN.md).

## Build

The Vulkan loader and headers and `glslc` are needed. On Ubuntu, `sudo apt install libvulkan-dev glslc`; for the
newest tools install the [Vulkan SDK](https://vulkan.lunarg.com/sdk/home) and set `VULKAN_SDK`.

```sh
cmake -S engine/vulkan -B build-vulkan -DCMAKE_BUILD_TYPE=Release
cmake --build build-vulkan -j
./build-vulkan/strata_vulkan_kernels_test          # checks, then the benchmark
./build-vulkan/strata_vulkan_kernels_test --no-bench
./build-vulkan/strata_vulkan_gguf_test             # the GGUF reader, no model needed
./build-vulkan/strata_vulkan_gemma4_vision_loader_test  # the mmproj loader's refusals, synthetic
./build-vulkan/strata_vulkan_gemma4_vision_kernels_test # W8 milestone-2 kernels, needs STRATA_VK_MMPROJ
./build-vulkan/strata_vulkan_gemma4_vision_encoder_test  # W8 encoder + SVE, needs STRATA_VK_MMPROJ
ctest --test-dir build-vulkan --output-on-failure  # see Tests below
```

## Run

```sh
# Inkling 2 Mini
./build-vulkan/strata_vulkan_run --model INKLING.gguf --prompt "Hello" -n 4 --temp 0

# Gemma 4 26B-A4B, with the expert cache and its stats
./build-vulkan/strata_vulkan_gemma4_run --model GEMMA4.gguf \
    --prompt "The capital of France is" -n 16 --temp 0 --ignore-eos --stats

# The same model as a llama-gguf-split set: open the first shard
./build-vulkan/strata_vulkan_gemma4_run --model GEMMA4-00001-of-00002.gguf \
    --prompt "The capital of France is" -n 16 --temp 0 --ignore-eos

# The CPU-miss expert tier: resident experts stay on the card, every other pick is computed on the CPU from the
# host preload, and no expert weight crosses PCIe for a miss.  A profile (the all-GPU run's per-expert pick counts)
# chooses the resident set; without one each layer keeps its first slots.  It also runs the batched prompt path.
./build-vulkan/strata_vulkan_gemma4_run --model GEMMA4.gguf --prompt "The capital of France is" -n 128 \
    --temp 0 --ignore-eos --stats --cpu-experts --expert-profile expert_use.txt
# Where that profile comes from: any all-GPU run writes it.
./build-vulkan/strata_vulkan_gemma4_run --model GEMMA4.gguf --prompt "The capital of France is" -n 128 \
    --temp 0 --ignore-eos --dump-expert-use expert_use.txt

# The same greedy text the golden files hold
python3 engine/vulkan/tools/golden_check.py --model GEMMA4.gguf --llama-bin /path/to/llama.cpp/build/bin
# The CPU tier's ids against the all-GPU path's (128 greedy, 64 sampled, and a ~1,000-token prompt at batch 256)
python3 engine/vulkan/tools/cpu_experts_check.py --runner ./build-vulkan/strata_vulkan_gemma4_run \
    --write-profile --adaptive
```

`strata_vulkan_gemma4_run` prints its usage line with every switch: `--prompt`, `--prompt-file`, `--tokens`, `-n`,
`--temp`, `--top-k`, `--top-p`, `--min-p`, `--seed`, `--ctx`, `--device`, `--ignore-eos`, `--dump-text`, `--dump-ids`,
`--dump-top`, `--stats`, `--expert-ram`, `--expert-ram-gb`, `--expert-vram-mib`, `--cpu-experts`, `--cpu-threads`,
`--expert-profile`, `--dump-expert-use`, `--dense-tokens`, `--dense-bench`, and the diagnostics `--dump-router`,
`--dump-logits-bin` and `--force-expert`.
docs/VULKAN.md says what each is for.  `--cpu-experts` works for serial decode and for a batched prompt
(`--prompt-batch`): the resident experts run on the card and the missing ones on the CPU, with the batch's input rows
read back and the misses' outputs uploaded instead of the expert weights.  It needs the host preload and refuses
`--prefetch-experts`; `--spec` now runs with the CPU tier (the draft's reservation and the ring are unchanged).  The
batched prompt's grouped GEMMs default to a 32-token group (Q6_K is capped at 8; the measured choice in
docs/VULKAN.md, workstream D); `--dense-tokens 8` reproduces the old kernel, and `--dense-bench N` times each dense
shape on the loaded model.  `--cpu-threads 0` uses the hardware's count; 32 measured best on the 20-core,
40-thread test box, so `--cpu-threads 32` is the value to try for a CPU-heavy prompt.  The CPU expert dots use an AVX-512 kernel when the
CPU has it (16 float lanes, one weight row dequantized once for up to four compact rows) and the scalar fallback
otherwise; no `-march=native` is needed.  `--cpu-adaptive` collects the
prompt's own picks and replaces the resident set before the first decode token; it is off by default because the
measured net is worse at 64/128 decode tokens and only breaks even around 300-500 (docs/VULKAN.md, workstream A).

Exit codes: 0 all checks match, 1 a mismatch or a refused request, 77 no Vulkan compute device or no subgroup
arithmetic for the attention test. `--device N` picks a card; `STRATA_VK_VALIDATE=1` enables the validation layer
when it is installed.

## Tests

`ctest` runs the kernel, reader, loop-plan, attention, sampler, expert-cache, expert-profile, CPU-expert, scale,
transfer and Gemma 4 kernel, attention and tokenizer tests, plus the W8 mmproj loader/image test, the W8 milestone-2
kernel checks and the standalone vision encoder. The Gemma 4 tokenizer test and the golden check need `STRATA_VK_MODEL`; the real vision,
kernel and encoder tests need `STRATA_VK_MMPROJ` (the image test also needs the three checked-in pictures); without
those they return 77 and ctest reports them as skipped. The loader-refusal test is synthetic and always runs. The
tests that need the card return 77 when there is no Vulkan compute device. The golden check is the slow one: **about
two minutes** on the RX 580, because it generates four short texts one token at a time and compares every byte.  The
CPU tier's parity check (`tools/cpu_experts_check.py`) runs ten model loads with `--adaptive` (128 greedy, 64 sampled,
their two adaptive variants, and a 1,022-token prompt at batch 256) and takes about ten minutes more; without
`--adaptive` it runs the three base arms only.  Like the golden check it needs `STRATA_VK_MODEL`.

```sh
STRATA_VK_MMPROJ=/path/mmproj.gguf ./build-vulkan/strata_vulkan_gemma4_vision_test
STRATA_VK_MMPROJ=/path/mmproj.gguf ./build-vulkan/strata_vulkan_gemma4_vision_kernels_test
STRATA_VK_MMPROJ=/path/mmproj.gguf STRATA_VK_VISION_SVE_DIR=/tmp/sve ./build-vulkan/strata_vulkan_gemma4_vision_encoder_test
STRATA_VK_VISION_ALL=1 …   # the encoder test over all three checked-in pictures
```

Tests that need a real file and are run by hand:

```sh
./build-vulkan/strata_vulkan_real_test --model MODEL.gguf --tensor blk.0.attn_q.weight
./build-vulkan/strata_vulkan_real_test --model MODEL.gguf --tensor blk.0.ffn_down_exps.weight --expert 0
./build-vulkan/strata_vulkan_router_test --model MODEL.gguf   # every layer's top-8 router
./build-vulkan/strata_vulkan_layer_test --model MODEL.gguf --layers 24 --tokens 2
./build-vulkan/strata_vulkan_plan_test --model MODEL.gguf     # the 24-as-48 visit plan, no GPU
```

## Shaders

`src/shaders/*.comp` are GLSL compute shaders, compiled to SPIR-V by `glslc` at build time and embedded as headers
in the build folder. Add one to `STRATA_VK_SHADERS` in `CMakeLists.txt`; a program includes its header.

- The Q4_K, Q8_0, Q5_0, Q6_K and NVFP4 matvecs read the GGUF blocks in place. Rows must be whole blocks and a
  multiple of 64 values. Each takes a row range (`row0`), an input offset and an output offset, so an expert's slice
  of a stacked tensor needs no copy.
- The Q4_K, Q8_0 and Q5_0 kernels stage one row in shared memory; the NVFP4 kernel stages `64 / blocks` rows. The
  shared array is a specialization constant, so the caller passes the staged word count when it creates the pipeline
  (`create_kernel(..., {words})`).
- Inkling's path uses `router_topk`, `qkv_prep`, `attention_rel`, `mix`, `conv_add`, `situ_mul`, `cat_norm`, `gate`,
  `embed_q4k`; Gemma 4's uses `router_softmax_topk`, `qk_rope`, `attn_gemma4`, `geglu_mul`, `scale`, `embed_q6k`.
  `rms_norm`, the matvecs, `moe_sum`, `silu_mul`, `add` and `softcap` are shared.
- `attention_rel.comp` needs subgroup arithmetic; `tests/attention_test.cpp` skips with 77 when the device has none.
  `attn_gemma4.comp` sizes its score array in shared memory from a specialization constant, which is why `--ctx`
  stops at 8192.
- Weight buffers need 16 bytes of padding past their last row.
- `dispatch` submits and waits per kernel, which costs about as much as a small kernel. A layer's kernels go in one
  submission with `sequence_begin` / `sequence_dispatch` / `sequence_copy` / `sequence_end`; each recorded dispatch
  gets a fresh descriptor set, so one kernel can run over different buffers in the same sequence.
- The reader in `src/gguf.*` parses a GGUF file, or a llama-gguf-split set by its first shard; `strata_vulkan_gguf_test`
  checks both (including the shard refusals) without a model. `loop.hpp`
  and `kv_cache.hpp` are Inkling's 24-as-48 plan and its 48 KV slots.
