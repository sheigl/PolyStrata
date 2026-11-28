# Vulkan (foundation)

PolyStrata's engine is CUDA, with HIP for AMD cards, SYCL for Intel Arc and Metal on a Mac. This page is the start
of a fifth path: PolyStrata's own engine ported to Vulkan, for cards those backends do not reach. The usual one is
an AMD card ROCm dropped, such as the Radeon RX 580 (Polaris, gfx803), but a Vulkan port is also what an Intel
iGPU or an AMD APU under Windows would use.

**Milestone 1 was the compute layer and the first decode kernels. Milestone 2 has a GGUF reader, the model's own
forward pass running on the card — a token's embedding row, the 48 visits of the loop (layers 0 to 5, the core 6 to
17 three times, then 18 to 23) with each visit's own KV rows and convolution states, the loop's four controllers and
the messages a later pass hands its layers, the output mix and norm, the 201,024-row vocabulary projection, the soft
cap, the next token — and the model's own tokenizer, text to ids and ids to text, from the file's vocabulary and
merges.** Every stage matches the same chain on the CPU, the greedy pick is the same token for each id tried, and the
tokenizer's ids match llama.cpp's `llama-tokenize` exactly on every text tried, punctuation, contractions, numbers,
newlines and non-Latin scripts included. What is still missing to call this a program is the glue: one binary that
loads the model once, keeps the KV rows, reads a prompt through the tokenizer, generates with a sampler beyond the
argmax, and writes the text out. No chat is served, and setup, the server and the Terminal know nothing about it.
The default CUDA and HIP builds are untouched.

## What works

`engine/vulkan/` is a project of its own, like `engine/sycl/` and `engine/metal/`. It builds one static library
(`strata_vulkan`) and the test programs in the table: the kernels and their benchmark, the reader, the real-model
tensors, the router, the visit plan and the attention.

| Part | What it does |
| --- | --- |
| `src/runtime.*` | Vulkan instance, device choice (a discrete GPU first), one compute queue, device-local and host-visible buffers, staging uploads and downloads, compute pipelines from SPIR-V, specialization constants, dispatch, a sequence of dispatches in one submission, GPU timestamps |
| `src/gguf.*` | GGUF v3: scalar and string metadata, the integer/boolean arrays (the window pattern, head counts) and the tokenizer's string arrays (the 201,058-token vocabulary, the merges), tensor infos, the aligned data section, a whole tensor or a byte range of one |
| `src/tokenizer.*` | The file's own byte-level BPE: the GPT-2 byte alphabet, the pre-tokenizer's split, `ignore_merges` and the merges, encode and decode |
| `src/loop.*` | The 24-as-48 visit plan: the core's layers once per pass, each visit its own slot; read from `loop.start/end/count` and `attention.sliding_window_pattern` |
| `src/kv_cache.*` | The 48-slot key/value cache layout: a window slot of `sliding_window` positions (a ring) or a full slot of the context, each its base and capacity |
| `src/shaders/rms_norm.comp` | RMS normalization of a row, with the weight and an epsilon |
| `src/shaders/embed_row.comp` | Copy one embedding row of a token table |
| `src/shaders/matvec_f32.comp` | One row of dense F32 weights against an fp32 vector (the router) |
| `src/shaders/matvec_q4_k.comp` | One row of GGUF Q4_K weights against an fp32 vector |
| `src/shaders/matvec_q8_0.comp` | One row of GGUF Q8_0 weights against an fp32 vector |
| `src/shaders/matvec_q5_0.comp` | One row of GGUF Q5_0 weights against an fp32 vector (layer 6's expert downs) |
| `src/shaders/matvec_q6_k.comp` | One row of GGUF Q6_K weights against an fp32 vector (the vocabulary projection) |
| `src/shaders/matvec_bf16.comp` | One row of BF16 weights against an fp32 vector (`attn_sink_proj`) |
| `src/shaders/matvec_nvfp4.comp` | Rows of GGUF NVFP4 weights against an fp32 vector (the Inkling 2 Mini experts) |
| `src/shaders/router_topk.comp` | The expert pick: sigmoid gates, the pick by gate + `exp_probs_b.bias`, top 8, the bare gates normalized and scaled |
| `src/shaders/attention_rel.comp` | One query head's scores (scaled dot, 16 relative values, per-head sink), softmax and value sum over a window ring or the whole context, and the output gate's sigmoid |
| `src/shaders/qkv_prep.comp` | The reference's `ink_qkv()` for one token: Q's clip, K's and V's short causal convolution over the slot's state (with a full layer's input-dependent taps), K's clip, V's head RMS, the cache row, the relative clip |
| `src/shaders/mix.comp` | The attention-residual mix: a softmax over the block's streams by their normalized dot with a learned query, their weighted sum, and optionally the RMS norm |
| `src/shaders/conv_add.comp` | The post-attention or post-FFN short convolution and the stream's update: add inside a block, a new stream at its first layer |
| `src/shaders/situ_mul.comp` | The experts' activation, SiTU(gate, up) with its two betas |
| `src/shaders/moe_sum.comp` | The picked experts' weighted sum |
| `src/shaders/cat_norm.comp` | A loop controller's input: the two rows, each by its own inverse RMS, one after the other |
| `src/shaders/gate.comp` | A loop controller's output: `cur - tanh(forget) * cur + tanh(gain) * msg` |
| `src/shaders/embed_q4k.comp` | One row of the Q4_K token-embedding table, decoded to floats |
| `src/shaders/softcap.comp` | The logits' soft cap, `cap * tanh(x / cap)` |
| `src/shaders/silu_mul.comp` | SwiGLU's `silu(gate) * up` |
| `src/shaders/add.comp` | Residual sum |
| `tests/kernels_test.cpp` | Each kernel against a CPU reference that decodes the GGUF blocks the way ggml does, then a benchmark |
| `tests/gguf_test.cpp` | The reader against a small file it writes: metadata, skipped arrays, two tensors, a byte range, a bad magic and a truncated header |
| `tests/gguf_real_test.cpp` | A tensor from a real GGUF on the card against the same arithmetic on the CPU, plus a one-hot decode check for NVFP4 and the RMS norm on the model's output norm |
| `tests/router_test.cpp` | Every layer's router from a real Inkling file: logits against the CPU, then the top-8 ids and weights against `route_by()` |
| `tests/attention_test.cpp` | The relative attention over full, ring and wrapped caches, with and without the output gate, and the 48-slot cache layout |
| `tests/layer_test.cpp` | A stack of real layers over a row of tokens, end to end: every stage against the same chain on the CPU, including the full layers and the block boundaries |
| `tests/tokenizer_test.cpp` | The vocabulary, merges and token types from a file: each text encoded, decoded back and compared, with the ids printed for a check against `llama-tokenize` |
| `tests/loop_test.cpp` | The 24-as-48 visit plan without a model |
| `tests/model_plan_test.cpp` | The loop, head, expert and cache plan read from a real Inkling file, without a GPU |

The matvecs decode the file's own blocks: 144 bytes a Q4_K super-block (`d`, `dmin`, 12 scale/min bytes, 128 nibble
bytes), 34 bytes a Q8_0 block (a half scale and 32 signed bytes), and 36 bytes an NVFP4 block (four UE4M3 scales
and 32 bytes of packed E2M1 values for 64 values). Nothing is repacked. Rows are staged in shared memory first,
because a lane that read its own small block from global memory split cache lines; the shared staging took the
Q8_0 matvec from 25 to 92 GB/s on the card below, and the NVFP4 kernel puts three 1,152-wide rows in one 64-lane
workgroup instead of using 18 lanes for one.

## Build and run

The build needs the Vulkan loader and headers and `glslc`, the shader compiler in the Vulkan SDK. On Ubuntu,
`sudo apt install libvulkan-dev glslc` provides both; on Windows or for the newest tools, install the
[Vulkan SDK](https://vulkan.lunarg.com/sdk/home). Nothing else is needed at run time but the loader and a driver.

```sh
cmake -S engine/vulkan -B build-vulkan -DCMAKE_BUILD_TYPE=Release
cmake --build build-vulkan -j
./build-vulkan/strata_vulkan_kernels_test        # synthetic blocks, then the benchmark
./build-vulkan/strata_vulkan_gguf_test           # the reader, no model needed
```

A real model's tensor:

```sh
./build-vulkan/strata_vulkan_real_test --model /path/to/model.gguf \
    --tensor blk.0.attn_q.weight            # a dense Q8_0 projection
./build-vulkan/strata_vulkan_real_test --model /path/to/model.gguf \
    --tensor blk.0.ffn_down_exps.weight --expert 0   # one NVFP4 expert
./build-vulkan/strata_vulkan_router_test --model /path/to/model.gguf   # every layer's top-8 router
./build-vulkan/strata_vulkan_layer_test --model /path/to/model.gguf \
    --layers 24 --tokens 2                     # the whole stack, card against CPU
./build-vulkan/strata_vulkan_tokenizer_test --model MODEL.gguf --text "Hello world"   # the file's tokenizer
./build-vulkan/strata_vulkan_plan_test --model /path/to/model.gguf     # the 24-as-48 plan, no GPU
```

The tests take `--device N` to pick a card. They exit 0 when everything matches, 1 on a mismatch and 77 when there
is no Vulkan compute device, which is the convention of the engine's GPU tests. `ctest --test-dir build-vulkan
--output-on-failure` runs the kernel, reader, loop-plan and attention tests; the real-model tests need a file, so
they are run by hand.
`STRATA_VK_VALIDATE=1` turns on `VK_LAYER_KHRONOS_validation` when the layer is installed.

## Measured

One card: an **AMD Radeon RX 580 (Sapphire, 8 GB, Polaris10, gfx803)** on Linux, RADV from Mesa 26.0.0-devel,
Vulkan 1.4.330, driver 25.99.99; CPU a Xeon Silver 4210. The build: GCC 13.3, glslc 2023.8 (shaderc), `-O`.
The benchmarks run 200 dispatches after warm-up and read Vulkan timestamp queries, so the times are the card's,
not the host's. Three runs, 2026-11-26; the tables give the range of the three.

A decode matvec of a 4096 x 4096 matrix, the shape of a dense projection in these models:

| Weights | Per matvec | Weights and activations read | Per second | Effective products |
| --- | ---: | ---: | ---: | ---: |
| Q4_K, 9.4 MB | 0.140 ms | 67.6 to 67.8 GB/s | 7,143 to 7,158 matvec/s | 240 GFLOP/s |
| Q8_0, 17.8 MB | 0.193 to 0.194 ms | 91.9 to 92.4 GB/s | 5,146 to 5,175 matvec/s | 172 GFLOP/s |
| NVFP4, 9.4 MB | 0.209 to 0.210 ms | 45.2 GB/s | 4,770 to 4,777 matvec/s | 159 GFLOP/s |

"Per second" counts whole 4096-row matvecs, so it is also the token rate of one such matrix per token. The card's
rated memory bandwidth is 256 GB/s; the Q4_K shader is not there yet, the Q8_0 one is at 36% and the NVFP4 one at
18%. The correctness checks agree with the CPU reference to a relative error below 1e-6 (fp32 sums in another
order). These are synthetic blocks, not a model; they say the kernels work and how fast the card's memory path is
under them.

### A real model's tensors

The file is nokeepai's `Inkling-2-Mini-Prime-Q4_K_M.gguf`, 17 GB, architecture `inkling2_loop`: 24 layers, 128
experts of 1,152 values, embedding width 2,304, a 1,024-window with 4 taps. The reader sees all **704 tensors**,
**63 metadata entries**, alignment 32 and the data section at byte **11,977,632**. Its quantization per layer is
mixed: a Q8_0 projection next to a Q4_K relative matrix, Q4_K gate and up experts next to Q5_0 downs in layer 6.

| Tensor | Type and shape | Per matvec | Read | Check |
| --- | --- | ---: | ---: | --- |
| `blk.0.attn_q.weight` | Q8_0, 2304 x 3072 | 0.114 ms | 66.0 GB/s | worst relative error 2.7e-7 |
| `blk.0.attn_gate.weight` | Q8_0, 2304 x 3072 | 0.112 ms | 67.5 GB/s | worst relative error 3.1e-7 |
| `blk.6.ffn_down_exps.weight`, expert 0 | Q5_0, 1152 x 2304 | 0.060 ms | 30.9 GB/s | worst relative error 3.4e-7 |
| `blk.0.attn_rel.weight` | Q4_K, 2304 x 384 | 0.016 ms | 32.5 GB/s | worst relative error 4.3e-7 |
| `blk.0.attn_sink_proj.weight` | Q4_K, 2304 x 24 | 0.010 ms | 3.9 GB/s | worst relative error 3.0e-7 |
| `output.weight` | Q6_K, 2304 x 201024 | 4.35 ms | 87.6 GB/s | worst relative error 3.6e-7 |
| `output_norm.weight` | F32, 2304 | one dispatch | - | worst absolute difference 1.5e-6 |

The Q8_0 and Q5_0 numbers are the same shapes the earlier table used, on the earlier file (Unsloth's
`Inkling-2-Mini-UD-Q4_K_XL.gguf`, whose experts were NVFP4): that NVFP4 expert matvec measured 0.061 ms and 24.5 GB/s
there, and its one-hot decode returned the decoded weight exactly. The NVFP4 shader is still tested by the synthetic
kernel test, but this file has no NVFP4 in it.

These are tensors, not a forward pass. The layer stack's own numbers are below.

### Router, attention and the loop

The router test walks all 24 layers of the same file. Each layer's F32 2304 x 128 `ffn_gate_inp` is multiplied by a
deterministic input, then the top 8 of 128 is taken the way the engine's `route_by()` does it: sigmoid, plus the
layer's `exp_probs_b.bias` for the pick, the bare sigmoids normalized and scaled by `expert_weights_scale` (8).

| Check | Result |
| --- | --- |
| Layers tested | 24 of 24 |
| Router matvec, one layer | 0.037 ms, 32.5 GB/s, 27,307 to 27,345 tokens/s |
| Logits against the CPU | worst relative error 2.3e-7 |
| Top-8 ids and weights | worst weight relative error 2.4e-7 |

The attention test uses the model's head counts and relative size: 24 query heads, 8 key heads, 128 values a head,
16 relative values, a 1,024 relative extent. Its window cases use 64- and 20-key rings, not the full 1,024, so the
test stays quick; the full-context case reads 128 keys. Its inputs are random, not a shape from a forward pass; the
CPU reference is the same formula: `scale * dot(q, k) + sum(relative * rel_bias[distance]) - sink`, softmax, value
sum. The KV cache sits at a non-zero slot base, as it does in the 48-slot buffer.

| Cache | Keys read | Check | One layer's 24 heads |
| --- | ---: | --- | ---: |
| Full | 128 | worst relative error 2.7e-7 | - |
| Ring, exactly full | 64 | worst relative error 2.1e-7 | 0.16 to 0.20 ms |
| Ring, wrapped | 20 | worst relative error 2.1e-7 | 0.05 to 0.06 ms |
The card's clocks make repeated runs differ; the time columns are the range of steady runs (the synthetic table
above is from three runs with a 50-dispatch warm-up).

The 48-slot cache layout test allocates 40 window slots of 64 positions and 8 full slots of 128 positions: 28.0
MiB of fp32 keys and values, every base its predecessor's plus its capacity. At a real 32K context the same layout
in fp16 is about **1,184 MiB (1.16 GiB)** for keys and values: 8 full slots of 128 MiB and 40 window slots of 4
MiB. In fp32 it is 2,368 MiB. This test is not that size.

The loop plan reads the file's `loop.start` 6, `loop.end` 18, `loop.count` 3 and the window pattern: 24 physical
layers become **48 visits**, `0 1 2 3 4 5 [6..17]x3 18 19 20 21 22 23`, with 40 window and **8 full** visits.
Layers 5 and 23 are full and visited once; layers 11 and 17 are full and visited in each of the core's three
passes. Each visit has its own KV slot.

### The layer stack

`strata_vulkan_layer_test` walks a stack of the file's real layers over a row of tokens, one token after another,
the way a decode does it. Each layer runs on the card as two submissions: the attention side (the input mix, the
norms, the projections, `ink_qkv`, the attention, the output projection, the tail's convolution, the FFN's mix and
norm, the router) and the expert side (the eight picked experts' gate, up, SiTU and down, their weighted sum, the
FFN tail). The experts' slices are read from the file and uploaded, the way a decode streams them. The same chain
runs on the CPU in double, in the same order, and every stage is compared.

| Run | Attention | FFN input | Experts' sum | Stream after the layer | Router weights |
| --- | ---: | ---: | ---: | ---: | ---: |
| 24 layers, 1 token | 2.6e-6 | 3.6e-6 | 8.2e-6 | 1.3e-5 | 1.4e-6 |
| 24 layers, 2 tokens | 5.9e-6 | 5.3e-6 | 1.8e-5 | 1.5e-5 | 1.7e-6 |

The loop is walked as the model walks it: layers 0 to 5, the core 6 to 17 three times, then 18 to 23 — **48
visits**, each with its own KV rows and convolution states. A later pass restores the stream the core started from
(`blk[1]`), banks the stream the core's second block started from (`blk[2]`) and the previous pass's output, and
mixes those two banks with each of the twelve core layers' `loop_msg_query` into the four messages the layer's
controllers read. At the first core visit of a pass, the three attention inputs and the FFN input each go through
their controller. The controllers are also checked on their own: **48 controllers** (12 core layers × q/k/v/ffn) on
a fixed pair of rows, worst relative difference **6.0e-7**, and the messages against the CPU's mix, 6.0e-7.

`--ids a,b,c` runs a fixed sequence of the file's ids, one a position, and compares every position: the second
position's attention reads the first position's KV rows and convolution state, which is the multi-token path a decode
uses.

| Two tokens (`--ids 30774,152102`) | Attention | FFN input | Experts' sum | Stream | Logits |
| --- | ---: | ---: | ---: | ---: | ---: |
| position 0 | 3.0e-6 | 4.6e-6 | 8.3e-6 | 1.1e-5 | 1.1e-5 |
| position 1 | 5.7e-6 | 7.2e-6 | 2.0e-5 | 1.7e-5 | 1.7e-5 |

The numbers are the worst relative difference over every layer and token, with 1 as the floor of the denominator.
The second token exercises the KV rows and the convolution states the first token left; the runs of 7 and 12 layers
cross the block boundaries (layers 6 and 12), where a new stream starts and the mixes read three streams instead of
two. The router picks the same top-8 experts as `route_by()` in every layer of every run. The file's layers are
mixed-quantization, so a run of 24 layers also covers Q8_0, Q5_0 and Q4_K in the same graph.

The 24-layer, 2-token run takes 22 s of wall clock, of which almost all is reading the expert slices from the disk:
about 34 MB a layer a token. The card's part is the matvecs and kernels above; this test holds no expert cache and
no batched submission across layers.

### The output head and a token

With `--token ID` the run starts from that row of the file's Q4_K embedding table, normed by `token_embd_norm`,
walks the 48 visits, then mixes the block streams and the last stream with `output_res_query`, norms by
`output_norm`, multiplies the 201,024-row Q6_K `output.weight` and applies the 30 soft cap. The whole logit vector is
compared with the CPU's.

| Token id | Logits (201,024) | Argmax, card and CPU |
| ---: | ---: | --- |
| 1 | worst relative 1.2e-5 | 196980, both |
| 1000 | worst relative 1.0e-5 | 2618, both |
| 88888 | worst relative 1.1e-5 | 88888, both |

That is a decode step of the model from a token id to the next token id, on the card, agreeing with the CPU.

### The tokenizer

`strata_vulkan_tokenizer_test` reads the file's `tokenizer.ggml.tokens` (200,058 tokens), `tokenizer.ggml.merges`
and `tokenizer.ggml.token_type` and runs the algorithm llama.cpp uses for a `tokenizer.ggml.pre` of "inkling2": the
GPT-2 byte alphabet, the GPT-4o pre-tokenizer split, `ignore_merges` (a piece that is itself a token skips the
merges) and the merges otherwise, with the byte tokens as the fallback.

| Text | Ids | llama-tokenize |
| --- | ---: | --- |
| `Hello world` | 2 | same |
| `The quick brown fox jumps over the lazy dog.` | 12 | same |
| `1234 + 5678 = 6912, and 0.5 is a half.` | 22 | same |
| `Don't stop; it's 3.14 - isn't it?` | 18 | same |
| `  leading and trailing spaces  ` | 7 | same |
| `Ünïcode: café, naïve, Ελληνικά, 日本語.` | 20 | same |

Every id matched `llama-tokenize -m FILE -p TEXT` on that file. The Unicode categories are approximated outside Latin
and the common blocks, so a script far from those may split differently; the byte fallback keeps the round trip exact
either way (decode(encode(text)) is the text again for every line above).

A layer's kernels go to the card in one submission. The same seven-kernel attention block took **0.506 ms** as one
sequence against **1.145 ms** as seven separate `dispatch` calls: a submit and a fence wait costs about as much as a
small kernel on this card, which is why the graph records a sequence.

## Limits of this milestone

- The forward pass is complete from a token id to the next token id, but the reader has no tokenizer: the metadata
  arrays (the vocabulary, the merges, the token types) are skipped, so a prompt's text cannot become ids and an id
  cannot become text. The sampler is the argmax only.
- The visits' KV rows are allocated per visit at the layer's full window (1,024) or at the token count, not through
  the 48-slot `KvCache`; the plan's layout is still only a plan in the test.
- A full layer's cache grows with the context (its rows are indexed by position); the test's runs are short.
- The test's token is a random vector, not an embedding row, and it holds no tokenizer.
- The experts' slices are read from the file and uploaded per token, with no expert cache and no pinned staging; a
  real decode keeps them in RAM and copies only what the router picks. The test also reads the router's picks back
  to the host before the expert dispatches, which a real layer stops by keeping the expert rows indirect.
- A window layer's cache is allocated at its full 1,024 positions and a full layer's at the token count, so the test
  does not exercise the 48-slot layout the plan describes.
- The router kernel takes up to 128 experts and a top-k inside them; this model has 128 and takes 8. Its weights
  are F32 here, which is what `ffn_gate_inp` is.
- The KV cache is fp32. A real 32K context in fp32 would take 2,368 MiB against the fp16 layout's 1,184 MiB. The
  full slots' capacity is passed in, not derived from a context setting yet.
- The loop plan is still a plan: the layer test walks the layers once, not the 48 visits.
- One GGUF file, not a sharded model. Metadata arrays (the tokenizer's) are skipped, not kept.
- Q4_K, Q8_0, Q5_0, Q6_K, F32, BF16 and NVFP4 have shaders. The IQ, Q3_K and TQ formats have no shader; the
  reader knows their sizes for some and refuses the rest by name.
- No fp16 or fp8 activations, no tensor cores (Polaris has none). The sums are fp32.
- One queue. `dispatch` submits and waits per kernel; `sequence_begin`/`sequence_dispatch`/`sequence_end` record a
  layer's kernels into one submission, which is what a layer graph must use. There are no streams, events, graph
  replay or overlap between the card's work and the host.
- A matvec row must be a whole number of blocks (as GGUF requires) and a multiple of 64 values, which keeps the row
  offsets 4-byte aligned for the shared staging. Weight buffers need 16 bytes of padding past the last row.
- The shared array of each matvec is a specialization constant: the caller passes the staged rows and the row's
  word count when it creates the pipeline, and that shape owns the pipeline. The layer test caches one pipeline per
  (type, row length) pair.
- A matvec reads a row range (`row0`), the input at `x_base` and writes at `y_base`, which is how the picked
  experts' slices and the fused gate/up rows are addressed without a copy.

## Next

1. The output head: `output_res_query`'s mix, `output_norm`, the vocabulary projection, and the soft cap. The
   embed row, `rms_norm`, `mix` and the matvecs are in place for it.
2. The tokenizer: the reader skips metadata arrays, so the vocabulary, the merges and the token types need reading,
   and a sampler on top (temperature, top-k, top-p).
3. The 48-slot `KvCache` in place of the per-visit allocations, and an expert cache with pinned staging, so a token
   stops reading 34 MB a layer from the disk.
3. Prompt batches: a grouped quantized GEMM in place of the matvec, and a flash-attention kernel.
4. Opt-in wiring: `--backend vulkan` in setup, `vulkaninfo` in the card check, a run config and a line in the model
   registry; a `vulkan` engine package only once a model runs.

Until step 4 nothing changes for an install: the new folder is not part of the root engine build.
