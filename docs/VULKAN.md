# Vulkan

PolyStrata's engine is CUDA, with HIP for AMD cards, SYCL for Intel Arc and Metal on a Mac. This page is about a
fifth path: PolyStrata's own engine ported to Vulkan, for cards those backends do not reach. The usual one is an AMD
card ROCm dropped, such as the Radeon RX 580 (Polaris, gfx803), but a Vulkan port is also what an Intel iGPU or an AMD
APU under Windows would use.

Two models run on it today. **Inkling 2 Mini** (`strata_vulkan_run`) was the first: the 24-layer model whose middle
twelve layers run three times, with the file's own tokenizer, a sampler and text out. **Gemma 4 26B-A4B**
(`strata_vulkan_gemma4_run`) is the second and the one measured most: thirty layers, 128 experts of which eight answer
each token, the file's tokenizer, a sampler, and a cache that keeps the experts that fit in the card's memory. Gemma
4's greedy text is compared byte for byte with llama.cpp's on four prompts.

This is still a port under construction. It is a project of its own, not part of the root engine build, and setup, the
server and the Terminal do not know it. The default CUDA and HIP builds are untouched.

## What works

`engine/vulkan/` builds one static library (`strata_vulkan`), a second for Gemma 4's graph (`strata_vulkan_gemma4`,
which compiles the shader headers in), the two runners, and the test programs in the table.

| Part | What it does |
| --- | --- |
| `src/runtime.*` | Vulkan instance, device choice (a discrete GPU first), one compute queue, device-local and host-visible buffers, staging uploads and downloads, compute pipelines from SPIR-V, specialization constants, dispatch, a sequence of dispatches in one submission, recorded copies inside that sequence, GPU timestamps, the card's device-local size |
| `src/gguf.*` | GGUF v3: scalar and string metadata, the integer/boolean arrays (the window pattern, head counts) and the tokenizer's string arrays (the vocabulary, the merges), tensor infos, the aligned data section, a whole tensor or a byte range of one |
| `src/tokenizer.*` | Inkling 2's byte-level BPE: the GPT-2 byte alphabet, the pre-tokenizer's split, `ignore_merges` and the merges, encode and decode |
| `src/gemma4_tokenizer.*` | Gemma 4's tokenizer: the same byte alphabet with its own pre-tokenizer, BOS and the end-of-generation ids, encode and decode; ids match `llama-tokenize` on every golden text |
| `src/loop.*` | Inkling 2's 24-as-48 visit plan: the core's layers once per pass, each visit its own slot; read from `loop.start/end/count` and `attention.sliding_window_pattern` |
| `src/kv_cache.*` | The 48-slot key/value layout: a window slot of `sliding_window` positions (a ring) or a full slot of the context, each its base and capacity |
| `src/sampler.*` | The host sampler: temperature, top-k, top-p, min-p and a seed; `--temp 0` is the greedy argmax |
| `src/expert_cache.*` | The per-layer expert LRU: slot and expert maps, hits, misses and evictions; an empty slot is used before a resident expert, and an expert in the current token's picks is never evicted |
| `src/gemma4_model.*` | Gemma 4's weights, buffers and one-token graph: embed, thirty layers, the tied output head and the soft cap, the router readback, the expert cache and the fallback expert path |
| `tools/run.cpp` | The Inkling 2 runner: model and tokenizer load once, a prompt in, sampled text out, one token at a time |
| `tools/gemma4_run.cpp` | The Gemma 4 runner: the same shape, with the expert-cache switches and the diagnostic dumps below |
| `tools/golden_check.py` | Runs the Gemma 4 runner with `--dump-text` and diffs it against `tests/golden/*.txt`, which llama.cpp wrote |

The shaders:

| Shader | What it does |
| --- | --- |
| `rms_norm.comp` | RMS normalization of a row, with the weight and an epsilon |
| `embed_row.comp` | Copy one embedding row of a token table |
| `embed_q4k.comp`, `embed_q6k.comp` | One row of a Q4_K token-embedding table (Inkling) or a Q6_K one (Gemma 4), decoded to floats |
| `matvec_f32.comp` | One row of dense F32 weights against an fp32 vector (the routers) |
| `matvec_bf16.comp` | One row of BF16 weights against an fp32 vector (`attn_sink_proj`) |
| `matvec_q4_k.comp`, `matvec_q8_0.comp`, `matvec_q5_0.comp`, `matvec_q6_k.comp` | One row of the file's GGUF blocks against an fp32 vector |
| `matvec_nvfp4.comp` | Rows of GGUF NVFP4 weights against an fp32 vector (Inkling 2 Mini's experts in the earlier file) |
| `router_topk.comp` | Inkling's expert pick: sigmoid gates, the pick by gate + `exp_probs_b.bias`, top 8, the bare gates normalized and scaled |
| `router_softmax_topk.comp` | Gemma 4's expert pick: softmax over the 128 scores, eight serial argmax rounds, normalized weights, the `min_sum` floor and the per-expert scale |
| `attention_rel.comp` | Inkling's one query head: scaled dot, 16 relative values, per-head sink, softmax and value sum over a window ring or the whole context, and the output gate's sigmoid |
| `qkv_prep.comp` | Inkling's `ink_qkv()` for one token: Q's clip, K's and V's short causal convolution over the slot's state, K's clip, V's head RMS, the cache row, the relative clip |
| `attn_gemma4.comp` | Gemma 4's one query head over the cached keys and values: a sliding window ending at the token, or the whole context; no scale, sink or gate |
| `qk_rope.comp` | Gemma 4's Q and K per-head RMS norm and NEOX rotation, with the proportional-RoPE factor tensor, and V's unweighted norm; writes the cache row |
| `mix.comp` | Inkling's attention-residual mix: a softmax over the block's streams by their normalized dot with a learned query, their weighted sum, and optionally the RMS norm |
| `conv_add.comp` | Inkling's post-attention or post-FFN short convolution and the stream's update |
| `situ_mul.comp` | Inkling's experts' activation, SiTU(gate, up) with its two betas |
| `geglu_mul.comp` | Gemma 4's experts' activation, `gelu_tanh(gate) * up` |
| `moe_sum.comp` | The picked experts' weighted sum |
| `cat_norm.comp` | Inkling's loop controller input: the two rows, each by its own inverse RMS, one after the other |
| `gate.comp` | Inkling's loop controller output: `cur - tanh(forget) * cur + tanh(gain) * msg` |
| `scale.comp` | Gemma 4's per-layer `layer_output_scale` on the residual stream |
| `softcap.comp` | The logits' soft cap, `cap * tanh(x / cap)` |
| `silu_mul.comp` | SwiGLU's `silu(gate) * up` |
| `add.comp` | Residual sum |

The matvecs decode the file's own blocks: 144 bytes a Q4_K super-block (`d`, `dmin`, 12 scale/min bytes, 128 nibble
bytes), 34 bytes a Q8_0 block (a half scale and 32 signed bytes), and 36 bytes an NVFP4 block (four UE4M3 scales
and 32 bytes of packed E2M1 values for 64 values). Nothing is repacked. Rows are staged in shared memory first,
because a lane that read its own small block from global memory split cache lines; the shared staging took the
Q8_0 matvec from 25 to 92 GB/s on the card below, and the NVFP4 kernel puts three 1,152-wide rows in one 64-lane
workgroup instead of using 18 lanes for one.

## Build and run

```sh
cmake -S engine/vulkan -B build-vulkan -DCMAKE_BUILD_TYPE=Release
cmake --build build-vulkan -j
ctest --test-dir build-vulkan --output-on-failure
```

The build needs the Vulkan loader and headers and `glslc`, the shader compiler in the Vulkan SDK. On Ubuntu,
`sudo apt install libvulkan-dev glslc` provides both; on Windows or for the newest tools, install the
[Vulkan SDK](https://vulkan.lunarg.com/sdk/home). Nothing else is needed at run time but the loader and a driver.

`ctest` runs the tests that need no model plus, when `STRATA_VK_MODEL` names a Gemma 4 file, the tokenizer test and
the golden check. Without the model they print `SKIPPED` and return 77, the convention of the engine's GPU tests.
The tests that need the card also return 77 when there is no Vulkan compute device. The golden check is the slow one:
**about two minutes** on the card below, because it generates four short texts one token at a time and compares every
byte.

```sh
export STRATA_VK_MODEL=/path/to/Gemma4-26B-A4B-Q4_K_M.gguf
ctest --test-dir build-vulkan --output-on-failure
python3 engine/vulkan/tools/golden_check.py --model "$STRATA_VK_MODEL" \
    --llama-bin /path/to/llama.cpp/build/bin
```

The second command repeats what the ctest entry does and prints one line per case (`MATCH`, or the first differing
byte and both texts). `--write-golden` rewrites `tests/golden/*.txt` from llama.cpp instead; it refuses a prompt whose
llama.cpp text changes under the stability checks below.

The Inkling 2 runner:

```sh
./build-vulkan/strata_vulkan_run --model /path/to/Inkling.gguf --prompt "Hello" -n 4 --temp 0
```

The Gemma 4 runner:

```sh
./build-vulkan/strata_vulkan_gemma4_run --model "$STRATA_VK_MODEL" \
    --prompt "The capital of France is" -n 16 --temp 0 --ignore-eos --stats
```

A tensor from a real model, on the card:

```sh
./build-vulkan/strata_vulkan_real_test --model MODEL.gguf \
    --tensor blk.0.attn_q.weight                 # a dense Q8_0 projection
./build-vulkan/strata_vulkan_real_test --model MODEL.gguf \
    --tensor blk.0.ffn_down_exps.weight --expert 0   # one expert
./build-vulkan/strata_vulkan_router_test --model MODEL.gguf          # every layer's top-8 router
./build-vulkan/strata_vulkan_layer_test --model MODEL.gguf --layers 24 --tokens 2   # the whole stack, card against CPU
./build-vulkan/strata_vulkan_tokenizer_test --model MODEL.gguf --text "Hello world"
./build-vulkan/strata_vulkan_plan_test --model MODEL.gguf            # the 24-as-48 plan, no GPU
```

The tests take `--device N` to pick a card. They exit 0 when everything matches, 1 on a mismatch and 77 when there is
no Vulkan compute device (the real-model tests also need a file). `STRATA_VK_VALIDATE=1` turns on
`VK_LAYER_KHRONOS_validation` when the layer is installed.

## Inkling 2 Mini

The first model to run end to end on this port. `strata_vulkan_run` loads the file once, keeps every dense tensor and
the 48 visits' KV rows and convolution states on the card, reads an expert's slice from the file when the router picks
it (so the 17 GB of experts never has to fit in VRAM), prefills the prompt one token at a time, samples, and writes
the text out. On this box the command in *Build and run* (`--prompt "Hello" -n 4 --temp 0`) exited 0 and printed
`HelloHelloHelloHelloHello`: the prompt, then the four tokens it generated, each of them `Hello` again. The runner's
own banner for the Q4_K_M file says 24 layers, 128 experts with 8 picked,
vocabulary 200,058 and a 1,024-position window. It has no golden text file and no expert cache; Gemma 4 is the model
with both.

### The kernels and a token

The tests below check each stage against the same arithmetic on the CPU. The synthetic benchmark runs 200 dispatches
after warm-up and reads Vulkan timestamp queries, so the times are the card's, not the host's. Every timing in this
section is from the RX 580 and Xeon host named under *Gemma 4, Measured* below; the synthetic table is the range of
three runs taken on 2026-11-26.

A decode matvec of a 4096 x 4096 matrix, the shape of a dense projection in these models:

| Weights | Per matvec | Weights and activations read | Per second | Effective products |
| --- | ---: | ---: | ---: | ---: |
| Q4_K, 9.4 MB | 0.140 ms | 67.6 to 67.8 GB/s | 7,143 to 7,158 matvec/s | 240 GFLOP/s |
| Q8_0, 17.8 MB | 0.193 to 0.194 ms | 91.9 to 92.4 GB/s | 5,146 to 5,175 matvec/s | 172 GFLOP/s |
| NVFP4, 9.4 MB | 0.209 to 0.210 ms | 45.2 GB/s | 4,770 to 4,777 matvec/s | 159 GFLOP/s |

The card's rated memory bandwidth is 256 GB/s; the Q4_K shader is not there yet, the Q8_0 one is at 36% and the NVFP4
one at 18%. The correctness checks agree with the CPU reference to a relative error below 1e-6 (fp32 sums in another
order). These are synthetic blocks, not a model.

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

The layer stack runs the file's real layers over a row of tokens, one token after another, the way a decode does it.
Each layer is two submissions: the attention side and the expert side. The same chain runs on the CPU in double, in
the same order, and every stage is compared.

| Run | Attention | FFN input | Experts' sum | Stream after the layer | Router weights |
| --- | ---: | ---: | ---: | ---: | ---: |
| 24 layers, 1 token | 2.6e-6 | 3.6e-6 | 8.2e-6 | 1.3e-5 | 1.4e-6 |
| 24 layers, 2 tokens | 5.9e-6 | 5.3e-6 | 1.8e-5 | 1.5e-5 | 1.7e-6 |

The loop is walked as the model walks it: layers 0 to 5, the core 6 to 17 three times, then 18 to 23 — **48 visits**,
each with its own KV rows and convolution states; 40 are window visits and 8 full. The controllers were checked on
their own: **48 controllers** (12 core layers x q/k/v/ffn) on a fixed pair of rows, worst relative difference
**6.0e-7**, and the messages against the CPU's mix, 6.0e-7.

| Two tokens (`--ids 30774,152102`) | Attention | FFN input | Experts' sum | Stream | Logits |
| --- | ---: | ---: | ---: | ---: | ---: |
| position 0 | 3.0e-6 | 4.6e-6 | 8.3e-6 | 1.1e-5 | 1.1e-5 |
| position 1 | 5.7e-6 | 7.2e-6 | 2.0e-5 | 1.7e-5 | 1.7e-5 |

With `--token ID` a decode starts from that row of the Q4_K embedding table, walks the 48 visits, mixes the block
streams and the last stream, norms, multiplies the 201,024-row Q6_K `output.weight`, applies the soft cap and picks.
Token ids 1, 1000 and 88888 each gave the same argmax on the card and on the CPU, with the whole logit vector within
1.2e-5 relative.

The tokenizer test reads the file's own vocabulary, merges and token types and runs Inkling's algorithm. Every text
tried produced the same ids as `llama-tokenize -m FILE -p TEXT`, and decoding them gives the text back:

| Text | Ids | llama-tokenize |
| --- | ---: | --- |
| `Hello world` | 2 | same |
| `The quick brown fox jumps over the lazy dog.` | 12 | same |
| `1234 + 5678 = 6912, and 0.5 is a half.` | 22 | same |
| `Don't stop; it's 3.14 - isn't it?` | 18 | same |
| `  leading and trailing spaces  ` | 7 | same |
| `Ünïcode: café, naïve, Ελληνικά, 日本語.` | 20 | same |

The Unicode categories are approximated outside Latin and the common blocks, so a script far from those may split
differently; the byte fallback keeps the round trip exact either way.

A layer's kernels go to the card in one submission. The same seven-kernel attention block took **0.506 ms** as one
sequence against **1.145 ms** as seven separate `dispatch` calls: a submit and a fence wait costs about as much as a
small kernel on this card, which is why the graph records a sequence.

## Gemma 4 26B-A4B

### The model and what runs

The file is HauhauCS's
`Gemma4-26B-A4B-QAT-Uncensored-HauhauCS-Balanced-Q4_K_M.gguf`, architecture `gemma4`, 16.8 GB on disk (15.6 GiB):
30 layers, 128 experts of 704 values, eight experts a token, embedding width 2,816, vocabulary 262,144, and a tied
Q6_K output head (there is no `output.weight`). The weights the model keeps on the card are **1.54 GiB**; the routed
experts are **15,130,165,248 bytes (14.1 GiB)**; the file has no IQ, Q3_K or TQ blocks. The `MTP` in the file name is a
draft head this port does not read.

A token's path, all on the card: the Q6_K embedding row, its norm, then thirty layers. Each layer is the reference's
order: the attention norm, Q/K/V, the per-head RMS and NEOX rotation (with Gemma 4's proportional RoPE factors on the
full layers), attention over a sliding window or the whole context, the output projection, the post-attention norm and
the residual, then the pre-FFN norm, the router, the eight experts' gate/up, GeGLU and down, their weighted sum, and
the layer's scale. Last comes the output norm, the 262,144-row tied head and a soft cap of 30. The weights, the KV
rows and the working buffers stay on the card; the 14.1 GiB of experts is read into host RAM once and the ones that
fit are cached on the card.

### The command line

```
strata_vulkan_gemma4_run --model MODEL.gguf
    [--prompt "text" | --prompt-file FILE | --tokens id,id,...]
    [-n N] [--temp T] [--top-k K] [--top-p P] [--min-p M] [--seed N]
    [--ctx N] [--device N] [--ignore-eos]
    [--expert-ram on|off] [--expert-ram-gb N] [--expert-vram-mib N] [--prompt-batch N]
    [--dump-text FILE] [--dump-ids FILE] [--dump-top K] [--stats]
    [--dump-router FILE] [--dump-logits-bin FILE] [--force-expert LAYER:SLOT:EXPERT[@POS]]
```

| Flag | What it does |
| --- | --- |
| `--model FILE` | The Gemma 4 GGUF. It is loaded once and kept on the card. |
| `--prompt TEXT` | Text in; the tokenizer adds BOS, as llama.cpp does for this model. |
| `--prompt-file FILE` | The same, from a file (a trailing newline is part of the prompt). |
| `--tokens ID,ID,...` | A prompt already in ids, with no BOS added. |
| `-n N` | Tokens to generate (default 32). `--tokens-out` is the same flag. |
| `--temp T` | Sampling temperature (default 0.8). `--temp 0` is the greedy argmax the golden files use. |
| `--top-k K` | Keep the K best logits (default 40; 0 disables). |
| `--top-p P` | Keep the smallest set of tokens whose probabilities reach P (default 0.95). |
| `--min-p M` | Drop tokens below M times the best token's probability (default 0, off). |
| `--seed N` | The sampler's seed (default 0x9E3779B97F4A7C15); the same seed gives the same text. |
| `--ctx N` | KV rows, prompt and generated together (default 2048). The largest this build's attention covers is 8192. |
| `--device N` | Which Vulkan card, in the runtime's enumeration order (default: the first discrete GPU). |
| `--ignore-eos` | Do not stop at an end-of-generation token, and ban every EOG logit before sampling, as llama.cpp's flag does. |
| `--expert-ram on\|off` | Preload the 14.1 GiB of experts into host RAM (default on); off reads each pick from the file (the S5 path). |
| `--expert-ram-gb N` | Refuse the preload before reading if it would take the host copy past N GiB (default 32). |
| `--expert-vram-mib N` | The per-layer device cache's budget. Default 0 works it out from the card; see *Sharing the card*. |
| `--prompt-batch N` | Prefill the prompt in chunks of N tokens, 32 to 256. Off (0) by default, which is the serial prefill byte for byte. Larger chunks dedup more of the MoE; 256 is the capacity. See *Batched prefill*. |
| `--kv fp32\|fp16` | The KV cache's storage. `fp32` is the default and unchanged; `fp16` packs keys and values as fp16 pairs, halving the caches (no fp16 arithmetic). See *fp16 KV cache*. |
| `--dump-text FILE` | Write exactly the generated text, the bytes the golden check compares. |
| `--dump-ids FILE` | Write the generated ids, comma-separated, so they can be compared with llama.cpp's `tokens`. |
| `--dump-top K` | Print the top K logits and probabilities after the prompt and after every forwarded token. |
| `--stats` | Print load, prefill and decode times, submissions, copies, and the expert cache's hits and misses. |
| `--dump-router FILE` | Diagnostic: one line per layer and position with the 128 scaled router scores, the eight chosen ids and their weights. Use it to see how close the eighth and ninth experts were when a pick diverges. |
| `--dump-logits-bin FILE` | Diagnostic: one binary record per forward (int32 position, int32 token, then the soft-capped logits as f32). Use it to compare position by position with a reference, instead of only the text. |
| `--force-expert LAYER:SLOT:EXPERT[@POS]` | Diagnostic, repeatable: replace one router pick before the expert slices are read, at one position or at every position. Use it to measure how far one different expert moves the logits; the S4 finding used `--force-expert 29:5:14@9`. |

The diagnostic flags are off by default and the forward pass does not read them; they exist because the golden rule
below was established with them.

### Measured

One card: an **AMD Radeon RX 580 (Sapphire, 8 GB, Polaris10, gfx803)** on Linux, RADV from Mesa 26.0.0-devel,
Vulkan 1.4.330, driver 25.99.99; CPU a Xeon Silver 4210 (40 threads); host 62 GiB of RAM. The build: GCC 13.3, glslc
2023.8 (shaderc), `-O`. The card is shared in this session with two `llama-server` processes of another user, so
absolute times move with what they are doing; the numbers below are one session's, not a promise.

The same prompt and the same 16 greedy tokens, from the three stages that changed the expert path:

| Stage | Decode | Rate | What changed |
| --- | ---: | ---: | --- |
| S4, `ab1aed371` | **1917 ms/token** | 0.52 tok/s | One submission per expert upload, a file read per pick |
| S5, `2f1700665` | **1259 ms/token** | 0.79 tok/s | One staging arena and recorded copies inside the layer's sequence |
| S6, `a93f0b10f` | **327 ms/token** | 3.05 tok/s | 14.1 GiB preloaded into host RAM, per-layer device LRU |

A re-run on the final tree (same prompt, 15 forwards, the two tenants idle) measured **263 ms/token** (3.81 tok/s)
with the same 69.4% hit rate (3,499 hits, 1,541 misses) and 178 evictions. The table keeps the S6 figure as the one
recorded with that commit; the difference is what the shared card was doing, not a code change.

The S6 run's cache figures: **69.4% hit rate** (3,499 hits, 1,541 misses), 178 evictions, **0.28 GB of expert bytes
copied to the card per position** against 0.90 GB at S5. The automatic budget is **5368 MiB** on this 8 GB card:
8192 MiB device-local minus 2056 MiB the model already holds minus a 768 MiB reserve. That gives **43 slots** in the
14 layers whose down projection is Q8_0 and **52** in the 16 that are Q5_0, out of 128 experts; the arenas use
5.22 GiB of the 5.24 GiB budget.

Load is **3.3 s** without the preload and **17.4 s** with it, 14.1 s of which is reading the experts into host RAM
with the file already in the page cache. The disk measures **131 MB/s**, so a first read from a cold disk is about
**two minutes** more, once. A later run on the same shared box measured 15.7 s of load and 12.5 s of preload while
the tenants were idle; on this card they move the number.

For the same prompt, llama.cpp on this box with `-ngl 0 -t 16` decodes at **7.66 tok/s** (build b12789). That is the
speed class the port is compared with, not a promise that a Vulkan card beats it.

### Batched prefill (W1, Milestone 1)

`--prompt-batch N` (32 to 256, off by default) prefills a prompt in chunks. The embedding, the norms, the dense
projections, the router and the dense MLP run **once a chunk**: a grouped GEMM where one weight row is read from the
card once for all of the chunk's tokens instead of once a token. The attention stays **per token**, exactly as the
serial graph runs it, so every token still reads its own causal window; the routed experts are grouped by expert in
Milestone 2 (below). The logits are computed for each chunk's last token only. The sliding-window caches become a ring of
`window + N` rows, as the reference allocates it, so a row one token writes cannot land on a slot another token of the
same chunk still reads; today each token's row is written just before its own attention. The batch's own buffers and
the larger rings cost **about 19 MiB at 32 tokens and 154 MiB at 256** (6.7 + 12.5 MiB, and 53.8 + 100 MiB: the
token-major buffers, then the ring's extra `N` rows over the 25 sliding-window layers). Milestone 2's compact buffers
and round staging add **43.4 MiB at 32 and 115.6 MiB at 256**, so the W1 build's batch path costs **about 63 MiB
at 32 and 269 MiB at 256**; the expert cache's budget measured 63 MiB lower at 32 (5305 against 5368 MiB) and 269 MiB
lower at 256 (5099 against 5368). W4c's two 4 MiB verify buffers are allocated in the same batch block, so the current
build's batch path is 8 MiB larger and those budgets 8 MiB lower (about 5297 and 5091 MiB); the W1 figures are kept as
measured for that step. Those per-buffer figures are derived from the loader's allocation expressions at
`--ctx 2048` (where `ring = window + rows`), and the budget deltas are the banners those runs printed. With the flag
off nothing is allocated and no new kernel is built, so the serial path and the four golden texts are unchanged.

Measured on the same RX 580 and host as above, on 2026-11-29, with the two tenants idle:

| What | Serial | `--prompt-batch 32` |
| --- | ---: | ---: |
| 256-token prompt at `--ctx 2048`, second run of two in one process | 228 ms/token | 209 ms/token |
| 256-token prompt, first run of the two | 254 ms/token | 218 ms/token |
| 903-token prompt, separate runner processes | 3.29 tokens/s | 3.40 tokens/s |
| 1839-token prompt, separate runner processes | 3.10 tokens/s | 3.22 tokens/s |
| Decode, 32 greedy tokens (`--stats`) | 256 ms/token | 245 ms/token |
| Golden cases, greedy text | 4 of 4 match | 4 of 4 match |
| 312-token prompt, 8 greedy tokens, generated text | one text | the same text |

The four golden prompts are 6 to 21 tokens long, so with the flag they exercise the larger ring and the per-token
path, not a full chunk; the batched evidence is the id match on the long prompts and the identical 312-token text.

A synthetic 4096 x 2816 Q4_K row set, read once for 32 tokens: the grouped GEMM took **3.98 ms** against **7.61 ms**
for 32 matvec dispatches, so the shape does save the repeated weight read. The end-to-end win is small on this card
because the dense weights are a minor part of a prompt token's time: the per-token attention (about 420 MB of window
reads a token at the full window) and the per-token expert path (163.9 MB gathered and copied per position at a
141-token prompt, 82.1% hit rate, and 24 small matvecs a layer) dominate, and Milestone 1 leaves both unchanged.
Separate runner processes move the prefill numbers by 5 to 10% between runs (141 tokens measured 3.52 to 4.05
tokens/s in two serial runs), so the long-prompt rows above are equal within that spread and the 256-token pair is
the one controlled measurement. These are one session's numbers, not a promise. W1's Milestone 2 grouped the MoE by
expert; Milestone 3 (blocked attention) is where the remaining time is.

### Grouped MoE (W1, Milestone 2)

A chunk's `n * n_used` picks become **compact rows sorted by expert** (the reference's representation): `bounds[e]`
says where expert `e`'s rows start, `tok[row]` the row's token and `place[row]` its original route slot in
`[0, n * n_used)`. Each **distinct expert runs once**: its gate and up projections are one grouped GEMM over all of
its rows (the expert's weight row read once for them), then GeGLU, then its down projection; the down outputs are
scattered back with `place` and the weighted sum runs in each token's own top-k order, straight into the batched tail.
A resident expert is read **in place** from its cache slot; the missing ones are staged in rounds of at most
`n_used` experts through the host arena and two round buffers. The batch never calls `ExpertCache::plan()`: it reads
the resident set with `slot_of()` only, so a prompt batch neither counts nor moves anything (a prompt batch's
`cache_evictions` is 0, and every slot and counter is identical before and after it). A layer without a device cache,
and a call below the 32-row threshold, keep the per-token path. The grouping's own buffers cost about 43 MiB at 32
rows and 116 MiB at 256, the round staging being 33 MiB of that at either size (see *Batched prefill*).

The gathered bytes fall as the chunk grows, because a chunk gathers each of its distinct missing experts once and the
frozen cache cannot reuse a previous chunk's residents. Measured on the RX 580, 312-token prompt, `--ctx 2048`, greedy
8 tokens, text identical to the serial run in every row:

| `--prompt-batch` | Prompt | Gathered a position | Evictions |
| --- | ---: | ---: | ---: |
| off (serial) | 3.46 tokens/s | 173.3 MB | 12,998 (whole run) |
| 32 | 2.96 tokens/s | 229.2 MB | 874 (the 24-row tail) |
| 64 | 4.42 tokens/s | 150.7 MB | 0 |
| 128 | 6.04 tokens/s | 105.1 MB | 0 |
| 256 | 7.51 tokens/s | 77.4 MB | 0 |

The 874 evictions at 32 are the final 24-token chunk: below the threshold it is the reference's one-token-at-a-time
shape and may fill the cache; every chunk of 32 rows or more evicts nothing. The same prompts at the full capacity:
**903 tokens 6.86 tokens/s** (131.61 s, 50.9 MB a position) and **1839 tokens 5.88 tokens/s** (312.57 s, 49.2 MB a
position), against Milestone 1's 3.40 and 3.22 tokens/s at chunks of 32 and the serial path's 3.29 and 3.10 (the
handover's numbers; this milestone does not touch the serial path): about two times the serial rate and 1.8 to 2.0
times Milestone 1. At chunks of 32 Milestone 2 is about 14% *slower* than
Milestone 1 (2.93 against 3.40 tokens/s at 903), because the frozen cache gives up the cross-token hits the
one-token path was getting; the grouping pays once the chunk is large enough to dedup more than the cache would have
kept.

A batch that forces rounds: a 32-token prompt in one chunk with layer 3's slot 0 forced to 16 distinct experts over
positions 0..15 gathered **7,562 MB in 263 staging rounds** (236.3 MB a position, 16.44 copies a position, 444
submissions) with **0 evictions** and a cache view identical before and after; the test also checks layer 1 (8 distinct
forced experts: 8 gathered in 1 round) and layer 2 (one expert in all eight slots: gathered once).

One defect found and fixed here: a layer's 256 per-token attention dispatches in **one** submission, at a position past
the window, reset the RX 580's device (`VK_ERROR_DEVICE_LOST`) at 1839 tokens. The same chunk shape failed with
Milestone 1's per-token MoE, so it was the batched graph's submission length, not the grouping; the per-token rope and
attention are now submitted in segments of 32 rows, and the 1839-token prompt at `--prompt-batch 256` completes.

### Blocked attention (W1, Milestone 3)

The batched prompt's attention is now one dispatch over a whole chunk, `attn_batch.comp`. A workgroup covers a block of
**8 tokens of one query head**, and walks their key rows in blocks of **32** over the union of the block's tokens'
rows. Scores are scalar **fp32** (no tensor cores, no DP4A), and the softmax is the reference's online one: new block
max, `P = exp(S - new_top)`, `shrink = exp(old_top - new_top)`, `O *= shrink`, `sum = old_sum*shrink + ΣP`,
`O += P·V`, divided by the sum at the end. The mask is the reference's own row rule, applied per token inside a block
that spans the block's union (`lo(p) = window > 0 && p >= window ? p - window + 1 : 0`, `hi(p) = p`, `whole` false: the
image exception is W8). A key block ends where the ring starts over, so no block straddles the wrap, and every K/V row
of the chunk is stored before the dispatch runs: causality is the mask, not the order of the writes. A block with no
allowed key for a token leaves its state alone (`f = 1.0` when the block max is `-INFINITY`), as the reference does, so
it cannot make a NaN. Q, K, V, the scores, the softmax and O stay fp32; that is a numerical difference from the
reference's fp16-rounded Q and P, not an attempt to match it bit for bit.

The tiling is one workgroup a query head and 8 tokens: 8 tokens x 32 keys is 256 threads, so a score needs no
cross-lane reduction (one thread a token-and-key pair), and the value phase gives a warp a token and its lanes the head
width. It adds no buffers: it reads the Q/K/V the per-token path already builds and writes the same
`[token][n_head][dim]` output. The per-token attention stays for the serial graph and for calls below the 32-row
threshold (decode, and a final partial chunk); a layer without a device cache (the S5 fallback) keeps its **experts**
per token, but its attention is chosen by the row count alone, so a 32-row chunk of such a layer runs the blocked
attention too.

Measured on the RX 580 in one session, before and after (903-token prompt, the runner's `--stats`; the attention line is
the wall time of the attention sequences, one submission each):

| What | Per-token (M2) | Blocked (M3) |
| --- | ---: | ---: |
| prompt, `--prompt-batch 256` | 130.33 s, 6.93 tokens/s | **88.88 s, 10.16 tokens/s** |
| attention time, same run | 39.35 s, 43.57 ms/position | **1.30 s, 1.43 ms/position** |
| prompt, `--prompt-batch 32` | 307.55 s, 2.94 tokens/s | **270.49 s, 3.34 tokens/s** |
| attention time, chunks of 32 | 40.34 s, 44.68 ms/position | **3.71 s, 4.10 ms/position** |

and 1839 tokens at `--prompt-batch 256`: **176.90 s, 10.40 tokens/s**, attention 3.67 s (1.99 ms/position), against the
per-token path's 312.57 s (5.88 tokens/s). The attention was 30% of the chunk-of-256 prompt before and is 1.5% after;
the rest is the dense work and the experts, which Milestones 1 and 2 changed. The kernel matches the per-token kernel
on the same Q and cache to a worst relative error of **2.5e-06** (dim 256, window 12, ring 24, token blocks of 1..16,
positions before/at/after the window and across the wrap) and **4.3e-06** (dim 512, full layers); both mask checks
pass - a full-layer query's output is unchanged when every later row is set to 1e30, and a sliding-window token's is
unchanged when the rows below its window are. The runner's greedy text is byte-identical to the serial path on a
312-token prompt at chunks of 32 and 256 and, with the ids, on a 903-token prompt at 256.

### Dense grouped GEMM: the token group (workstream D)

The batched prompt's dense projections (front Q/K/V, output O, FFN gate/up/down and the router) are the W1 grouped
GEMMs: one workgroup a weight row, 64 threads, the row staged in shared memory and the tokens accumulated in a
register group.  The group was fixed at 8; the shader's `TOKENS` is now a specialization constant, and the model uses
**32 for Q4_K/Q8_0/F32 and 8 for Q6_K** (`--dense-tokens` overrides; the Q6_K cap came from the measurement below).
The batch path is opt-in; the serial path never uses the grouped GEMM, so the default non-batch output is unchanged.

`strata_vulkan_gemma4_run --dense-bench 256` times each shape on the loaded layer 0 with the real weights and the
real pipelines.  The kernel is **instruction-bound, not bandwidth-bound**: the weight traffic is only 0.2-2.6 GB/s
against the card's much larger VRAM bandwidth, and the group reduces the per-group scale decode and barrier
reduction.  Xeon Silver 4210 + RX 580, 2026-12-02:

| Shape (n=256) | Group 8 | Chosen (32; Q6_K 8) | Speedup | Weight GB/s (chosen) |
| --- | ---: | ---: | ---: | ---: |
| Q 4096x2816 Q4_K | 32.52 ms | 22.52 ms | 1.44x | 0.28 |
| K 2048x2816 Q4_K | 16.10 | 11.10 | 1.45x | 0.28 |
| V 2048x2816 Q6_K | 8.61 | 8.53 | 1.01x (group 8) | 0.53 |
| O 2816x4096 Q4_K | 37.33 | 18.68 | 2.00x | 0.33 |
| FFN gate 2112x2816 Q4_K | 16.59 | 11.35 | 1.46x | 0.28 |
| FFN up 2112x2816 Q4_K | 16.54 | 11.38 | 1.45x | 0.28 |
| FFN down 2816x2112 Q8_0 | 30.04 | 29.30 | 1.03x | 0.21 |
| router 128x2816 F32 | 1.56 | 1.52 | 1.03x | 0.91 |
| **per layer** | **159.3 ms** | **114.4 ms** | **1.39x** | |

At n=32 the per-layer sum is 19.51 -> 15.32 ms (1.27x); Q4_K O gains 1.75x, the Q6_K V is flat at group 8 and 1.8x
**slower** at group 32 (1.32/1.37/2.37 ms at groups 8/16/32; n=256: 8.61/11.57/22.07), which is why Q6_K is capped.  A
group 16 for everything is 146.6 ms/layer at n=256, worse than the per-kind 32 choice (114.4).  The per-shape times
are one run on the shared card: an independent re-run measured Q 30.03, K 13.11, V 10.51, O 57.91, gate 11.45, up
11.44, down 131.86 and router 2.18 ms (O/down 3-4.5x slower under contention while Q/K/gate/up/V stayed close), so the
per-shape magnitudes are not stable there; the direction (group 32 helps the dense, the experts now dominate) is.  The
end-to-end prompt gains below are that same implementer run.

Prompt, 1,022 tokens, `--temp 0 --ignore-eos`, 32 CPU threads (CPU-miss profiles) and the all-GPU batch:

| Arm | Before (group 8) | After | Gain |
| --- | ---: | ---: | ---: |
| CPU batch 256, same-prompt | 42.94 s (23.80 tok/s) | **37.24 s (27.44)** | +15.3% |
| CPU batch 256, cross-prompt | 58.56 s (17.45) | **52.12 s (19.61)** | +12.4% |
| CPU batch 32, same-prompt | 53.67 s (19.04) | **49.78 s (20.53)** | +7.8% |
| CPU batch 32, cross-prompt | 75.08 s (13.61) | **70.90 s (14.41)** | +5.9% |
| all-GPU batch 256 | 76.07 s (13.44) | **69.49 s (14.71)** | +9.5% |

The dense phases at batch 256 fall from front 7.62 / FFN 13.11 s to **5.97 / 8.23 s**; the phase-table per-layer
dense GEMMs are 19.1 -> 13.7 s.  The generated ids are identical before/after and CPU vs all-GPU at 1,022 tokens; the
six-prompt batch test and the 128/64 serial ids pass; the default and CPU-mode text goldens are 4/4.  `ctest` with
model+mmproj is **25 of 28 passed** (the draft and two spec checks skipped without STRATA_VK_DRAFT), 1043.18 s; the
batch test 348 s, the parity check 492 s.

The remaining split after the change (CPU batch 256 same-prompt, 37.24 s): experts **21.37 s (57%)**, the dense
front+FFN **14.20 s (38%)**, gather 4.12, attention 1.40, head 0.06, and the rest.  The next gain is the expert side
(the CPU product and the resident GPU work), not another dense token group; a per-tile workgroup mapping or a
vectorized decode inside the shader would be the dense follow-up if it is revisited.  VRAM is unchanged: the group
only changes the shared reduction array and registers, no new buffer.

### fp16 KV cache (W2)

`--kv fp16` (off by default: `fp32`) stores the key and value caches as packed **fp16 pairs**: each cache is a `uint`
array of `cap * kvl / 2` words, two halves a word, and value `i` of a head is word `(base + i) >> 1`, half `i & 1`.
`dim` (256 or 512), every row stride and the cache base are even (the base is 0 in this model), so a pair never
straddles a word. The shaders use `packHalf2x16` / `unpackHalf2x16` only - conversion instructions on a `uint`, no
`float16_t` and no fp16 arithmetic (Polaris has none) - and every score, softmax and value sum stays fp32. On this card
`packHalf2x16` **truncates** toward zero (measured: -0.190492883 stores as -0.190429688), so a stored value is within
one fp16 ulp of the fp32 value; the read path is exact.

**The mechanism.** The five KV-touching shaders have fp16 variants alongside the fp32 files (`qk_rope_fp16`,
`qk_rope_batch_fp16`, `attn_gemma4_fp16`, `attn_gemma4_batch_fp16`, `attn_batch_fp16`), each a copy of its fp32 file
with only the cache element fetch or store replaced. The model builds the pipelines for the run's format at load, so
the dispatch sites need no branch, the fp32 shaders are byte-for-byte the ones that were approved, and a run cannot mix
formats. The caches are allocated at 2 bytes a value instead of 4, and the per-layer bytes go into `--stats`.

Measured on the RX 580 at `--ctx 2048` (the bytes are the loader's actual allocation, from the `--stats` banner):

| Run | fp32 KV | fp16 KV | Expert budget |
| --- | ---: | ---: | ---: |
| serial, any chunk | 480 MiB | **240 MiB** | 5368 → 5608 MiB |
| `--prompt-batch 256` (ring = window + 256) | 580 MiB | **290 MiB** | 5099 → 5389 MiB |

The freed memory goes to the expert cache, which is the resource that limits decode. On the two longer prompts the
greedy text and ids are **identical** in both formats (312 tokens serial; 903 tokens at `--prompt-batch 256`), and the
prompt rates are 3.49 vs 3.56 tokens/s and 9.31 vs 10.06 tokens/s - inside this card's run-to-run spread (the same
fp32 configuration measured 88.9 to 97.0 s across the session), so no speedup is claimed; the attention time fell from
1.59 to 1.54 s, also inside the spread. Against llama.cpp (whose default is fp16 KV) the default `--kv fp32` still
matches **4 of 4** golden texts; `--kv fp16` matches **3 of 4**, the `code` case flipping a near-tie (llama.cpp's
own text there is stable under fp32 and fp16 KV, so this is this port's fp32 activations meeting fp16 storage, not an
indexing error). Those two longer prompts agreeing is an example, not a guarantee that fp16 storage leaves the text
alone: whether it does depends on the prompt's near-ties. Review measured a 341-token prompt diverging at a four-way
near-tie whose fp32 top four lay within **0.062** logits, and the `code` golden flips at **0.135**.

### Where a token's time goes (W3, step 1)

`--stats` now prints a phase table as well: the host clock around every synchronous submission (`sequence_end`
submits and waits), around the host gather, the router readback and the runner's own tail (logits download, sampling,
detokenize and write). The timing is opt-in (`Gemma4Params::phase_timing`, set by `--stats`); with it off no clock is
read at all, and with it on the same 32-token decode produced the same ids. It adds no GPU timestamp, no barrier and no
submission, so it cannot perturb the arithmetic; two clock reads a phase are below this card's run-to-run spread (two
identical 128-token decode runs measured 161.4 and 165.6 ms a token, 2.6% apart). Each phase includes its own submit and
fence, so "GPU math" is not isolated from the submission: an empty sequence, measured on its own, costs **64 µs**, and
the serial decode's 61 submissions a token therefore carry a 3.9 ms floor (2.4%).

Measured on the RX 580, 2026-11-30. A serial decode of 128 greedy tokens (`--prompt "The capital of France is" -n 128
--temp 0 --ignore-eos --stats`), whose repeated text gives an unrepresentatively high 89.9% expert-cache hit rate
(24.35 misses and 91.7 MB gathered a position):

| Phase | Total | Per token | Share |
| --- | ---: | ---: | ---: |
| layer submission (attention, router matvec, dense MLP) | 4.42 s | 34.8 ms | 21.6% |
| expert submission (slot copies, matvecs, moe_sum, tail) | 10.03 s | 79.0 ms | 49.0% |
| host staging (`stage_experts`: LRU plan, hit/miss bookkeeping, misses' memcpy) | 4.00 s | 31.5 ms | 19.5% |
| head (final norm, output matvec, softcap) | 0.92 s | 7.2 ms | 4.5% |
| logits download | 0.98 s | 7.6 ms | 4.8% |
| sampling | 0.14 s | 1.1 ms | 0.7% |
| router readback | 0.00 s | 0.0 ms | 0.0% |
| detokenize and print | 0.00 s | 0.0 ms | 0.0% |
| gap (wall not covered by a phase) | 0.01 s | 0.1 ms | 0.0% |
| wall | 20.49 s | 161.4 ms | 100% |

The same decode with **sampled** text (`--temp 0.8`, 22 tokens, a 73.3% hit rate, 64.11 misses and 242.5 MB a
position - closer to the handover's 69.4%) costs **276 ms a token**: layer 32.5 (11.8%), host staging 75.1 (27.2%),
expert submission 147.7 (53.5%), head 7.2, logits download 10.7, sampling 2.4, gap 0. The expert cache's budget moves
the two staging phases together: at `--expert-vram-mib 3000` the greedy run had 47.13 misses and 177.1 MB a position,
and took 250 ms a token (gather 50.3, experts 146.9) against 161 ms with the automatic budget's 24.35 misses (gather
31.5, experts 79.0). Each extra missing expert therefore costs **about 0.83 ms of host staging and 2.98 ms of expert
submission (3.8 ms)**, while the expert matvecs themselves are a roughly constant **6.5 ms a token**. A miss copies
**3.77 MB on average** - 91.7 MB over 24.35 misses, and 177.1 MB over 47.13, the same figure twice - in 2.98 ms, i.e.
**about 1.26 GB/s**; 4.34 MB is the largest slice (the gate/up side), not the average. The staging arena is
host-visible, so these are host-to-device copies; the host memcpy into the arena runs at about 5.2 GB/s. The router
readback is not significant (0.00 s), and the whole host tail (logits download, sampling, print) is 5-6% of a token.

The batched prompt shows the same shape. A 312-token prompt at `--prompt-batch 256` took **37.25 s (8.38 tokens/s)**:
per prompt token front 7.4 ms, attention 0.8, ffn 12.7, router 0.0, host staging 30.4, expert submissions 67.7, tail
0.2, head 0.1 - 82% of the wall in the expert staging and its submissions, and the blocked attention only 0.8 ms. At
`--prompt-batch 32` the same prompt took 94.56 s (3.30 tokens/s): staging 83.3 and experts 193.1 ms a token (91%),
attention 3.7. With `--kv fp16` the 128-token decode took 152 ms a token (gather 27.2, experts 75.6), the freed KV
going to the expert cache. One measured consequence of the frozen-cache rule: a batched prompt leaves the cache as it
found it (0.9% hits), so the first decode tokens after it refill it - 741 ms a token over 7 forwards (staging 193,
experts 437) against 161 ms once warm.

**What the numbers say.** Queue latency is not the problem (64 µs a submission, 3.9 ms a token). The problem is the
expert staging: **57 to 88% of a token** is per-miss host memcpy and host-to-device copies, 3.8 ms a missing expert,
while the expert compute is 6.5 ms and the whole host tail is 5-6%. W3's option 2 - speculative prefetch into two
staging arenas - attacks that directly; option 1 (overlap the host tail) is a small, safe 5-6%, and option 3 (a second
queue) is the mechanism that would carry option 2's copies, not a replacement for it. **Step 2 built option 2 and
measured it: the prefetch does not pay on this model and cache. The measurement and the reason are below.**

### The prefetch overlap, measured (W3, step 2)

`--prefetch-experts N` (0 = off, the default) gathers the N experts the next layer is most likely to need into the
second of two host-visible staging arenas, while the current layer's expert sequence runs on the card. The sequence is
submitted with `sequence_end_async`, the host gathers, and `sequence_wait` ends it; the values the graph computes do
not depend on the prefetch. A pick the prediction got wrong is simply gathered as before; the prefetch never calls
`plan()`, never writes a cache slot and never moves an LRU entry - the eviction rule is unchanged.

The prediction is the reference's `plan_ahead` idea (engine/src/poly/engine.cpp:2977-2987): rank the layer's
**non-resident** experts by how often the router has picked them so far and take the top N. The doc's alternative -
the previous token's picks - is not a predictor here, and the run measures why: **30,624 of 30,624 previous-token picks
were still resident** when the prefetch ran (the LRU had just used them). A predictor can only help with a miss, and
the previous token's picks are the hits.

The frequency ranking has a rankable list, but it covers only about a third of the misses. The measured N=3 row
prefetched 9,704 experts over 3,828 layer-visits, **2.53 a visit**, which already rules out a 1.7-member list: 1.7 was
the N=2 *take*, `min(2, list)` averaged, not the list. A replay of the run's dumped router picks through the same LRU (a
replay estimate, close rather than exact: its 2,999 misses against the run's 3,239) puts the average rankable list at
**about 17.5 experts a layer-visit**, non-empty in 86% of visits, with **957 (32%) of its misses rankable and 2,042
(68%) first-time**; its frequency rank served 2.6/4.7/7.3% of the misses at N=1/2/3, and the run itself measured
2.4/4.4/6.7% (77/142/218 used). That is little better than picking from the same list at random. The structural limit
is stronger than the ranking's accuracy: the prefetch removes a miss's **host staging** (about 1.3 ms), never its
**~2.98 ms copy to the card**, so even a perfect predictor is bounded by the ~33 ms/token of staging at N=0, while the
prefetch itself cost 30-57 ms/token at N=1/2. The table is that decode, with the same picks and the same cache in every
row (28,681 hits, 3,239 misses, 89.9%), on the RX 580, 2026-11-30:

| Prefetch N | Prefetched | Used | Wall | Per token | Host staging | Expert submission | Of which prefetch |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 0 | 0 | 20.81 s | 164 ms | 4.21 s | 10.08 s | 0 |
| 1 | 3,285 | 77 | 21.15 s | 167 ms | 3.68 s | 11.01 s | 3.87 s |
| 2 | 6,516 | 142 | 23.61 s | 186 ms | 3.73 s | 13.38 s | 7.22 s |
| 3 | 9,704 | 218 | 24.18 s | 190 ms | 3.77 s | 13.48 s | 7.21 s |

The host staging fell by only 0.5 s at N=2 while the prefetch added 7.2 s of host work, and the expert phase grew by
3.3 s: about half the prefetch did not hide under the GPU, and the fall in staging did not pay for it. The prefetched
experts (51 and 193 MB a token at N=2) are written to the host arena and never copied to the card unless they are used,
so the extra traffic is host memory, not PCIe; the measured cost is the 2.8 s the wall grew at N=2 (3.4 s at N=3).
No N is faster than off. The 32-token sampled pairs are too noisy to add evidence: at `--temp 0.8`, one
default-seed pair moved 177 → 201 ms/token at N=2 (28 of 445 prefetched experts used, 6.3%, 1.6% of the 1,795 misses;
staging 39.7 → 60.0 ms) and a second seed moved 228 → 222 ms/token (12 of 942 used, 1.3%, 0.6% of the 1,853 misses;
staging 68.1 → 48.8 ms) - the same picks and cache in each pair, and staging moving both ways, so the sample cannot
separate the prefetch's cost from the card's run-to-run variance. The 128-token greedy table is the reliable
comparison, and its direction is consistent: 1, 2 and 3 are all slower than off.

**Why the copies cannot be overlapped instead.** The card does expose a second compute/transfer family (four queues,
measured with `vulkaninfo`), so option 3 is possible. But a layer's copies depend on that layer's own router, and the
only GPU work they could run beside is that layer's share of the expert matvecs - about 0.2 ms of the 6.5 ms a token;
a 2.98 ms copy cannot hide behind it. Overlapping the next layer's copies needs the next layer's picks, which is the
same prediction that just measured 2%. Without a higher hit rate the copies stay on the critical path whatever queue
carries them. The lever is the miss rate and the bytes a miss moves (a larger or better-used
cache, a smaller expert format), not overlap. Option 1's host tail is mostly the logits download, which the sampler
needs, so its ceiling is small too.

**The arena invariant (two arenas).** With the flag off, the original invariant is unchanged: one arena, refilled
only after the sequence that read it ended and its fence was waited. With the flag on there are two: layer L's expert
sequence reads arena `L % 2`, submitted asynchronously; the host fills the other arena for layer L+1 during that
submission; `sequence_wait` before the next layer's work ends the read. The other arena's previous reader was layer
L-1's sequence, which was waited before layer L's stage, so a refill never races a copy still reading that arena. The
arenas are HOST_COHERENT, so the writes need no flush and are visible at the next submit. A wrong prediction is
discarded; the right expert is gathered on the spot.

**What was checked.** With the flag off, golden text is 4/4 and every buffer and dispatch is the old path; the same
four cases are 4/4 with `--prefetch-experts 2`. With it on, the 128-token greedy ids and text, a 300-token greedy
run's ids and text, a 32-token sampled run's ids and a 312-token batched prompt's ids were identical to the flag-off
runs (the batch path does not prefetch). `ctest` (15/15) and the batch test pass with the model, and
`tests/gemma4_transfer_test.cpp` now covers `sequence_end_async`/`sequence_wait`
(a copy with host work in between, plus the two misuse guards). `--stats` prints the phase table with the prefetch as a
sub-line of the expert phase, and a prefetch line with its use rate. The validation layer is not installed on this
machine, so `STRATA_VK_VALIDATE=1` finds nothing to enable and prints nothing; that check is unrun, not passed.

**Limits.** Everything was measured with the default host expert preload (`--expert-ram on`) and one session on the
shared card; the 128-token decode's run-to-run spread is 2.6%, and the k=2 difference is 13%, well outside it. The
sampled pair is 32 tokens. The prefetch was not tested with `--expert-ram off`, where each gather would read the file
ahead of time instead of host memory. No second queue was added, so option 3 is reasoned from the queue families and
the per-layer dependency, not measured.

### The CPU-miss expert tier

`--cpu-experts` is an opt-in answer to the miss cost W3 measured. The device cache stays, but it is **frozen**: each
layer's resident set is filled once at load from the host preload (the first `slots` experts, or the most used ones
when `--expert-profile` names a profile) and never changes. A pick that is resident is the all-GPU path's matvec in
its slot. A pick that is not is computed on the CPU from `--expert-ram`'s host copy - gate/up, tanh-GELU and down in
the GGUF's own block formats (Q4_K, Q8_0, Q5_0, Q6_K and F32) - and is never gathered, copied, promoted or evicted.
The host-preload/device-buffer invariant is the reason it is read-only: a CPU miss reads `Mat::row_ptr` (host RAM)
and never a device buffer, the staging arena or the file; a null host pointer is a loader bug and throws instead of
reading somewhere else.

A layer with misses runs two submissions: the resident experts' matvecs are submitted with `sequence_end_async`, the
host computes the misses on a bounded `std::thread` pool while that runs, `sequence_wait` ends the read, and a second
submission copies the misses' 11 KiB outputs (never their weights) into `ey` and runs `moe_sum` over all eight picks
in the router's order. A layer whose picks are all resident keeps the one submission and the all-GPU dispatches. The
only PCIe traffic the tier adds is the load-time resident fill (5.2 GiB here, 7.5 s) and those small outputs.

`--expert-profile FILE` chooses the resident set. The format is the reference engine's "layer expert count" lines
(`engine/src/poly/engine.cpp:527-535`); any all-GPU run writes one with `--dump-expert-use FILE`. Without a profile
each layer keeps experts 0..slots-1, which is deterministic but not hot: over a 128-token decode it left **35.5%** of
the picks resident. The same run's profile left **95.0%**, and a profile from a different prompt left **68.3%**.

Measured on the RX 580, 2026-12-01, one session on the shared card; the 128-token greedy prompt is "The capital of
France is", `--temp 0 --ignore-eos`, and the ids are the gate:

| Configuration | Resident | Wall | Per position | Generated |
| --- | ---: | ---: | ---: | ---: |
| all-GPU, warm cache | 89.9% | 20.38-23.35 s | 160-184 ms | 6.28-5.48 tok/s |
| CPU, first-slots set | 35.5% | 23.25 s | 183 ms | 5.46 tok/s |
| CPU, profile from another prompt | 68.3% | 17.71 s | 139 ms | 7.23 tok/s |
| CPU, profile from the same prompt | 95.0% | 10.98-11.92 s | 86-94 ms | 11.56-10.66 tok/s |
| CPU, same profile, `--expert-vram-mib 4700` | 92.4% | 11.40 s | 90 ms | 11.22 tok/s |

The same-prompt profile is an upper bound rather than a fair predictor; the cross-prompt profile (7.23 tok/s) is the
honest figure. The 64-token sampled decode (`--temp 0.8 --top-k 40 --top-p 0.95 --seed 1234`) went from 221 ms/position
(4.59 tok/s) all-GPU to 110 ms (9.22 tok/s) with the same-prompt profile, 82.8% resident. The cold prompt is where the
tier helps most: its 6 tokens took 0.69-0.77 s (7.8-8.7 tok/s) against 4.47-5.08 s (1.2-1.3 tok/s) all-GPU, because
every first prompt token is a copy in the all-GPU path and a CPU product here. The phase table of the 95%-resident
decode is layer 33.7 ms, gather 2.2, experts 40.9 (of which CPU products 18.8, overlapped), head 7.2 and logits
download 8.7 ms.

#### The batched prompt

In a batched prompt (`--prompt-batch` on), `--cpu-experts` uses the grouped MoE's compact rows (`MoeRows`): the
resident experts run through the existing grouped GEMMs in their cache slots, and each missing expert's compact rows
are computed on the CPU from the host preload. The host reads back the batch's `xn2b` rows once a layer (n * n_embd
floats, 2.9 MB at 256 rows), gathers them into the compact order with the same `tok` table the GPU gather uses, and
writes the misses' compact outputs into the free staging arena. The resident submission is started with
`sequence_end_async`; the CPU products run while it is in flight; after `sequence_wait` the misses' outputs are
copied into `yc`, and the existing `scatter_rows` + `moe_sum_rows` put every token's experts back in top-k order. A
call below the batch threshold, or a layer without a device cache, uses the per-token form on the same host copy.
The CPU product reads an expert's weight row once for up to four compact rows (`cpu_expert_dot_row`), which is what
makes the 1,000-token prompt pay.

The 1,022-token prompt (the same sentence twelve times), `--temp 0 --ignore-eos`, `-n 8`, measured on the RX 580,
2026-12-02:

| Configuration | Resident | Wall | tok/s | Expert bytes over PCIe |
| --- | ---: | ---: | ---: | ---: |
| all-GPU, batch 256 | 0.3% | 76.07 s | 13.44 | 35.1 GB gathered + copied |
| CPU, batch 256, profile from another prompt | 76.3% | 67.48 s | 15.14 | 0 |
| CPU, batch 256, profile from the same prompt | 94.4% | 43.69 s | 23.39 | 0 |
| all-GPU, batch 32 | 2.7% | 240.30 s | 4.25 | 170.9 GB gathered + copied |
| CPU, batch 32, profile from another prompt | 77.8% | 90.69 s | 11.27 | 0 |
| CPU, batch 32, profile from the same prompt | 94.9% | 60.57 s | 16.87 | 0 |

The same-prompt profile is an upper bound; the cross-prompt figure is the fair one. The all-GPU column is this
session's run (the handover's 11.51 tok/s at batch 256 and 3.37 at 32 used a 1,019-token prompt). The CPU path's PCIe
traffic is the misses' input and output rows, never their weights: batch 256 with the same-prompt profile read back
326.1 MB of batch input and uploaded 149.7 MB of compact outputs over the whole prompt, against 35.1 GB of expert
gathers and copies all-GPU. Batch 32 read 289.3 MB and uploaded 136.3 MB, against 170.9 GB. `gathered_bytes` and
`arena_fills` stay 0 in this mode, and the cache has 0 evictions: the resident set is the one loaded at startup.

#### The CPU thread count

`--cpu-threads 0`, the default, uses the hardware's count (this box reports 40 workers on 20 logical CPUs). The
128-token greedy and 64-token sampled decodes with a profile from a different prompt (69.9% resident) measured:

| Threads | Greedy 128 | Sampled 64 | CPU products, greedy |
| ---: | ---: | ---: | ---: |
| 8 | 5.60 tok/s | 5.23 tok/s | 106.4 ms/position |
| 16 | 6.84 | 6.74 | 78.2 |
| 20 | 7.34 | 7.48 | 69.3 |
| 32 | 7.40 | 7.52 | 65.3 |
| 40 (default 0) | 7.30 | 7.05 | 66.7 |

32 threads measured best and 20 was within 1% on greedy, but the default stays 0: the hardware count is within 1.4%
on greedy and 6.6% on sampled, and a fixed 32 would be wrong on a machine with fewer CPUs. `--cpu-threads 32` is the
recommended value on this box when the prompt is CPU-heavy.

#### The adaptive post-prompt hot set (workstream A)

`--cpu-adaptive` (opt-in, needs `--cpu-experts`) collects the prompt's own per-layer router picks while the prompt is
prefilled, then - after the prompt's last forward and before the first decode token - ranks each layer's counts, takes
the cache's `slots` top experts, and replaces the resident set. It does not evict a pick during the prompt, does not
race a prompt sequence, and does not run a second prefill. `--expert-profile`, if also given, fills the cache at load
so the prompt runs with the same set as the static path; the adaptive set replaces it for decode (the adaptive set
wins). The runner calls `begin_adaptive_prompt()` before the prompt and `preload_prompt_hot_set()` after it; the
preload is measured in `Stats::Phases::adaptive` and is inside the decode wall, so the reported decode rate is the net
rate. The model's own test forces layer 1 to experts 100..107 and layer 2 to expert 5 for a 32-token prompt, then
checks that the adaptive set placed them and that the four generated ids still match the serial path.

The measured net on the RX 580, 2026-12-02 (all-GPU baseline this session; static cross-prompt is the fair profile;
adaptive is the prompt's own picks):

| Workload | All-GPU | Static cross-prompt | Adaptive preload | Adaptive decode, net | Net tok/s | Steady tok/s | Decode resident |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 6-token prompt, 128 greedy | 171 ms | 17.54 s (7.30) | 6.25 s, 5.28 GB | 28.42 s | 4.50 | 5.73 | 41.1% |
| 6-token prompt, 64 sampled | 222 ms (4.57) | 8.56 s (7.05) | 6.96 s, 5.28 GB | 17.18 s | 3.72 | 6.16 | 46.4% |
| 1,022-token prompt, batch 256, 128 greedy | - | 30.92 s (4.14) | 8.18 s, 4.98 GB | 37.46 s | 3.42 | 4.34 | 86.1% |
| 1,022-token prompt, batch 256, 512 greedy | - | 128.17 s (3.99) | 9.20 s, 4.98 GB | 126.51 s | 4.05 | 4.36 | 86.9% |

The adaptive set does not pay at 64 or 128 tokens. After a 6-token prompt the prompt's 48 picks are too sparse: the
decode is only 41-46% resident, worse than the static cross-prompt profile's 69.9%, so the steady rate is also worse
and the preload cannot be recovered. After a 1,022-token prompt the set is good (86-87% of the decode's picks) and the
steady decode improves by about 5-9% (CPU products 43.9-50.2 ms against 66-70 ms), but the 8.2-9.2 s preload makes the
128-token net worse; the 512-token net was about break-even to 1.3% better, and the break-even is roughly 300-500
tokens. The preload moves 4.98-5.28 GB at 0.54-0.84 GB/s (the host gather plus the per-copy barrier), slower than the
short 1.46 GB/s copy estimate. The `10.66-11.56 tok/s` same-prompt figure in the earlier table was an oracle profile
built from the full 128-token **decode** run, including the generated tokens; a prompt-only set cannot contain the
continuation's experts. The flag stays off by default; it is useful only when a long prompt is followed by a
generation of several hundred tokens. `tools/cpu_experts_check.py --adaptive` adds the two adaptive decoder arms (128
greedy, 64 sampled) to the parity check; the CTest passes `--adaptive`. The model test forces the 32-token prompt's layer 1 to experts 100..107 and
layer 2 to expert 5, checks the adaptive set placed them, and the four ids match the serial path; the adaptive 128
greedy and 64 sampled ids match the all-GPU path; the default text goldens remain 4/4. The adaptive process held
**7,842,267,136 bytes (7.30 GiB)** with the automatic budget and adds no device buffer.


#### The AVX-512 CPU expert kernel (workstream B)

The Q4_K/Q8_0/Q5_0/Q6_K/F32 products have an AVX-512 kernel beside the scalar one.  One weight row is dequantized
once into a 32- or 256-float block, then up to four activation rows are accumulated in 16 float lanes each.  The
public `cpu_expert_dot`, `cpu_expert_dot4` and `cpu_expert_dot_row` dispatch on
`__builtin_cpu_supports("avx512f"/"avx512bw"/"avx512vl"/"fma")`; the scalar functions stay exported and are the
fallback on every other CPU.  The target attribute means no `-march=native` is needed and the binary runs on a CPU
without AVX-512; no AVX2-specific kernel was added, so an AVX2-only CPU uses the scalar fallback.  The SIMD lane order
is not the scalar order: the dot-level comparison is within **2e-5** relative (no dot exceeded it), the full synthetic
F32 expert within **2.75e-4 / 2478 ulp** (tolerance 3e-4; the 128-term down sum amplifies the per-dot difference), and
the real Q4_K/Q8_0 slices within **7.6e-7 / 1.0e-6** of the double reference.

Microbenchmark on the Xeon Silver 4210 (`strata_vulkan_expert_cpu_test --bench`, synthetic blocks at the model's k):

| Shape | Scalar | AVX-512 | Speedup |
| --- | ---: | ---: | ---: |
| Q4_K gate/up, 4 weight rows (serial dot4) | 15,584 ns (3,896 ns/row) | 14,402 ns (3,600 ns/row) | 0.66-1.08x (run-dependent; no real gain) |
| Q4_K gate/up, 1 weight row x 4 compact rows (batch) | 8,223 ns (2,056 ns/row) | 4,412 ns (1,103 ns/row) | 1.86x |
| Q8_0 down, 4 weight rows (serial dot4) | 3,650 ns (913 ns/row) | 2,136 ns (534 ns/row) | 1.71x |
| Q8_0 down, 1 weight row x 4 compact rows (batch) | 1,776 ns (444 ns/row) | 639 ns (160 ns/row) | 2.78x |

The 1,022-token prompt (same prompt and profiles as the CPU-tier table):

| Configuration | Scalar | AVX-512 | CPU product |
| --- | ---: | ---: | ---: |
| batch 256, same-prompt profile | 43.69 s (23.39 tok/s) | 43.21 s (23.65) | 8.84 -> 6.34 s |
| batch 256, cross-prompt profile | 67.48 s (15.14) | 58.65 s (17.43) | 39.64 -> 31.92 s |
| batch 32, same-prompt profile | 60.57 s (16.87) | 54.23 s (18.85) | 25.71 -> 18.93 s |
| batch 32, cross-prompt profile | 90.69 s (11.27) | 76.11 s (13.43) | 59.01 -> 42.88 s |

At `--cpu-threads 32` the prompt measured 23.77/17.45 tok/s at batch 256 (same/cross profiles) and 19.04/13.61 at
batch 32, with CPU products 6.25/32.01 s and 18.37/43.05 s: 0.2-1.4% faster than the 40-thread default.  The 128
greedy decode sweep is 8/16/20/32/40 = 5.05/6.70/7.23/7.98/7.83 tok/s (CPU products 124.5/81.9/71.5/57.4/58.4 ms);
32 remains the measured best.  The decode: 128 greedy 7.40 -> 7.98 tok/s at 32 threads (7.30 -> 7.83 at 40); 64 sampled 7.52 -> 7.43 at 32 (within run variance;
CPU products 74.9 -> 69.7 ms) and 7.05 -> 7.35 at 40; the decode CPU products fall from 65.3/66.7 to 57.4/58.4 ms.  The gain is modest where the scalar dequantizer still dominates (the serial Q4_K dot4 shape measured 0.66-1.08x across
two runs, i.e. no real gain) and where the CPU product is hidden by the resident GPU submission (the batch-256
same-prompt wall moves 1%);
the batch compact shape and the batch-32 wall gain 10-19%.  The full `ctest` with the model and the mmproj is
**27/27** (25 passed, 2 skipped), 1060.32 s (batch test 347 s, parity 514 s).  Remaining: an AVX2 kernel, a vectorized
Q4_K/Q6_K dequantizer, and the dense FFN/front.

#### MTP with the CPU-miss tier (workstream C)

`--cpu-experts` now runs with `--spec`: the target's verify rows, sequential (`forward`) or batched
(`verify_batch`), use the same CPU-miss tier; the draft's `step`, the accepted hidden/keep semantics, its 226 MiB
reservation and the enlarged ring are unchanged.  The sequential verify stops at the first mismatch, so it forwards
the same target rows as the plain decode; the batched verify writes all T rows, 11-12 more than the plain decode at
64/128 tokens.  The CPU-computed extra experts are cheap, but the result is a measured negative/marginal:

| Arm (Xeon 4210 + RX 580, 32 threads) | 64 tokens | 128 tokens | Acceptance | Verify | Draft | Cache |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| plain, no spec | 5.59 tok/s | 5.67 | - | - | - | 5368 MiB |
| spec sequential | 5.17 | 5.13 | 78.6% / 88.5% | 11.68 / 23.59 s | 0.70 / 1.34 s | 5140 MiB |
| plain, `--prompt-batch 32` | 5.31 | 4.98 | - | - | - | 5297 MiB |
| spec batched | 4.86 | 5.19 | 78.6% / 88.5% | 12.66 / 23.49 s | 0.51 / 1.18 s | 5071 MiB |

The sequential arm is 8-9% slower: the draft's 226 MiB shrinks the resident set (5140 vs 5368 MiB, +36 CPU misses a
position), the draft steps add 0.70/1.34 s, and the verify forwards the same rows as plain.  The batched arm is 8.5%
slower at 64 and 4.2% faster at 128 than the plain `--prompt-batch` arm (the batch graph's per-row dense/attention work
is lower), but still slower than the plain serial decode.  The 32-token seed run is plain 6.39 vs sequential 5.36
(62.5%).  The W4 all-GPU baselines remain 2.57 spec vs 2.55 plain sequential and 15-21% slower batched; llama.cpp's
20.38 tok/s includes 68% accepted drafts.  Spec+CPU stays opt-in and is not claimed as a win.

Phase table, 128 tokens: sequential spec 196 ms/position vs plain 176 ms (layer 37.8 vs 37.2, gather 8.4 vs 8.3,
experts 122.0 vs 116.8, CPU products 113.6 vs 108.4 ms, head 7.8 vs 7.9, logits 8.8 vs 6.5, plus the draft 1.34 s).
Batched 128: 139 positions at 176 ms (front 7.5, attention 7.6, ffn 13.7, gather 4.6, experts 119.9, CPU 112.9,
head 5.7); the plain prompt-batch was 202 ms/position.  The draft + CPU-miss auto process held **7,845,388,288 bytes
(7.31 GiB)**; the explicit 4000 MiB budget is 2058 + 4000 + 226 MiB (about 6.1 GiB), under the 7.5 GB ceiling.

**The W4 matrix with the CPU tier** (explicit `--expert-vram-mib 4000`, so plain and spec share the resident set):
the 64-token oracle (100% accepted) and corrupt 0/1/2 (0.0/31.6/56.5%) all have the plain decode's ids and text; the
32-token `--window-hashes` traces match row for row (**31 rows, 0** logits/hidden/ring hash differences) for the oracle
and all three corrupt arms.  The 1,107-token prompt at `--prompt-batch 32`: the oracle ring matches the plain ids and
`--spec-no-ring` differs; `-n 3` and `--ctx 20` truncation match; the CPU stop check passes (44 rows, stop 106 at 44,
ids 224 bytes); two oracle 32 runs are identical; the 128 and 300-token frozen runs match plain.  The new
`strata_vulkan_spec_stop_check_cpu` runs the stop arm with `--cpu-experts`.  The full `ctest` with model+mmproj+draft
is **28/28, 0 failed**, 1360.05 s; the draft test 136 s, the all-GPU stop check 91 s and the CPU stop check 82 s.

The tier adds no expert VRAM. The serial decode's automatic-budget process held **7,842,304,000 bytes (7.30 GiB)**
and its `--expert-vram-mib 4700` run **7,074,058,240 bytes (6.59 GiB)**. The batched prompt's automatic-budget process
held **7,839,371,264 bytes (7.30 GiB)**: its own buffers are in the model's total (2,333 MiB at batch 256) and the CPU
tier adds no device buffer, reusing the staging arena for the misses' outputs. The batch 256 run at
`--expert-vram-mib 4700` held **7,365,644,288 bytes (6.86 GiB)**, under the 7.5 GB ceiling, and still ran at 23.46
tok/s. The adaptive run held **7,842,267,136 bytes (7.30 GiB)** with the automatic budget; it adds no device buffer
(the same cache slots, the staging arena and model buffers). Load is 21-24 s instead of 16-17 s: the 5.2 GiB resident fill.

**What was checked.** The CPU decoders are compared with independent double decodes of the GGUF block formulas, the
dispatched SIMD products against the scalar products within the stated relative/ulp tolerance (2e-5 for a dot, 3e-4
for the full expert), and with `STRATA_VK_MODEL` the same checks run on real
expert slices (Q4_K gate/up and Q8_0 down, experts 0 and 127), worst relative error **2.4e-6** and **3.9e-6**. The
resident-set ranking has its own host test. The token ids are identical to the all-GPU path on a 128-token greedy
decode and a 64-token sampled decode, with the first-slots set and with a profile (the ids diverged while a profile
preload bug copied the wrong expert; that was caught by this test and fixed). The four golden texts are 4/4 with
`--cpu-experts` and a profile, and the default all-GPU path is still 4/4. The batched prompt's ids were identical to
the serial path for the batch test's 1, 31, 32, 33, 64 and 200-token prompts, and to the all-GPU batch path for the
1,022-token prompt at batch 256 and 32. `ctest` with the model and the mmproj is **27/27** (25 passed, 2 draft/spec
tests skipped), 1060.32 s: the batch test 347 s (including its CPU-batch and adaptive models) and
`tools/cpu_experts_check.py` (128 greedy, 64 sampled, their adaptive variants, and the 1,022-token batch 256 prompt,
writing and using a profile) 514 s. With the draft set, the same suite is **28/28** (all run), 1360.05 s, adding the
draft test 136 s and the two stop checks 91/82 s; the earlier P3 flag fix re-ran the parity test with the explicit
`--adaptive` invocation (613.92 s) before the SIMD change. The adaptive preload's forced-pick placement and
the adaptive 128/64 ids are in those tests.

**Limits.** The tier runs serial decode and a batched prompt's grouped MoE; a call below the batch threshold or a
layer without a device cache uses the per-token form. `--prefetch-experts` is refused rather than run through an
all-GPU assumption; `--spec` runs with the CPU tier (below). The resident set is static during decode except for the optional post-prompt adaptive
preload; there is no evolving set inside a long generation and no two-pass prompt hot set. The static cross-prompt
profile is the fair figure; the earlier same-prompt profile included the decode's own generated tokens and is an
oracle, while `--cpu-adaptive` uses only the prompt's picks and does not pay at 64/128 tokens (above). CPU float arithmetic differs from the shaders, so a near-tie can flip; the tested prompts
matched, but that is measured, not guaranteed (the project's golden rule is the generated text/ids). The default
pool is the hardware's 40 threads; 32 measured best, and no NUMA placement or wider SIMD kernel was added. The
batched CPU product reads an expert's weights once for four compact rows; a single row still uses the one-row
kernel. llama.cpp's CPU prefill and decode (60.14/20.38 tok/s in the handover) remain far ahead: this closes part of
the Vulkan port's miss cost, not that gap.

### The golden rule: byte-exact text, not per-logit parity

The acceptance test is the generated **text**, byte for byte, against a llama.cpp configuration that is stable under
`-ub 1` and fp32 KV. It is not "every logit within x".

The reason is measured. Expert selection on this model is chaotically sensitive: the router is near-uniform (the top
probability is 0.03 to 0.36), the margin between the eighth and ninth expert is often 3-6% and at some layers
4.1e-4, and llama.cpp's own configurations select different experts in **1 to 12 of the 30 layers**. A single late
layer change is enough to move a position's logits: forcing layer 29 slot 5 from our expert 99 to llama.cpp's 14 at
position 9 moved the soft-capped logit of id 100 by **-3.4496** (20.7171 to 17.2675, llama.cpp 17.3047) while the
greedy text stayed the same. Ours is also the more accurate arithmetic here: fp32 KV and fp32 activations where
llama.cpp uses fp16 KV and Q8_1 activation quantisation, so a per-logit gate would measure which of two valid
orderings of the sums a vendor's driver chose.

`--write-golden` therefore runs each prompt under `-ub 1` and under `-ctk f32 -ctv f32` as well, and refuses to
write a case whose llama.cpp text changes under either. `-fa` is not part of the gate: llama.cpp's CPU
flash-attention path changes its own greedy text on almost every prompt. The command that produced the stored files:

```sh
llama-completion --jinja -no-cnv -m "$STRATA_VK_MODEL" -p "The capital of France is" -n 16 \
    --samplers temperature --temp 0 --ignore-eos --repeat-penalty 1.0 \
    -t 16 -c 2048 -ngl 0 --no-warmup --no-display-prompt --simple-io --color off
```

`-no-cnv` is load-bearing: without it the completion tool applies the model's chat template. `--jinja` is needed
because the file has a custom template. llama-completion ends its output with two newlines whatever the model wrote,
and `--write-golden` drops exactly those two bytes.

The stored cases are `capital` (`The capital of France is`), `unicode` (`Über den Wolken:\ngrenzenlos`), `code`
(`def fib(n):`) and `eog_ban` (a prompt whose largest raw logit is an end-of-generation token, so it checks the
`--ignore-eos` logit ban). All four match the port's output byte for byte.

### Chat mode (W5)

Raw completion is the default and is unchanged. `--chat` formats the prompt the way this file's
`tokenizer.chat_template` does, so the instruct model answers instead of continuing raw text; `--interactive` keeps the
KV cache and appends each next turn with the template's own markers. The file's template is 16,934 bytes of Jinja
(gates for tools, content parts and reasoning); this port implements its **text turns only** and proves them byte for
byte against llama.cpp. Tools, images, audio, video and `reasoning_content` are out of scope and are not silently
approximated.

**The format, derived from the template and verified against llama.cpp.** The GGUF's `tokenizer.chat_template` is
byte-identical to the `chat_template.jinja` beside the model. For system "You are a helpful assistant." and user
"What is the capital of France?", with thinking on (llama.cpp's default, `common/chat.h:297`):

```
<|turn>system
<|think|>
You are a helpful assistant.<turn|>
<|turn>user
What is the capital of France?<turn|>
<|turn>model
```

Whether a system message exists is explicit in the formatter (`has_system`): `--system TEXT`, including
`--system ""`, is a system message; omitting the flag is none. The template opens the system block when a message
exists **or** `enable_thinking` is on, so a no-system conversation and an explicitly empty system message render the
same with thinking on, and differ with it off: the empty message still emits `<|turn>system\n<turn|>\n` (reference:
the 89-byte `chat_nothink_empty_system`). Each turn is `<|turn>user\n` + trimmed text + `<turn|>\n` (or
`<|turn>model\n` for an assistant turn), and the generation prompt is `<|turn>model\n`, plus
`<|channel>thought\n<channel|>` when thinking is off:

```
<|turn>system
You are a helpful assistant.<turn|>
<|turn>user
What is the capital of France?<turn|>
<|turn>model
<|channel>thought
<channel|>
```

The rendered string has no leading `<bos>`: the template emits `bos_token`, but llama.cpp strips it and adds BOS as a
special token itself (`common/chat.cpp:1220-1223`); `Gemma4Tokenizer::encode(text, true)` does the same. The content
is trimmed to **ASCII whitespace**, which is what llama.cpp's minja trim does: a leading or trailing NBSP (U+00A0),
em space (U+2003) or ideographic space (U+3000) is kept (probed through `/apply-template`), while space, `\t`, `\n`,
`\v`, `\f` and `\r` are stripped. Python's `str.strip()` would remove the non-ASCII ones, so it is not the reference.
An assistant text has its `<|channel>...<channel|>` spans removed first (the template's `strip_thinking`).

The reference strings are nine files in `tests/golden/chat_*.txt`: system+user, multi-turn, a no-system conversation,
an explicitly empty system message, unicode, a conversation full of the special markers (including an assistant
thinking span that the template strips), and the thinking-off variants. They were produced by llama.cpp's own
renderer, not by this code:

```sh
llama-server -m "$STRATA_VK_MODEL" --host 127.0.0.1 --port 8099 -c 512 -ngl 0 --no-warmup
python3 engine/vulkan/tools/chat_golden.py --url http://127.0.0.1:8099 --model "$STRATA_VK_MODEL" \
    --llama-tokenize /mnt/4TB/AI/llama.cpp/build/bin/llama-tokenize
```

The script POSTs each case to `/apply-template` (the template through llama.cpp's minja) and writes the rendered
string; it then writes `tests/golden/chat_ids.txt` from `llama-tokenize` for the same bytes. The ids are BOS 2,
`<|think|>` 98, `<|turn>` 105, `<turn|>` 106, `<|tool_response>` 50; for all nine strings this port's
`Gemma4Tokenizer` produces exactly llama-tokenize's ids and `decode(encode(text))` round-trips.

**The CLI.** `--chat` formats `--prompt` (or `--prompt-file`) as one user turn with `--system TEXT` and generates one
response; giving `--system` at all, even `--system ""`, marks a system message, while omitting it means none. `--no-think` sets the template's thinking flag off (the default is on, matching llama.cpp).
`--interactive` reads user turns from stdin, keeps the KV cache, and appends `<turn|>\n<|turn>user\n...<turn|>\n` plus
the next generation prompt rather than re-sending the conversation; `exit` or `quit` ends it. Chat mode stops on the
real end-of-turn ids (106 `<turn|>`, 50 `<|tool_response>`) with its own check, separately from the EOS stop.
`--ignore-eos` keeps its exact old meaning, the logit ban (and therefore also bans those two ids; the runner says so at
startup), so the golden harness's raw path is untouched. `--system` and `--no-think` are refused without `--chat` or
`--interactive`, and `--chat` refuses `--tokens` (it needs text to format). The default raw path is byte-identical: the
four golden cases are still 4/4.

**A measured chat generation** (RX 580, 2026-11-30; `--temp 0`, so the answer is deterministic):

```sh
./build-vulkan/strata_vulkan_gemma4_run --model "$STRATA_VK_MODEL" --chat \
    --system "You are a helpful assistant." --prompt "What is the capital of France?" \
    --no-think -n 40 --temp 0
```

```
The capital of France is **Paris**.
```

The formatted prompt is 31 tokens (the `chat_nothink_system_user` string's ids, in `chat_ids.txt`), the response 8,
and the runner stopped when the model sampled 106 `<turn|>`, not at the token limit. With thinking on (the default) the same prompt emits the thought channel instead;
`--no-think` is the short-answer mode.

**Interactive multi-turn and the ctx policy** (refuse, never truncate or overflow). A 512-row session:

```sh
printf 'What is the capital of France?\nWhat is 2+2?\n' | ./build-vulkan/strata_vulkan_gemma4_run \
    --model "$STRATA_VK_MODEL" --interactive --system "You are a helpful assistant." \
    --no-think -n 32 --temp 0 --ctx 512
```

```
The capital of France is **Paris**.
2 + 2 = 4
```

The measured positions on the stderr line: the first prompt 31 tokens, the first response 8 (39 of 512), the second
turn's append 21 (60), the second response 7 (67). It appends the markers, not a re-rendered conversation. With
`--ctx 40` the same session answers the first turn (39 of 40 used), then the second turn needs 21 and only 1 remains;
it prints

```
interactive: the next turn needs 21 tokens (its markers and generation prompt included), but only 1 of --ctx 40 remain; stopping before the k/v cache overflows. Start a new session or raise --ctx.
```

and stops, with the first answer printed and the cache never over the limit. The boundary rule is a pure function
(`next_turn_fits`: `pos + append <= ctx` in 64-bit arithmetic) and is host-tested at the exact edges. `--stats` in
interactive mode prints per-turn lines and a session summary instead of the W3 phase table (later turns' prefills are
part of the session wall, so the prompt/decode split would mislead); the phase table is unchanged for raw and one-shot
chat.

**Verification.** `tests/gemma4_chat_test.cpp` (host-only, in ctest) compares the formatter against all nine goldens
byte for byte, the generation-prompt-off shape, the interactive append, the consecutive-assistant continuation and the
minja trim, and the ctx rule; with `STRATA_VK_MODEL` set it also compares every string's ids with `chat_ids.txt`, checks
the four marker ids, and checks the decode round trip. The consecutive-assistant expected string is template-derived,
not a golden: llama-server refuses two or more trailing assistant messages (HTTP 400).
cmake: `strata_vulkan_gemma4_chat_test`. The raw golden check is 4/4 with the flag off, and `ctest` is 16/16 with the
model.

**Limits.** The formatter implements this file's text turns: no tools, tool calls, images, audio, video or
`reasoning_content`. The consecutive-assistant continuation is tested against a template-derived string, not
llama.cpp (which refuses two or more trailing assistant messages). With thinking on, the generated thought channel is
printed as text (the KV cache keeps it, which is what the next turn needs); the session's `--stats` summary is not the
phase table. A different file's chat template would need its own goldens; the formatter is deliberately not a Jinja
engine.

### The MTP draft head: Q4_0 and the assistant loader (W4a, part 1)

W4 is the speculative draft head. Its first correctness milestone, W4a, is too large for one reviewable pass, so it
is split: this part adds **Q4_0 and the gemma4-assistant draft loader**, and the next part adds **one draft step**
against an independent CPU implementation. No speculation loop, saved state, batched verify or speed claim is in this
part, and the target's default path is unchanged.

**Q4_0.** A Q4_0 block is 18 bytes for 32 values: an fp16 scale and 16 bytes of packed nibbles. Value j (j < 16) is
`d * (low nibble of qs[j] - 8)` and value j + 16 is `d * (high nibble - 8)`, from ggml's `dequantize_row_q4_0`. It is
not Q4_K (32 values in 18 bytes against 256 in 144, a half scale with no minimum, and a -8 offset). `matvec_q4_0.comp`
stages a row in shared memory and accumulates in fp32, as the Q8_0/Q5_0 kernels do; `kind_of` now accepts Q4_0 with
32-value blocks and 18 bytes a block; and the grouped-GEMM path **refuses** Q4_0 rather than silently reading its
blocks as F32 (the batched Q4_0 GEMM is W4b's work, not this part's).

The test's reference is a host dequantizer written from that formula, never the shader. On the RX 580, 2026-11-30:

| Case | k, rows | Worst absolute difference | Result |
| --- | --- | ---: | --- |
| d = +0.5 | 64, 2 | 1.19e-06 | PASS |
| d = -0.25 | 1024, 3 | 2.61e-06 | PASS |
| d = 65504 | 5632, 2 | 2.36 (values ~1e6; tolerance 810) | PASS |
| d = -65504 | 1024, 2 | 0.166 (tolerance 189) | PASS |
| d = 5.96e-8 (fp16 subnormal) | 1024, 2 | 4.12e-13 | PASS |
| d = 6.10e-5 (largest fp16 subnormal) | 1024, 2 | 4.31e-10 | PASS |
| d = 0 | 1024, 2 | 0 | PASS |
| real `blk.0.attn_q.weight` rows 0..3 | 1024, 4 | 1.68e-07 | PASS |
| real `nextn.pre_projection.weight` rows 0..1 | 5632, 2 | 1.22e-08 | PASS |
| real `token_embd.weight` rows 1000..1001 | 1024, 2 | 4.89e-08 | PASS |

The tolerance is `1e-5 * |want| + 1e-6 * sum|w*x|`; the large-scale rows keep a matching relative bound.

**The loader.** `src/gemma4_draft.{hpp,cpp}` reads and validates the 252 MB `mtp-gemma-4-26B-A4B-it.gguf`:
`general.architecture = gemma4-assistant`, 4 blocks, `embedding_length 1024` (A), `embedding_length_out 2816` (E),
`feed_forward_length 8192`, 16 heads, `head_count_kv [8,8,8,2]`, pattern `[swa,swa,swa,full]`, head dims 256/512,
RoPE dims 256/512, bases 1e4/1e6, eps 1e-6, window 1024, vocabulary 262144. The 49 tensors are checked by name, type,
shape and bytes: `rope_freqs`, `token_embd`, `output_norm`, `nextn.pre_projection` [5632,1024],
`nextn.post_projection` [1024,2816], and per block `attn_norm`, `attn_q`, `attn_q_norm`, `attn_output`,
`post_attention_norm`, `ffn_norm`, `ffn_gate`, `ffn_up`, `ffn_down`, `post_ffw_norm`, `layer_output_scale`. The file
must **not** have `attn_k`, `attn_v`, `attn_k_norm`, the MoE tensors or `output.weight`; the exact 49-name table is
what enforces that (an extra raises the count, a replacement misses an expected name). All projections and the token
table are Q4_0; the norms, rope factors and the four layer scales are F32.

The real file loads 45 device tensors plus the four `layer_output_scale` host scalars: **225.2 MB**, **0.47 s** with
the file in the page cache (**2.50 s** on the first, cold read). The loader's `draft_vocab` parameter (the runner's
`--draft-vocab N`, with `--draft-model PATH`) keeps the first N of the assistant's 262144 output rows for the proposal
matvec, but **the whole 144 MiB token table is still uploaded**: the loader has no row-slice upload yet, and the step
reads only `draft_rows()` rows. The refusal cases, from copies of the real tensor table, are the wrong architecture
(`gemma4`), 48 tensors after one removal, a wrong shape (`blk.1.ffn_down.weight` [512,1024]) and a wrong type
(`blk.3.attn_q.weight` F32); each names the tensor and the expected value. The loader test now also asserts the four
`layer_output_scale` values (0.296875, 0.515625, 0.53515625, 0.42578125) and the rope factors' 64 ones followed by
192 1e30 values.

The test is `strata_vulkan_gemma4_draft_test` (ctest; skips 77 without `STRATA_VK_DRAFT` or a device):

```sh
STRATA_VK_DRAFT=.../mtp-gemma-4-26B-A4B-it.gguf ./build-vulkan/strata_vulkan_gemma4_draft_test
```

**W4a-2a: the Q-only RoPE, the span/ring attention and the target accessor.** `q_rope.comp` is the Q half of
`qk_rope.comp` (per-head RMS with `attn_q_norm`, NEOX rotation at `pos` with the block's base and, for the full block,
the rope factors) and writes no K/V; the existing `qk_rope` shaders are unchanged. `attn_gemma4.comp` and its fp16 twin
gain a `ring` push separate from `window`: `window` is the span, `ring` the cache's row modulus, so the draft's SWA
read is a **1023-row span over the target's 1024-row cache** (the target's own serial calls pass `ring = cap`, which is
its old `pos % window`). The new `Gemma4DraftTarget` / `Gemma4Model::draft_target()` exposes the target's Q6_K token
table, the head's normalized hidden state for the last token and the last SWA/full layers' (`28`, `29`) K/V with
`n_kv`, `dim`, `cap`; it refuses a `--kv fp16` model with a clear message. The hidden state is the serial `hidden`
buffer; a `--prompt-batch` head writes its rows into `hiddenb`, so the batched head copies the call's last token row
into `hidden` inside its own sequence, and both graphs expose the same view. The runner's `--draft-model PATH` /
`--draft-vocab N` load and report the draft (W4a; the W4b section's `--spec` runs the loop); `--kv fp16` with a draft
is refused before loading.

**Memory warning (fixed by W4b).** The runner now loads the draft before the target and passes its device bytes as
`Gemma4Params::reserved_vram_bytes`, so the automatic expert budget is `device-local - model - 768 MiB reserve - the
draft` and a default-budget `--draft-model` run no longer fails when the draft allocates its 225 MB (measured: 5140
MiB cache with 2058 MiB model and the draft's 226 MiB on the 8 GiB card). An explicit `--expert-vram-mib` still fixes
the cache budget itself; the reservation is shown in the line but not subtracted from it.

The independent references, on the RX 580, 2026-11-30: the Q-only RoPE against a formula-based CPU implementation on
the real `attn_q_norm` and rope factors is within **4.8e-7** (SWA block 0) and **1.8e-6** (full block 3) at pos 5, and
within **1.4e-4 / 1.7e-4** of peak ~2.35 at **pos 1029**, which exercises the fp32 trig at a large position; the
attention with **span 1023, ring 1024 at pos 1029** (so the row set wraps the ring) against a CPU softmax is within
**2.3e-6**; and the target accessor after an 8-token forward reports the Q6_K table 262144x2816, a hidden state of
energy **25996.5** (`hidden[0..2] = 1.7026, -0.7684, -2.4567`), layer 28 with 8 kv heads, dim 256, cap 1024 and layer
29 with 2 kv heads, dim 512, cap 64 (the test's `--ctx 64`), and refuses the fp16 model. The same tokens through
`--prompt-batch 64` expose the same hidden: first three values identical and the largest difference **6.35e-5** of
peak 42.6, against a **1e-3** bound; a **33-token chunk** (the first full chunk above the 32-row threshold) writes its
last row and the accessor returns it, with the same first three values as the serial 33-token state and a largest
difference of **3.73e-5** of peak 43.5. The target's raw golden remains 4/4.

**W4a-2b: the composed one draft step.** `Gemma4Draft::step(target, token, pos)` composes the doc's pseudocode with the
target's committed state: the target's Q6_K embedding row times sqrt(2816) into `z[0..2816)`, the target's normalized
hidden into `z[2816..5632)`, `nextn.pre_projection` to 1024, then each of the four blocks (RMS + `attn_q`, the Q-only
norm/RoPE at `pos`, attention over the target's committed rows at `pos-1` — blocks 0-2 on target layer **28** with
SWA span **1023** over ring 1024, block 3 on target layer **29** with the full span `pos-1` — the output projection,
the two residual norms, the GeGLU FFN and the layer scale), then `output_norm`, the assistant table's first
`draft_rows()` rows with **no softcap** and `nextn.post_projection` to `h_next`. The draft has no KV of its own.

The independent reference in `gemma4_draft_test.cpp` dequantizes Q4_0 and the target's Q6_K row from their formulas,
and computes the same pseudocode in double (the pre-projection, every residual stage, the RoPE at `pos`, the target
layer selection, the 1023/full span, the post-projection and the argmax). Test setup: the target (fp32 KV, `--ctx 64`)
forwards the eight tokens `2, 818, 5279, 529, 7001, 563, 236761, 107`; `h` is its hidden state at position 7; the step
runs at **token 818, pos 8**, with `--draft-vocab 64`. Measured on the RX 580, 2026-11-30: **argmax 4/4 and top-5
4 2 48 52 49 both ways**; the logits' largest absolute difference is **6.2e-6** of peak 11.3, and `h_next`'s is
**8.58e-6** of peak 19.5. The block trace printed by the test is `0-2 -> target 28 (swa), span 1023, ring 1024;
3 -> target 29 (full), span 7, ring 0`. A prompt past the 1024-row window was not prefilled (the composed step is
tested at pos 8; the q_rope and attention components are separately tested at pos 1029, including the wrap).

The runner's `--draft-model`/`--draft-vocab` load and report the draft; the one-step API is a library call. The W4b
section below adds the sequential verify-first loop; W4c is the batched verify.

### The speculative loop: the enlarged ring and the sequential verify (W4b)

W4b is the correctness milestone for speculation; W4c is the batched verify and the speed work. This step adds the
**enlarged SWA ring**, the **sequential verify-first loop**, the reference's debug flags and the tests that make the
loop's state claims measurable: the oracle/corrupt matrix, the rejection state parity, the ring-wrap negative control
and the stop-ordering check. No speed is claimed.

**The ring.** `Gemma4Params::spec_rows` (0, the default) is the largest verify window T. With T > 0 the sliding-window
cache is `L.cap = min(ctx, window + max(prompt_batch, T))` rows (the reference's `ring_ = min(max_context, window +
rows)`), so a T-row window that wraps the ring cannot overwrite live history; the full layers keep `ctx` rows. The
**serial K/V writer's ring and the serial attention's ring both use `L.cap`** (the attention already did; the qk_rope
push previously used `window`), and the batch/blocked paths use the same enlarged `ring_`. With T = 0 nothing changes:
`L.cap = window`, the writer/attention rings are `window`, and the four golden cases are still **4/4**. The test-only
`Gemma4Params::ring_window` (the runner's `--spec-no-ring`) forces `L.cap` back to `window` even under `--prompt-batch`;
it exists only for the negative control below.

**The loop.** `--spec N` (1..3) enables a window of **T = N + 1** (at most 4, the reference's `kBlockWindow`), greedy
only (`--temp 0`). At the target's position p with the known token t (the last emitted token):

1. The draft proposes T-1 chained guesses with `Gemma4Draft::step`: the first h is the target's normalized hidden after
   the last accepted input token; each guess is the assistant's argmax; the next guess uses the previous step's
   `h_next` and the previous guess as its token. Every guess's RoPE position is **p** (the draft has no KV; it attends
   the target's committed rows at p-1).
2. The target verifies sequentially: `forward(window[i], p+i)` for i = 0..T-1, downloading the logits and taking the
   target's pick `outv[i]` after each row. The accept is the exact-match prefix: `a` while
   `window[a+1] == outv[a]`; the loop breaks at the first mismatch, so a rejected guess is never forwarded and leaves
   no row. The kept input rows are `a+1`; the emitted tokens are `outv[0..a]` (the accepted drafts plus the target's
   bonus at the mismatch, or the last outv when all match).
3. The next window starts from `t = outv[a]` at `p + a + 1`. The draft's next first h is the target's hidden after
   `window[a]`, the **last accepted input row**, not a rejected one. There is no memset, no row shift and no replay;
   the full rows stay and the SWA rows are safe because the ring is larger than the window.
4. A stop picked at any row ends the window **before the next draft is forwarded**: EOS when `--ignore-eos` is off,
   and `<turn|>`/`<|tool_response>` in chat mode. The stop is neither emitted nor fed, so the target's forwarded rows
   are exactly the plain path's (the chat arm below is 44 rows both ways); a later draft equal to the stop is not
   forwarded just because it matches the pick. `-n` and `--ctx` truncate the window (`p + T <= ctx`); a window whose
   rows end exactly at `ctx` does not emit its last bonus: that token belongs to position `ctx`, where there is no
   cache row, so the loop stops with the same message the plain path prints (`stopping at --ctx ...`). The matrix
   found this: before the fix a 20-token context emitted one token past the plain decode's last one.

**The debug flags.** `--spec-follow` traces each window's tokens, the target's picks and the accepted depth.
`--spec-oracle` makes every draft the target's own continuation (the target's own picks become the window's drafts, so
every window is all-accepted and the text/ids must equal the plain decode); it needs no draft file.
`--spec-corrupt N` replaces the Nth draft (0 = the first) with the next token id, so the window rejects at depth N and
the corrupted row is never forwarded. `--window-hashes` prints, after every forwarded row, an FNV-1a hash of the
softcapped logits, the target's normalized hidden and the live sliding-window K/V rows (the last `min(pos+1, window)`
rows, in logical order), plus a `draft-ring-hash` line for the next draft's span (the last `window-1` rows ending at
the row); the plain and the speculative paths print the same `(pos, token)` keys, so the two traces line up, and the
batched verify's `verify-ring-hash` compares the same next-draft span. It is a diagnostic, not a gate.

**The oracle/corrupt matrix** (RX 580, 2026-11-30; target Q4_K_M, draft `--draft-vocab 0`, prompt "The capital of
France is", 6 tokens; 64 generated, `--temp 0 --ignore-eos --expert-vram-mib 4000`). Every arm's ids and text are
**identical to the plain decode** (440 bytes of ids each):

| arm | windows | ids/text |
| --- | --- | --- |
| plain (no `--spec`) | - | reference |
| `--spec 3 --spec-oracle` | 15 full windows 4 of 4, then 3 of 3 (the last, truncated by the 64-token room) | identical |
| `--spec 3 --spec-corrupt 0` | 60 full windows 1 of 4 (repeated rollback), then 1 of 3, 1 of 2 and 1 of 1 (the last three, truncated by the 64-token room) | identical |
| `--spec 3 --spec-corrupt 1` | 29 full windows 2 of 4, 2 full windows 1 of 4 (a natural first-guess mismatch), then 2 of 3 and 1 of 1 | identical |
| `--spec 3 --spec-corrupt 2` | 18 full windows 3 of 4, 3 full windows 2 of 4, 2 full windows 1 of 4 (natural earlier mismatches), then 1 of 1 | identical |
| `-n 3` (room truncation) | 2-row window, 2 of 2 | identical |
| `--ctx 20` (context truncation) | 14 tokens, then the ctx stop | identical |

Traces from the first window:

```
spec: p 6 window 9079 236761 107 100; outv 236761 107 100 236800; accepted 4 of 4   (oracle)
spec: p 6 window 9079 236762 108 818; outv 236761; accepted 1 of 4                (corrupt 0)
spec: p 6 window 9079 236761 109 818; outv 236761 107; accepted 2 of 4           (corrupt 1)
spec: p 6 window 9079 236761 108 819; outv 236761 107; accepted 2 of 4           (corrupt 2: the
                                                                                   second guess mismatched
                                                                                   first, a natural depth-1
                                                                                   rejection; later windows
                                                                                   reach the corrupted third
                                                                                   draft)
```

`--chat --prompt "Say hi."` is identical too: the model ended the turn with token 106 after 44 tokens. The stop
arrived inside the last window (`p 60 window 101 10979 236888 106; outv 10979 236888 106; accepted 3 of 4`); the
matching 106 draft that follows is not forwarded, so both arms forward 44 rows with identical hashes and the stop is
never a row. `tools/spec_stop_check.py` (in ctest) runs this arm and asserts it. `--dump-top K` now prints one line
per verified row with the plain path's position count.

**State parity at rejection.** Two independent checks:

- The `--window-hashes` traces of a 32-token run (`--spec 3 --draft-vocab 0`) match the plain run row for row: **31
  forwarded rows, 0 hash differences** for the oracle and the three corrupt arms, including the live SWA K/V row
  hashes. The speculative arms forward exactly the plain decode's tokens at the same positions.
- `gemma4_draft_test.cpp`'s `rejection_state_case` loads the real target once (`--ctx 64`, `spec_rows = 4`, fp32 KV,
  `--expert-vram-mib 4000`) and runs an oracle window with the N+1-th draft corrupted at depths 0, 1 and 2; the window
  rejects exactly at that depth, and after the last accepted row the hidden state, the logits and **every committed
  full-layer row and every live SWA row** (downloaded from the model's own buffers) are **identical to the plain
  one-token baseline** (all differences 0). The next draft step from both states gives the same argmax, logits and
  `h_next` (differences 0), so the next window's draft reads the accepted state, not the rejected guess. The corrupted
  guess is never forwarded, so there is nothing to roll back.

**The ring wrap.** A 1062-token prompt (`the ` repeated 1060 times plus BOS) with `--prompt-batch 32 --ctx 1088`
prefills chunks that cross the 1024-row window and the 1056-row enlarged ring; 12 greedy tokens, `--ignore-eos`,
`--expert-vram-mib 4000`, `--window-hashes`. The plain decode's ids are `236778,506,236743,...` (72 bytes) and its
text `2 the 2 the 2 the 2 the `. The four speculative arms (oracle all accepted; oracle with corrupt 0, 1 and 2)
produce **identical ids and text** and **11 rows with 0 hash differences**, including the live SWA K/V row hashes at
positions 1062..1072. The spec windows at p=1062 write rows 1062..1065, which wrap the 1056-row ring.

**The negative control.** `--spec 3 --spec-oracle --spec-no-ring` forces `L.cap = window = 1024` (the ring the code
had before the enlargement) with `--prompt-batch 32`. The blocked prefill chunk at the wrap writes 32 rows before the
chunk's queries read them, so the write of row 1025 overwrites slot 1 (row 1), which the query at row 1024 still
reads; the generated ids become `236770,236771,506,236743,...` (75 bytes) and the text `10 the 10 the 10 the ` - a
different first token and different every-row hashes from the plain run. That is the failure the enlargement prevents.
The sequential verify itself writes each row immediately before its own attention, so it cannot corrupt its own
history at ring = window; the failure lives in the write-all shape (the prompt batch today, W4c's batched verify
next), and the `ring_write_case` in the draft test shows it at the attention boundary with the real shader: with
`ring = window` the window's second row overwrites the first row's oldest live key and the attention differs from the
CPU reference by **6.99** (peak 1); with `ring = window + 4` the same shader is within **3.2e-6** of the reference.

**Determinism mirror.** Three repeats of the same 16-token speculative run with the space prompt
`The capital of France is` (`--spec 3 --draft-vocab 0`, identical segmentation) print identical `--spec-follow` windows
and identical `--window-hashes` rows: **7 windows and 15 rows**,
the same guesses (the first window's three: 236761, 108, 818) and the same state. This shows the read is
deterministic; it is not speculative/non-speculative parity evidence.

**Frozen-baseline parity** (from step 1, rechecked): the 128- and 300-token greedy runs with `--spec 3 --draft-vocab
64` are ids/text identical to the plain decode (888 and 2092 bytes of ids), and the 300-token run with
`--draft-vocab 0` is identical too (2092 bytes; 78 windows: 72 all-accepted, 1 window of 3 (the last, truncated by the
300-token room), 3 windows of 2 and 2 of 1). The target forwards the same tokens at the same positions; the draft only
changes the window boundaries. **No speed is claimed**: the sequential verify plus the draft steps is not faster, and
W4c is the batched verify.

**Not in this step.** Sampled acceptance (`STRATA_SPEC_PROB` and its statistical suite) and `--interactive`
speculative turns; the batched verify is the W4c section below. The rejection state test runs at ctx 64, below the
window, so its SWA rows are compared directly but do not wrap; the wrap is the 1062-token hand run above and the
`ring_write_case`. The hand run is not in ctest (its prefill is about 2.4 minutes an arm); ctest covers the rejection
state at ctx 64 and the stop check.

### The batched verify (W4c)

The sequential loop above is the correctness reference and the W4b default. W4c adds the batched verify:
`Gemma4Model::verify_batch` and the runner's `--spec-batched` / `--spec-sequential`. It is measured on the RX 580
(RADV POLARIS10) below, and the measured result is a **regression**, not a speedup.

**The verify shape.** `verify_batch(tokens, pos0, n, argmax, logits, hidden)` runs the existing batch graph once with
the full n (n <= 4, the reference's `kBlockWindow`), bypassing `forward_batch`'s n < 32 per-token fallback. The dense
front/back are one grouped GEMM a layer over the n rows; the head is one GEMM over the tied token table for all n rows
into `[n][vocab]` (two 4 MiB buffers, raw and softcapped), the softcap, then a per-row host argmax. `argmax` is the raw per-row pick (the
caller applies its EOG ban/sampler), `logits` the softcapped rows, `hidden` the n normalized hidden rows. The caller
takes the accepted prefix a, uses `hidden[a*n_embd]` as the next window's first draft h, and advances pos by a+1; the
K/V rows after a were written by the graph, are beyond the committed position and the next window overwrites them. The
attention and the routed experts stay per token (n < 32), exactly as `graph_batch` runs them; the default `forward` /
`forward_batch` are unchanged and the no-`--prompt-batch` path (the golden included) is byte-identical. The two 4 MiB
verify buffers are allocated inside the `m.rows_ != 0` batch block, so **any `--prompt-batch` run pays 8 MiB**, with or
without `--spec-batched`; that is the only cost the default batch path sees. `--spec-batched` requires `--prompt-batch`
(the batch graph's buffers); `--spec-sequential` is the W4b mode and still the default.

**The ring.** The n=4 verify runs `layer_attention_batch_tokens`: each token's K/V row is written immediately before
its own attention, the same write-then-attend order as the sequential loop. A write after an earlier row's attention
can replace the oldest slot of that earlier row's span, but the next draft/attention span starts one position later and
never reads it, so the n=4 verify is safe at ring = window. The enlarged ring is what the **blocked** path needs (n >=
32: the prompt batch and any future n >= 32 verify), where every K/V row is written before any attention reads one.
W4b's 1062-token hand run is that control: `--spec-no-ring` (ring = window) diverges from the first generated token and
ring = window + 32 matches. The spec's `spec_rows = T` enlargement remains for the sequential/blocked paths; the n=4
verify's windows at the 1062-token hand run cross both 1024 and 1056 and still match the plain decode.

**Parity and state.** With `--prompt-batch 32 --expert-vram-mib 4000` (the same graph and expert placement in every
arm), the batched verify's ids and text are identical to the plain decode for the oracle (all accepted), corrupt 0/1/2
(the same accepted counts and traces as the sequential: 1 of 4, 2 or 1, 3 or 2 or 1), `-n 3` (2 of 2), `--ctx 20` (the
ctx stop), the chat "Say hi." arm (the 106 stop inside the window, 44 tokens), and the 128- and 300-token greedy runs
with the space prompt `The capital of France is` (888 and 2092 bytes of ids; these are the W4b-2 figures, and the
batched run is identical to plain). The 300-token batched run with the benchmark prompt `The_capital_of_France_is`
is 1542 bytes, also identical to its plain arm. The batched oracle's per-row logits and hidden match the plain
`row-hash` for all 31 rows of a 32-token run (**0 differences**), and the C++ `batched_verify_case` runs
corrupt-at-depth 0/1/2 windows through `verify_batch` and compares the accepted hidden row, the logits, every committed
full-layer row, every live SWA row and the next draft step with the plain one-token baseline: **all differences 0**.
At the 1062-token boundary the batched verify's committed rows (11) have the same logits/hidden hashes as the plain
decode and the ids/text are identical. The verify's rows after the accepted prefix are written but uncommitted and are
not part of the compared state. `--window-hashes` prints `verify-row-hash: pos token logits hidden` for the batched
rows and, after each window, `verify-ring-hash: pos k v` for the live SWA K/V rows the next draft's 1023-row span
reads (positions a-1022..a, in logical order); the plain/sequential trace prints the same span as `draft-ring-hash: pos
k v` after each row. The writes after the accepted prefix are older than that span, so the committed ring state is
directly comparable: at the 1062-token wrap the batched verify's `verify-ring-hash` matches the plain's
`draft-ring-hash` at all 4 shared accepted positions (1063, 1066, 1070, 1072), with identical ids/text, and the
32-token oracle matches at 8/8 shared window-end positions; the C++ direct ring comparison remains the ctx-64 case and
the blocked-path ring control is W4b's.
The three-repeat determinism mirror is identical for both prompts
tested: with the space prompt `The capital of France is` it is 7 windows and 15 rows (the W4b-2 counts); with the
benchmark prompt `The_capital_of_France_is` it is 6 windows and 15 verify rows. The counts depend on the prompt's token
count and on where the windows land; the comparison is the identical trace, not the window count.

**The measured negative result.** RX 580 (RADV POLARIS10, 8 GiB; a shared card), 2026-11-30; prompt
"The_capital_of_France_is", `--prompt-batch 32 --expert-vram-mib 4000 --temp 0 --ignore-eos`, 64 generated tokens, the
draft's 3 guesses, 3 interleaved repeats, median. Two independent 3-repeat sets were taken, this implementation's (set
A) and an independent review's on the same card (set B):

| arm | set A tokens/s | set B tokens/s | verify/window A / B | draft/window A | drafts accepted |
| --- | ---: | ---: | ---: | ---: | ---: |
| plain decode (batch graph, n=1) | 2.55 | 2.62 | - | - | - |
| sequential verify (`--spec-sequential`) | 2.57 | 2.56 | 959.5 / 964.5 ms | 35.6 ms | 38/73 (52.1%) |
| batched verify (`--spec-batched`) | **2.02** | **2.19** | **1235.3 / 1141.5 ms** | 40.6 ms | 38/73 (52.1%) |

The batched verify is **15-21% slower** across the two sets (2.02 and 2.19 against 2.56-2.57 tokens/s; 14.5-21.4%).
The direction, the 63 vs 98 rows, the 25 windows and the 52.1% acceptance are the same in both; the exact percentage is
run-dependent because the card is shared, so only the range should be quoted. Set A's decode was 25.1 (plain), 24.9
(sequential) and 31.7 s (batched) for the same 64 tokens; set B's per-window verify times are the second figure. The
reason is the row count: the sequential verify stops at the first mismatch and feeds **63 target rows** for the 64
tokens; the batched verify feeds **98 rows** (T=4 in 24 windows and T=2 in the last; 73 drafts, 24x3+1), rejected
guesses included, because it cannot know the mismatch before the graph runs. The batched graph is cheaper per verified
row - about **290-315 vs 380-383 ms/row** (1235.3/3.92 and 1141.5/3.92 against 959.5/2.52 and 964.5/2.52) - from the
dense front/back and the all-rows head amortized over 4 rows (the phase table's front/ffn/head lines are roughly
halved: 7.2/13.1/5.4 vs 14.6/26.2/14.4 ms/position in set A) - but at 52.1% acceptance the extra ~1.4 rows per window
cost more than the dense savings. The sequential verify is within run noise of the plain decode (2.57 vs 2.55 and 2.56
vs 2.62): at this acceptance and length there is **no speculative speedup to claim**, and the batched verify is a
measured regression. The flag stays opt-in; the W4b sequential mode is the default. The per-window verify time includes
the target graph and the per-row logits readback/pick; the draft time is the three `step` calls.

**Limits.** `--spec-batched` needs `--prompt-batch` (the batch buffers); T <= 4; sampled acceptance and
`--interactive` speculation remain out of scope; the verify writes the rows after the accepted prefix (uncommitted);
each later window's first draft h is the accepted hidden row from the verify (the first window's first draft uses the
prompt prefill's hidden), passed explicitly. The direct C++ ring comparison stays at ctx 64 (no wrap); the batched
wrap's next-read ring rows are checked by the new `verify-ring-hash` trace, and the blocked-path negative control is
W4b's. A future step could test a larger T or a batched expert path; on this card, at T=4 and 52.1% acceptance, the
batched verify should stay off.

### Sharded GGUF (W6)

The runner opens a llama-gguf-split set by its first shard: `--model model-00001-of-00002.gguf`. `gguf::File` presents
all the shards as one file: `find(name)` searches every shard's tensor table, and `read()` goes to the shard that owns
the tensor, so `Gemma4Model`, the tokenizer and the expert preload are unchanged.

**The split metadata.** llama-gguf-split writes `split.no` (uint16, 0-based), `split.count` (uint16) and
`split.tensors.count` (int32, the original model's total tensor count, not the shard's) into every shard. Only the
first shard carries the model metadata (architecture, geometry, alignment, tokenizer, ...); the others carry only the
three split keys. The reader checks the name pattern `-NNNNN-of-NNNNN.gguf`, requires the first shard (`split.no` 0),
the typed count and id in every shard, the total tensor count against the merged table, and that no tensor name
appears in two shards. Each shard's tensor offsets and bytes are checked against that shard's own file and alignment.
If a non-first shard carries architecture, block count, embedding length, context length or alignment, it must match
the first shard; llama-gguf-split's own shards carry none of those, so the first shard's metadata is the model's.
GGUF splits by tensor: a table whose tensor would run past the end of its shard is refused, never spanned. The errors
name the shard, the file and the key.

**Evidence (2026-11-30).** The 16 GB Gemma 4 Q4_K_M file was split with `llama-gguf-split --split --split-max-tensors
330` into two shards (330 + 328 = 658 tensors; 8.1 GiB + 7.5 GiB), and again with `--split-max-tensors 220` into three
shards (220 + 220 + 218 = 658; 6.04 + 5.23 + 5.53 GB). Both sets are kept outside the repository under
`/mnt/4TB/AI/models/w6-split-gemma4*/`; this box's `/tmp` has 13 GB free, less than the 16 GB model, so `/tmp` could
not hold a full split. Both sharded sets are 4/4 MATCH (capital 30 B, unicode 44 B, code 43 B, eog_ban 19 B), the
unsharded golden is 4/4 MATCH, and the capital case's `--dump-text` (30 bytes) and `--dump-ids` (104 bytes) are
byte-identical to the single-file output by `cmp` for both the two- and three-shard sets. The 2- and 3-shard capital
runs were independently re-run on an idle card at `--expert-vram-mib 4000` (well under the 7.5 GB guidance): both
exit 0, text 30 bytes and ids 104 bytes, `cmp` identical to the single file. An earlier attempt on the shared card
(two tenant services active) hit `VK_ERROR_DEVICE_LOST` after the prompt; the single file passed at the same time, and
no reader error occurred. The first shard as `--model`
reports 658 tensors and 48 metadata entries; an expert tensor from shard 2 of the two-shard set
(`blk.29.ffn_down_exps.weight`, Q8_0 704 x 2816 x 128, expert 0) reads and its matvec passes on the RX 580 (worst
relative error 2.97e-07). `tests/gguf_test.cpp` writes synthetic shard sets and checks a normal set (metadata from
shard 1, find/read across both), a missing shard, a duplicate tensor, a bad count/id/type, a straddling tensor, a
mismatched architecture/geometry/alignment, a wrong total, a non-first shard, and a split-declaring file with no shard
name; each refusal prints its message. `ctest` with `STRATA_VK_MODEL` is 19/19 (17 passed, 2 skipped: the draft and
spec checks without `STRATA_VK_DRAFT`; batch 312.35 s, golden 113.48 s, serve 58.10 s). Setting `STRATA_VK_DRAFT` makes
the draft test and the batch test exceed CTest's 600 s per-test timeout on this box (601.46 s and 600.42 s, no
assertion failure); the batch test passes in 312.35 s without the draft. The draft path is unsharded and is not part of
W6; it was not rerun, both to keep the card under the 7.5 GB guidance and because the timeout is the test's own limit.

**Limits.** Only llama-gguf-split's 5-digit `-NNNNN-of-NNNNN.gguf` naming is accepted; open the first shard. The
extra-shard override rule llama.cpp allows for a PLE-only table is not implemented: every tensor name must appear in
exactly one shard. `split.tensors.count` is required. No memory mapping; the existing ranged reads are used.

### Vision (W8, milestone 1): the mmproj loader and image preparation

This milestone is the mmproj loader and the image path only. The 27-block encoder, its attention kernels, the
patch/pool/projection kernels and the text-side image integration are later milestones; no accuracy claim is made
here.

**The reference choice is fixed: llama.cpp's version — tanh-GELU and PAD_NONE.** `geglu_mul.comp` already computes
tanh-GELU, and PAD_NONE resizes straight to the smart_resize target with no aspect-preserving canvas. The quick-GELU /
PAD_CEIL convention of the existing `terminal/tools/vision/own` helper is not the oracle, and the two versions are
never mixed.

**The loader.** `src/gemma4_vision.{hpp,cpp}` reads the file's metadata and validates it: architecture `clip`,
projector `gemma4v`, embedding 1152, feed-forward 4304, 27 blocks, 16 heads of 72, patch 16, 3x3 pool, projection
2816, eps ~1e-6, 70..1120 rows, and image mean/std 0/1. It then requires the 13 tensors of every block (four 1152
norms, two 72-wide q/k norms, six 1152x1152 BF16 projections, gate/up 1152x4304, down 4304x1152) and the five
globals (patch 16x16x3x1152 F32, position 1152x10240x2 F32, std bias/scale 1152 F32, input projection 1152x2816
BF16), with the file's BF16/F32 types and exact shapes. Missing or wrong tensors are refused with the name, type and
shape. The real file has **356 tensors (190 BF16, 166 F32)** and its tensor data is **1,194,805,440 bytes (1.1127
GiB)**; the loader only reads the metadata/table, not the weights.

**The picture path.** Decode with stb_image to RGB8; smart_resize with align 48, minimum 70 and maximum 1120 rows
(min/max pixels = rows * 48^2); PAD_NONE bicubic resize (Pillow-compatible fixed point); planar CHW float
`2*((byte/255 - mean)/std) - 1`, which with this file's 0/1 mean/std is `2*(byte/255) - 1`. A prepared image has
`M = (W/48)*(H/48)` rows, reported as the one-line SVE convention `nx = M, ny = 1`; a target outside 70..1120 rows is
refused with the target and row count.

**Evidence (2026-11-30).** `strata_vulkan_gemma4_vision_test` loads the real mmproj and runs the fixtures. The CHW
buffers are compared bit-for-bit with an independent reference port of mtmd's Pillow-compatible resize, and Pillow
12.2's BICUBIC was also checked bit-for-bit on the fixtures:

| image | source | target | rows | CHW floats | result |
| --- | --- | --- | ---: | ---: | --- |
| `shapes.png` | 640x400 | 624x384 | 104 | 718,848 | identical |
| `code4217.png` | 800x450 | 816x432 | 153 | 1,057,536 | identical |
| `big1024.png` | 1024x1024 | 1008x1008 | 441 | 3,048,192 | identical |

Generated flat colours, tiny 1x1/7x5/48x48, odd 1000x1, 1x1000, 333x777 and 2000x300 aspect ratios also match the
reference; a 4000x4000 image is downscaled to 1584x1584 (1089 rows), and a 100000x1 image is refused because the
best 48-grid target is 507984x48 = 10583 rows, outside the 1120-row cap. The loader-refusal test writes synthetic
mmproj headers and gets exact refusals for a missing tensor, a wrong type, a wrong architecture and a wrong projector.
`ctest` with `STRATA_VK_MODEL` and `STRATA_VK_MMPROJ` is 21/21 (19 passed, 2 skipped without
`STRATA_VK_DRAFT`; batch 347.55 s, text golden 113.36 s, serve 59.58 s); without the mmproj the real vision test skips
77 and the synthetic loader test still passes. The four text goldens are unchanged (4/4 MATCH).

**Memory planning.** The encoder's weights are 1.1127 GiB for this file. The later encoder must allocate those weights
and its work buffers **before** `Gemma4Model` computes the expert-cache budget; this milestone allocates nothing and
does not change the text model's budget or its four goldens. The 1120-row cap bounds the largest work set; the exact
work-buffer size will be recorded with the encoder.

**Limits.** This section covers the loader and picture preparation only; the encoder graph is milestone 2b below,
and the text-side integration remains later. Vision is not on by default; the text-only paths are untouched.

### Vision (W8, milestone 2): the encoder's kernel building blocks

The kernel blocks the 27-block graph needs are implemented and checked independently; the graph itself and the SVE
comparison are the next story (this milestone is split at the kernel-blocks / whole-encoder boundary).

- `gemm_bf16.comp` — an eight-token grouped BF16 GEMM (matvec_bf16's row decode, one weight row read per eight
  tokens). It is the encoder's matrix wrapper; the text model's `kind_of`/`k % 64` wrapper is not reused. It was
  checked at k=16 and the FFN's k=4304.
- `vision_position.comp` — patch embeddings plus the X table's column row, then the Y table's row.
- `vision_rope.comp` — the 2-D NEOX rotary, theta 100: the first 36 values by the column, the second 36 by the row,
  pairs 18 apart, `pos * theta^(-2i/36)`.
- `vision_attention.comp` — full bidirectional attention, no score scale. The final version is a tiled kernel: one
  workgroup per 8-query tile of one head, 32-key chunks in shared memory, and an online softmax; it is 25,152 bytes
  of shared memory, not an N x N matrix, and supports the 10,080-patch cap. (The first per-query version reset the
  context on the 4,000-patch fixture; the graph uses the tiled one.)
- `vision_pool.comp` — 3x3 non-overlapping average, `sqrt(1152)`, then `(x - std_bias) * std_scale`; the final
  unweighted RMS and `mm.input_projection` use `vision_rms_norm` and `gemm_bf16`.
- `vision_rms_norm.comp` and `vision_geglu_mul.comp` — the same arithmetic with a starting row/element offset, so the
  1120-row cap's per-head norm and FFN activation can be dispatched in bounded chunks.
- The patch embedding is a host im2col (16x16x3, no padding/bias) followed by the existing F32 grouped GEMM; the
  activation is tanh-GELU, fixed by the W8 choice.

`strata_vulkan_gemma4_vision_kernels_test` checks every block against a double reference on the card:

| check | result |
| --- | --- |
| `gemm_bf16`, 5 rows x 16 k x 9 tokens | ok |
| `gemm_bf16`, 5 rows x 4304 k x 9 tokens | ok |
| `gemm_bf16`, 1152 rows x 4304 k x 3969 tokens | ok |
| patch im2col + `gemm_f32`, 2x3 patches, 8 x 768 | ok |
| X then Y positions, 2x3 grid | ok |
| per-head RMS, weighted and unweighted | ok |
| large RMS, 3969 rows x 1152 | ok |
| 2-D NEOX RoPE, 2x3 grid, theta 100 | ok |
| bidirectional attention, 2x3 grid, 6 patches, no scale | ok |
| large attention, 3969 patches x 16 heads | ok |
| tanh-GELU | ok |
| pool/standardise/final RMS/BF16 projection, 6x9 -> 6 rows x 5 | ok |

The test skips 77 without `STRATA_VK_MMPROJ` or a Vulkan compute device. This section is the kernel-block story; the
whole graph, weight upload, SVE and timings are milestone 2b below, so the kernel checks make no encoder accuracy
claim. The grouped BF16 GEMM was chosen over per-patch matvecs; the graph timing is measured in 2b.

### Vision (W8, milestone 2b): the 27-block encoder, SVE record and timings

`src/gemma4_vision_encoder.{hpp,cpp}` is the standalone `Gemma4VisionEncoder` (not `Gemma4Model`). It uploads the
mmproj's 356 tensors (1,194,805,440 bytes; 1.1127 GiB) and runs: host im2col 16x16x3 + the F32 patch grouped GEMM;
X then Y position rows; 27 blocks with the weighted/unweighted per-head norms, 2-D NEOX RoPE theta 100, full
bidirectional attention scale 1.0, the BF16 output/FFN projections, the tanh-GELU FFN and both residual/norm pairs;
then the 3x3 pool, `sqrt(1152)`, `(x - std_bias) * std_scale`, the unweighted RMS and `mm.input_projection` to 2816.
The matrix path is the eight-token grouped BF16 GEMM from milestone 2a; the text model's `kind_of`/`k % 64` wrapper is
not used.

**Attention.** One workgroup per (8-query tile, head), K/V loaded in 32-key chunks into shared memory, and an online
per-query softmax over the chunks. The shared set is 25,152 bytes (Q 8x72, K/V 32x72, scores 8x32, accumulator 8x72
and reductions), not an N x N matrix; the 1120-row/10,080-patch cap is within it. A first per-query kernel was too
heavy for the 4,000-patch fixture and reset the context; the tiled kernel runs it. The row/workgroup limits are also
respected by chunked RMS, RoPE and tanh-GELU dispatches and per-layer/per-stage sequences.

**SVE.** `strata_vulkan_gemma4_vision_encoder_test` writes SVE1 records (`int32 {0x31455653, rows, nx, ny, dim}` then
the f32 rows; `nx = rows`, `ny = 1`, `dim = 2816`) for the fixtures in `STRATA_VK_VISION_SVE_DIR` (default a temporary
folder). The shapes record is byte-identical across two runs after the attention row-state race was fixed. A
llama.cpp tanh-GELU/PAD_NONE reference SVE was not generated in this environment, so **the SVE cosine is NOT RUN** and
no accuracy claim is made. The independent evidence is the per-stage kernel test (patch convolution, positions,
weighted/unweighted RMS, 2-D RoPE, bidirectional attention, tanh-GELU, pool/standardise/projection) plus the graph's
shape/finiteness/determinism checks.

**Measured (RADV POLARIS10, RX 580, 8 GiB; this box):**

| fixture | source | prepared | rows | encoder | work buffers |
| --- | --- | --- | ---: | ---: | ---: |
| `shapes.png` | 640x400 | 624x384 | 104 | 5.340 s | 100.2 MiB |
| `code4217.png` | 800x450 | 816x432 | 153 | 9.851 s | 147.5 MiB |
| `big1024.png` | 1024x1024 | 1008x1008 | 441 | 53.509 s | 425.0 MiB |

The weights are 1.1127 GiB. These are encoder-only times, one run each; the card is shared. `ctest` with the text
model and mmproj is 23/23 (21 passed, 2 skipped without `STRATA_VK_DRAFT`; encoder 7.77 s for the default shapes case,
kernel 2.29 s, batch 290.42 s, text golden 173.27 s, serve 86.66 s; 566.92 s total). The four text goldens are 4/4
MATCH.

**Memory.** The encoder's 1.1127 GiB of weights and its 100-425 MiB of work buffers must be allocated **before** the
text model's expert-cache budget when the two are used together (the text integration is a later story). This
milestone allocates nothing in the text path; `Gemma4Model` and the four goldens are unchanged.

**Limits.** No text-side image mask, image-token integration, `GENI`/SVE serving or W7 work. The SVE cosine is NOT
RUN; no encoder accuracy is claimed. The graph is correctness-first: one attention workgroup per eight queries, no
query/key GEMM pipeline, and the measured times above are the accepted first-pass numbers.

### Vision (W8, milestone 3a): raw embedding rows and the image mask

This is the raw-embedding/mask half of the text-side integration; the markers, CLI image expansion and the encoder
reservation are the next split story. The text-only path and all defaults are unchanged.

**Raw rows.** `Gemma4Model::forward_embeddings(rows, pos0, n, whole, hidden_out, layer0_out)` uses the batch graph and
uploads the n 2816-wide rows **verbatim** into the residual buffer before layer 0; it does not call `kn_embed_rows` and
does not apply `sqrt(n_embd)`. `hidden_out` (optional) receives all n normalized hidden rows; `layer0_out` (optional,
test/diagnostic) receives the residual immediately after the upload. The logits are the last row's. The API requires
`--prompt-batch` and `n <= batch_rows()` (currently at most 256 rows; larger images need the chunked-image work in the
next story).

**The mask.** `attn_batch.comp` and `attn_batch_fp16.comp` gained `whole` and `whole_end`: for an SWA layer with
`whole=1`, an image row's allowed keys are `[lo(p), whole_end]`; full layers always pass `whole=0` and keep
`hi=p`. The image call forces the blocked attention even below the 32-row threshold, and that path writes every K/V
row before any attention reads it, so SWA image rows can see later image rows. The ring is `window + batch capacity`
(the existing W1 ring); text after the image uses the normal causal path. `gemma4_image_mask_test` checks the rule
directly: changing a later image V row changes an earlier image row's SWA output, does **not** change its full-layer
output, and does change a text row after the image. With `STRATA_VK_MODEL` it also runs four raw 2816-wide rows
through `forward_embeddings` (`whole=true`) and gets 4 × 2816 finite hidden values.

`ctest` with the text model and mmproj is 24/24 (22 passed, 2 skipped without `STRATA_VK_DRAFT`; image mask 6.36 s,
encoder 16.49 s, kernel 2.44 s, batch 237.47 s, text golden 113.81 s, serve 62.02 s; 445.52 s), and the four text
goldens are 4/4 MATCH.

**Not in this half.** The `<|image>`/`<|image|>`/`<image|>` marker expansion and tokenizer-id check, the CLI/tool image
request, the encoder's `reserved_vram_bytes` deduction and its banner, and the one-picture/two-picture/follow-up runs
are the next story. The raw path is limited to `n <= 256` (the batch capacity); the 441-row `big1024` picture needs
the chunked-image work. SVE accuracy remains **NOT RUN**.

### W9 step 1: the resident `--serve` protocol

W9's prerequisite is the resident protocol the server already speaks to an engine started as `[exe, "--serve", ...]`
(`terminal/serve/server.py:944-947`), not the setup or Terminal plumbing (steps 2, 3 and 5, added later). This step adds
`--version` and `--serve` to the Vulkan runner and the protocol tests; the one-shot CLI is unchanged.

**The protocol.** stdout carries only these lines; every diagnostic and the model-load banner stay on stderr.

```
INFO backend=vulkan ctx=<ctx> kv=<fp32|fp16> layers=<n> experts=<n> vocab=<n> draft=<0|1>
READY <ctx> stop
GEN <max_new>[ key=value ...] <id,id,...>
T <id>                       one line per emitted token, flushed
DONE <generated> <prompt_tokens> <prompt_ms> <decode_ms> <finish>    finish: stop|length|cancel
STOP                         abort the current generation (DONE ... cancel)
QUIT                         exit 0
ERR <message>                a malformed request; no DONE follows
```

The INFO/READY handshake follows server.py:874-982, the GEN line its `GEN <max_new>[ key=value ...] <ids>` shape
(server.py:2705-2745), and the DONE's first six fields are what `_parse_done` reads (server.py:1381-1400).
`READY ... stop` advertises STOP (`can_stop`); the server serializes requests and sends one at a time. The sampling
keys are temperature, top_p, top_k, min_p and seed. The server's `penalty_repeat`, `penalty_freq`,
`penalty_present`, `penalty_last_n` and `turn_at` are accepted and ignored: this port's sampler has no penalties (a
one-time stderr note says so) and keeps no turn checkpoints. The protocol defaults are greedy (temperature 0, top_p
1, top_k 0, min_p 0) because the server omits temperature for a greedy request; the CLI's one-shot
`--temp`/`--top-k`/`--top-p`/`--min-p` do not apply to `--serve`. An unknown GEN key is `ERR`, not a guess.

**The generation.** The prompt ids are prefilled from position 0 with the same chunked `--prompt-batch` path as the
one-shot (a final chunk below 32 rows runs the per-token path); the last row's logits draw the first token. Each
emitted token is a `T` line; the engine stops on the tokenizer's stop ids with `finish=stop` (the stop token is not
emitted) and at `max_new`/`ctx` with `finish=length`. STOP is polled on fd 0 between tokens (POSIX `poll`/`read`;
the Windows build reads the idle command loop one line at a time and does not poll STOP inside a request — noted as a
limit). `QUIT` or EOF ends the process. `--ignore-eos` keeps its one-shot meaning: it bans the stop ids' logits and
skips the stop check; the server does not pass it.

**The reset.** Each GEN starts at position 0; only the per-sequence position is reset. No cache is cleared: a token's
attention reads only rows 0..pos, and every row it reads was written by the current request before it was read, so
the full layers' and the SWA ring's rows beyond the new pos are never read. One sequence at a time; the server's FIFO
serializes requests. The protocol test proves it: a request, then a STOP-cancelled 64-token request, then the same
request again, and the ids equal each other and a fresh one-shot process's for the same prompt: **8 ids,
100,45518,107,101,818,5279,529,7001**, with `--ctx 256 --expert-vram-mib 4000 --prompt-batch 32`, DONE
`prompt_ms 5856.037 decode_ms 2472.192 finish length`, and the STOP arm `1` T line and `DONE ... cancel`.

**Tests.** `engine/vulkan/tools/serve_check.py` is ctest #19 and runs the real runner: `--version`, INFO/READY, a
GEN's T stream and six-field DONE, STOP -> cancel, a second request after the cancel, QUIT's exit 0, and the
comparison with the fresh one-shot. `terminal/tests/terminal/test_engine_serve_vulkan.py` drives the server's own
`StrataEngine`: READY/GEN/T/DONE/STOP and the per-sequence reset against the real runner when `STRATA_VK_MODEL` is
set, plus a stub that speaks the protocol and a stub that exits before READY (`EngineDied`) followed by a restart.
It skips when the Terminal's serve dependencies (jinja2 and the package) are absent, as on this box; it is the
Terminal suite's test, not a backend-selection change.

**Limits.** One request at a time; raw completions (the server sends ids; no chat template in the engine); speculation
is refused with `--serve` (the one-shot `--spec` is unchanged); `GENI`/images, `BGEN`/batch, `PP` and `RESUME` are
not implemented; the STOP poll is POSIX (Windows documented above); the DONE has only the first six fields (no
drafted/looked-up/reused counts this engine cannot truthfully provide). Steps 2, 3 and 5 (setup, the Vulkan run config,
the Terminal's backend matrix and the package) are implemented; see the later W9 sections.

### W9 step 2: the explicit Vulkan setup path

`./setup.sh --backend vulkan --model PATH ...` is the only way in. `terminal/setup.py` adds "vulkan" to its
`--backend` choices and dispatches, before its family and parser paths, to `engine/vulkan/setup_vulkan.py`; no other
installation path selects Vulkan, and the CUDA / HIP / SYCL defaults and goldens are unchanged. The setup path is
Linux x86_64 only for now (the matrix's committed platform); the macOS engine is Metal, the Vulkan path's Windows
build is not tested, and ARM Linux is refused rather than given a config the launch and update paths would refuse.

**The build.** `setup_vulkan.py` builds `engine/vulkan` into `engine/build-vulkan` (target
`strata_vulkan_gemma4_run`, `-DSTRATA_VULKAN_BUILD_TESTS=OFF`) through setup.py's `cmake_build`; it keeps its own
source stamp (setup.py's `ENGINE_SOURCES` does not include `engine/vulkan`) and writes
`engine/build-vulkan/BUILD.json` (backend `vulkan`, source `local-vulkan`, the version from `--version`, archs
`["vulkan-compute"]`, the source hash and the platform). `--no-build` reuses an existing binary; `--force-build`
rebuilds; `--check` builds and writes nothing. `ENGINE_SOURCE_ENTRIES` now includes `vulkan`, so the 0.2.16 old-layout
migration leaves the new engine subproject in place (it moved it once in this working tree before the entry was added;
the tree was restored).

**The card.** The runner's new `--probe` lists the Vulkan devices with `Device::create`'s own enumeration, no model and
no vulkaninfo parser:
`DEVICE <i> name=... memory_mib=... subgroup=... arithmetic=0|1 type=...`. On the RX 580 (2026-11-30):
`DEVICE 0 name=AMD Radeon Graphics (RADV POLARIS10) memory_mib=8192 subgroup=64 arithmetic=1 type=discrete` and
`DEVICE 1 name=llvmpipe (LLVM 20.1.2, 256 bits) memory_mib=64024 subgroup=8 arithmetic=1 type=cpu`. A physical device
that cannot be created (no compute queue) is noted on stderr and the enumeration continues, so a usable GPU behind it
is still listed; indexes past the last device are noted the same way (`probe: device N unavailable: ...`), while only
a run that lists no device at all prints `PROBE_ERROR`. The setup parses the DEVICE lines only. It never chooses the
CPU device; it prefers a discrete GPU, then the integrated one with the most device-local memory, or honours
`--device N`; a device without subgroup arithmetic, without a hardware type or with less than 3500 MiB device-local
is refused with the reason. The experts live in host RAM; below 18 GB of RAM the setup prints a warning,
not a refusal.

**The model and the tokenizer.** No pinned Hugging Face entry exists for the HauhauCS Gemma 4 file, so `--model` is
required: a local `.gguf` whose `general.architecture` is `gemma4`, read from the header, not the file name. The
server's detokenizer needs the Hugging Face tokenizer files (`tokenizer.json` or `vocab.json`) beside the GGUF or in
`--tokenizer DIR`; this path does not download them. The draft model is not added: step 1's `--serve` is the
raw-completion protocol and speculation is not wired into it.

**The config.** `strata-gemma4-vulkan.json` (or `--config`): `backend` `vulkan`; `exe`
`engine/build-vulkan/strata_vulkan_gemma4_run` (relative to `cwd`); `args` `--model <absolute> --ctx <N> --device
<index> --expert-ram on --expert-vram-mib <M>`; `cwd`; `tokenizer`; `model_name` `gemma4-26b-a4b-vulkan`; `log`; `port`;
`env` `{}`. No `--max-context` (models.describe reads `--ctx`), no HIP flags and no `"gpu"` key (the server would set
`CUDA_VISIBLE_DEVICES`; `--device N` selects the Vulkan index). The expert budget's default is the card's device-local
memory less 4096 MiB (4096 on the 8 GiB card).

**Refusals.** A platform other than Linux x86_64; a missing, unreadable or non-Gemma 4 model; no tokenizer files; a CPU,
arithmetic-less or small device; a bad `--device` index; `--ctx` outside 256..8192 (this path's band); a bad port;
`--no-build` without a binary. There is no silent fallback to another backend.

**Tests.** `terminal/tools/test_setup_vulkan.py` has 18 tests with no GPU or network (the `--probe` output, the CMake
call patched, a synthetic GGUF header, the config fields and its `--expert-ram on`, an `install()` refusal, the
refusals, the opt-in dispatch and the migration entry).
The existing setup tests pass: `test_setup_vulkan` 17, `test_setup_sycl` 25 (1 skip; its backend-choice assertion was
updated for the new "vulkan" choice), `test_setup_choices` 65, `test_setup_amd` 77, `test_setup_golden` 4; the golden
JSON is unchanged, so the default path is byte-identical. A real `--check` with the HauhauCS GGUF and a tokenizer
folder printed the Gemma 4 model, the tokenizer, the engine path and the config plan and wrote nothing (exit 0).
Without a built `engine/build-vulkan` the `--check` plan does not show a selected card: the probe needs the runner, so
build first and then `--check`, or run the engine's `--probe` directly.

**Not in this step.** Step 3 (the Terminal backend matrix) and step 5 (the package) are implemented separately; see
below. The server end-to-end run is not made here (the Terminal serve dependencies, jinja2, and the Hugging Face
tokenizer files are not present on this box; the config's fields are unit-tested). The four Terminal tests that
asserted Vulkan was unknown were updated in step 3's deliberate change. The Vulkan engine build through the setup path
is asserted by the unit test (the CMake call); the engine itself was built by the normal CMake command and its
`--probe` run on the card.

### W9 step 5: the engine package

`tools/packaging/build_vulkan_linux.sh` makes a local, unsigned Vulkan package. It builds `engine/vulkan` with
`-DSTRATA_VULKAN_BUILD_TESTS=OFF` and the box's CMake generator, reads the runner's `--version`, stages
`strata_vulkan_gemma4_run`, a `BUILD.json` and the MIT `LICENSE`, and calls `tools/packaging/package_engine.py` with
backend `vulkan`, platform `linux-x86_64`, entrypoint `strata_vulkan_gemma4_run`, build id `<commit>-vulkan` and the
arch tag `vulkan-compute`. It then runs `package_engine.py --verify`, `tools/packaging/binary_deps.py` and
`env -i ... --version`. It uploads and signs nothing; `tools/packaging/feed_tool.py pack-engine` turns the folder into
the feed archive and entry when a release needs it.

**Contents.** Four files: `strata_vulkan_gemma4_run` (795,648 bytes on this box), `engine-component.json`,
`BUILD.json` and `LICENSE`; 797,910 bytes installed and a 304,738-byte `tar.gz` from the local run. No shader file
ships: `CMakeLists.txt:29-47` compiles each shader into a header at build time. Nothing bundles `libvulkan.so.1` or a
driver; both are the PC's own, and `binary_deps.py` reports every imported library as bundled or belonging to the OS /
GPU driver.

**The arch tag.** `vulkan-compute`, the same constant as `engine/vulkan/setup_vulkan.py:ARCH_TAG`. The shaders are
SPIR-V for Vulkan 1.1 (`glslc --target-env=vulkan1.1`), not code for one card, so a generic tag describes the package;
a card name such as `polaris` would claim more than the binary knows. The setup path and the package share the tag, and
the package test pins that.

**The manifest and the entry.** `engine-component.json` is schema 2: version `0.1.66`, platform `linux-x86_64`, backend
`vulkan`, entrypoint `strata_vulkan_gemma4_run`, archs `["vulkan-compute"]`, an empty `min_driver`, no `min_runtime`,
build id `4326ce1ea742-vulkan`, and every file's SHA-256 and size. `min_driver` is empty because no minimum driver or
loader version is enforced or measured. `min_runtime` is unset because the package does not claim a Control version;
an older Control refuses the unknown `vulkan` backend by itself. The feed entry from `feed_tool.py pack-engine` carries
the same fields plus `format` `tar.gz`, `url` `engine/strata-engine-0.1.66-linux-x86_64-vulkan.tar.gz`, the archive's
size and SHA-256, the manifest's SHA-256 and `installed_bytes`. Its notes say the loader and driver are the PC's and
that the build ran on RADV with an RX 580.

**Verification (2026-11-30).** The recipe completed on a fresh build (`BUILD` and `OUT` under `/tmp`): `package_engine.py
--verify` ok, `binary_deps.py` clean, `env -i ... --version` printed `0.1.66`, and `env -i ... --probe` listed the RADV
POLARIS10 and llvmpipe devices. `feed_tool.py pack-engine` produced the archive and its entry; the round trip matched
the archive's size and SHA-256, the manifest's SHA-256, `installed_bytes`, all three manifest files' hashes and sizes,
and the archive's member modes (the entrypoint is 0755). The package test
`terminal/tests/terminal/test_vulkan_package.py` runs 13 tests, 12 passing and 1 skipped when jinja2 is absent (the optional `StrataEngine` arm; the package's entrypoint check uses the documented protocol stub, while the real-binary package is the manual recipe run above): Vulkan is selected only
for an explicit request and never by detection, only `linux-x86_64` is committed, the arch tag is non-empty and shared
with the setup, a package's manifest and archive hashes match, and its entrypoint starts and answers
`READY`/`GEN`/`T`/`DONE`/`QUIT`. The engine ctest is 19/19 (17 passed; 2 skipped without `STRATA_VK_DRAFT`) and the
golden check is 4/4 MATCH. The setup tests (Vulkan 18, SYCL 25 with 1 skip, choices 65, AMD 77, golden 4) and the
Terminal package and selection tests (package 12 pass + 1 skip, SYCL package 9, release matrix 14, engine component 44,
backend choice 10, update feed 34, tuning components 48) pass. `test_release_matrix.py` is unchanged (14 tests): no
Vulkan package is published, so the release matrix does not claim one.

**Limits.** The package is local and unsigned; signing and publishing are release steps. The package test's start uses a
stub that speaks the protocol, not the model; the real runner's `--serve` was checked in step 1. The optional
`StrataEngine` arm of the package test skips without the Terminal's serve dependencies (jinja2 is absent here). A
minimum Vulkan driver version is not measured, so none is claimed.

### Polaris and subnormals

The RX 580 flushes fp32 subnormal numbers to zero. One synthetic router case whose reference intermediate is
subnormal (**2.2958874e-41**) therefore returns **0** on the card while llvmpipe and the CPU keep the value. This is
accepted as a hardware limit and no `VK_KHR_shader_float_controls`/`DenormPreserve` change is made: enabling it
would be a compatibility risk for a case the model cannot reach. In Gemma 4, `min_sum` is 2^-14 and the eight picked
weights sum to at least 0.0625, so no subnormal appears in the model's own arithmetic.

### Sharing the card

The automatic budget assumes an otherwise idle card: it is the device-local size minus what the model allocated
minus a 768 MiB reserve, and it cannot see another process's allocations. On a shared card, pass
`--expert-vram-mib N` to leave room, for example 4096 for another tenant.

If creating the arenas still fails with `VK_ERROR_OUT_OF_DEVICE_MEMORY`, the runner does not abort. It halves the
budget, frees what that attempt allocated, and tries again, printing each reduction. It keeps halving until the
allocation succeeds or the budget reaches zero; at zero the device cache is off and every layer uses the S5 path,
which needs only the shared 8-slot buffers. A layer is never given fewer slots than its eight picks: such a layer
falls back whole, as it already did when its share was too small. The successful path allocates exactly once, so with
no memory pressure the budget and slots are the same as before. Both a partly reduced cache (10 and 13 slots under
`STRATA_VK_EXPERT_ALLOC_FAIL_MIB=40`) and the all-S5 path (`=10`) produced the four golden texts byte for byte.
`STRATA_VK_EXPERT_ALLOC_FAIL_MIB=N` is a diagnostic for exercising the fallback without taking memory from another
process: any single per-layer cache arena larger than N MiB fails as if the driver had returned
`VK_ERROR_OUT_OF_DEVICE_MEMORY`, while the shared S5 buffers are still allocated.

### Limits

- **The prompt is prefilled one token at a time unless `--prompt-batch` is passed.** Its grouped GEMMs batch the dense
  work, its grouped MoE runs each distinct expert once a chunk and its blocked attention runs over the chunk, but a
  chunk below 32 rows (and every decode token) takes the one-token attention path, and the blocked attention reads a
  chunk's window once per 8-token block (a 32-row chunk's attention costs 4.10 ms a position against 1.43 at 256
  rows). Only each chunk's last position's logits are downloaded.
- **No vision in the runner yet.** W8 milestone 1 loads the mmproj and prepares pictures, but the 27-block encoder and
  the text-side image path are later milestones; prompts are text. (The MTP draft head and chat templates are
  implemented in W4 and W5.)
- **fp32 KV by default, fp32 activations.** The reference quantizes activations to Q8_1 and this port does not; the KV
  cache can be fp32 (default) or opt-in fp16 (`--kv fp16`), chosen at load for the whole run. This is the deliberate
  difference explained above.
- **One queue, no asynchrony.** A layer's kernels are one submission (`sequence_begin`/`sequence_end`), but nothing
  overlaps a transfer with a dispatch, and the router's picks are read back to the host once per layer.
- **`--ctx` stops at 8192.** The attention keeps one context of scores in shared memory; a larger context needs a
  two-pass softmax, which this build does not have. The same limit is why there is no 32K or 128K mode.
- **A sharded model needs llama-gguf-split's naming.** W6 reads a split set by its first shard
  (`...-00001-of-0000N.gguf`); any other sharding layout is not read.
- **The expert cache needs free VRAM.** Its budget is computed at load; it does not move or shrink later if another
  process takes memory.
- **The model is wired in only by an explicit opt-in.** `./setup.sh --backend vulkan` builds the runner, checks the
  card with the runner's `--probe` and writes the run config; the Terminal's matrix knows `vulkan` on `linux-x86_64`,
  and no automatic path chooses it. There is no model-registry entry: the local GGUF is passed with `--model`.
- **Inkling 2's runner is the first path, not the fastest.** It has no expert cache and no golden text file, and its
  context is capped by the file's 1,024-position window.

## Next

1. **Batched prefill**: complete behind `--prompt-batch` (grouped quantized GEMMs, grouped MoE, blocked attention).
   The remaining costs are the per-expert staging rounds and the dense weights, not the attention.
2. **The draft head**: read the MTP block this file already carries and use it to propose tokens.
3. **A larger context**: a two-pass attention for full layers, then `--ctx` above 8192 (fp16 KV now exists as
   `--kv fp16`).
4. **Asynchronous work, measured and not the lever**: the phase table (W3 step 1) puts 57-88% of a decode token in
   the expert staging (3.8 ms a missing expert, copies plus the host gather). W3 step 2 built the two-arena prefetch
   and measured it; it does not pay (2.2% of the prefetched experts used; a replay estimates only about a third of the
   misses are on the rankable list, and the extra host writes cost 2.8 s at N=2). The copies are on the critical path by
   dependency, and a second queue
   alone would only hide the ~0.2 ms a layer of expert matvecs, so the next lever is the miss rate and bytes (cache
   size or format), not overlap.
5. **The remaining wiring**: a model-registry entry (the setup path takes a local GGUF with `--model`) and a Vulkan
   card reader for the Monitor (`serve/telemetry.py` has no Vulkan reader, so card monitoring is absent for it). The
   setup path, the Terminal matrix and the engine package are implemented (W9 steps 2, 3 and 5).

An install still does not get the Vulkan engine: no package is published, and `engine/vulkan` is not part of the root
engine build. `./setup.sh --backend vulkan` builds it from source.

**[VULKAN_NEXT.md](VULKAN_NEXT.md) is the full implementation handover for everything on this list** and for the
other work items (fp16 KV, overlap, the draft head, chat templates, sharded files, several cards, vision and the setup
wiring). It describes the present code and hardware limits in detail, gives each item a design, the files to
touch and the tests that prove it, and lists the traps found while building this port. It needs no other context.
