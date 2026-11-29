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
    [--expert-ram on|off] [--expert-ram-gb N] [--expert-vram-mib N]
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

- **The prompt is prefilled one token at a time.** There is no batched GEMM and no flash-attention prefill yet, so a
  long prompt takes about as long per token as a decode. Only the last prompt position's logits are downloaded.
- **No MTP draft head, no vision, no chat template.** The runner is a raw completion: it does not apply a chat
  template and does not read the file's draft head. Prompts are text, not images.
- **fp32 KV and fp32 activations.** The reference keeps fp16 KV and quantizes activations to Q8_1; this port does
  neither. This is the deliberate difference explained above.
- **One queue, no asynchrony.** A layer's kernels are one submission (`sequence_begin`/`sequence_end`), but nothing
  overlaps a transfer with a dispatch, and the router's picks are read back to the host once per layer.
- **`--ctx` stops at 8192.** The attention keeps one context of scores in shared memory; a larger context needs a
  two-pass softmax, which this build does not have. The same limit is why there is no 32K or 128K mode.
- **One GGUF file.** A sharded model is not read.
- **The expert cache needs free VRAM.** Its budget is computed at load; it does not move or shrink later if another
  process takes memory.
- **The model is not wired in.** Setup, the server and the Terminal do not know this backend; there is no
  `--backend vulkan`, no card check and no model-registry entry.
- **Inkling 2's runner is the first path, not the fastest.** It has no expert cache and no golden text file, and its
  context is capped by the file's 1,024-position window.

## Next

1. **Batched prefill**: a grouped quantized GEMM and a flash-attention kernel, so a prompt costs less than a token
   per token.
2. **The draft head**: read the MTP block this file already carries and use it to propose tokens.
3. **A larger context**: a two-pass attention for full layers, then `--ctx` above 8192 and fp16 KV as an option.
4. **Asynchronous work**: a second queue and events, so expert uploads overlap the next layer's math.
5. **Wiring, once the runner is settled**: `--backend vulkan` in setup, `vulkaninfo` in the card check, a run config,
   a model-registry line, and an engine package only after that.

Until step 5 nothing changes for an install: the folder is not part of the root engine build.

**[VULKAN_NEXT.md](VULKAN_NEXT.md) is the full implementation handover for everything on this list** and for the
other deferred items (fp16 KV, overlap, the draft head, chat templates, sharded files, several cards, vision and the
setup wiring). It describes the present code and hardware limits in detail, gives each item a design, the files to
touch and the tests that prove it, and lists the traps found while building this port. It needs no other context.
