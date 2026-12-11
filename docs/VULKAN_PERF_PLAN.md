# Vulkan performance plan

This is the working plan for closing the gap between PolyStrata's Vulkan engine and llama.cpp on the same card, and
for the remaining Vulkan work items. It follows the project rules: text or token ids are the gate, never raw logits;
the default path stays byte-identical; every measured number names the hardware; a feature that does not pay is
recorded as a measured negative, not hidden.

## Where we are

All numbers below are on the development card: **AMD Radeon RX 580 / RADV Polaris10, 8 GiB, 2026-12-02**, with the
card idle unless noted. The llama.cpp baseline is the current llama-swap entry
(`gemma-4-26b-a4b:Q4_K_M`, llama.cpp Vulkan b12916, f16 KV, `--n-cpu-moe 22`, MTP draft 2 guesses).

| Workload | llama.cpp | Our engine, fair | Our engine, upper bound |
| --- | ---: | ---: | ---: |
| 1,019–1,022-token prompt, `--prompt-batch 256` | **60.14 tok/s** | 19.61 tok/s (CPU misses, cross-prompt profile, after B+D) | 27.44 tok/s (same-prompt profile) |
| 1,022-token prompt, `--prompt-batch 32` | — | 14.41 tok/s | 20.53 tok/s |
| Decode, 128 greedy tokens | **20.38 tok/s** (MTP 73/107 accepted) | 7.98 tok/s (CPU misses, cross-prompt, AVX-512) | 10.66–11.56 tok/s (oracle same-prompt; the adaptive set is a measured negative) |

The all-GPU path is 14.71 tok/s prompt at batch 256 after D (13.44 before), and 6.34 tok/s decode. The CPU-miss tier
is the first real win: no expert weight crosses PCIe, and the compact x/output traffic is 0.3–0.6 GB a prompt against
35.1 GB (batch 256) / 170.9 GB (batch 32) of all-GPU expert gathers and copies.

The remaining cost after B and D (CPU batch-256 same-prompt, 37.24 s) is concentrated in:

- **The expert tier — 21.37 s (57%)**: the CPU products 6.65 s and the resident GPU work ~14.7 s. The AVX-512 kernel
  (B) cut the CPU product from 8.84 s; the compact shape gains 1.86–2.78x, the serial four-weight-row shape gains
  nothing (0.66–1.08x, the Q4_K/Q6_K dequantizer is still scalar).
- **The dense front + FFN — 14.20 s (38%)**: 5.97 s + 8.23 s after the group-32 tiling (D), down from 7.62 + 13.11 s.
  The grouped GEMM is instruction-bound (0.2–2.6 GB/s of weight traffic) and still one workgroup per row, 64 threads.
- **The gather — 4.12 s (11%)**, the attention 1.40 s (3.8%), the head 0.06 s.
- **MTP and the adaptive set are measured negatives.** C: 78.6–88.5% acceptance but 8–9% slower (the sequential verify
  forwards the same rows; the batched 4-row verify does not amortize; the draft costs 226 MiB of resident cache).
  A: the prompt-only hot set is 41–46% resident after a short prompt and the 5 GB preload costs 6–9 s (break-even
  ~300–500 decode tokens). Both stay opt-in/off.

## Goal and rules

Beat the llama.cpp baseline on the same card and prompt, or close the gap with measured evidence — never with an
unmeasured claim. Each step: opt-in until measured; the default path byte-identical; the four text goldens 4/4; the
CPU float differences judged by text/ids; the 7.5 GB VRAM ceiling; the phase table before and after; the card named.

## Workstreams, in order

### A. Adaptive decode hot set (small)

After the prompt prefill, the per-layer expert use of that prompt is known (the router readbacks already collected
for the CPU misses). Rank it and preload the resident cache with the top slots before the first decode token — no
second prefill. The same-prompt profile measured 10.66–11.56 tok/s decode vs the 7.23 cross-prompt, but that run
preloaded at load; the adaptive version pays the post-prompt copy (up to ~5.4 GB over PCIe, ~3.7 s at the measured
1.46 GB/s), so it must be measured net, not assumed.

Acceptance: 128/128 greedy and 64/64 sampled ids vs the all-GPU path; text goldens 4/4; the resident %, the preload
cost and the net decode time; the prompt unchanged; the profile built from the prompt's own picks.

### B. AVX2/AVX-512 CPU expert kernel (medium)

Vectorize the Q4_K/Q8_0/Q5_0/Q6_K dot products over the compact rows (the current `dot_row_x<1..4>` is scalar), keep
the scalar fallback, and keep the GGUF formulas exact. The CPU product is the largest single phase left in the
prompt and a large part of the decode.

Acceptance: SIMD vs scalar parity on synthetic and real slices (ulp/bit, with an explicit tolerance), the six-prompt
batch and 128/64 serial ids, the phase table, the thread sweep (32 measured best on the decode; the default 40 is
within 1.4%/6.6%), the text goldens.

### C. MTP with the CPU-miss tier (medium)

Revisit the W4 draft head once the CPU misses and the adaptive set are in: the draft's guesses, the batched verify
(whose missing experts can now go to the CPU), and the acceptance rate. llama.cpp's decode baseline includes 68%
accepted drafts; ours is not in the loop and the W4 batched verify was 15–21% slower on the all-GPU path.

Acceptance: the W4 matrix (frozen-baseline parity, oracle/corrupt, state parity at rejection, the ring-wrap control),
the text/ids; opt-in; no speed claim without measurement.

### D. Dense FFN and front (medium)

The prompt's dense FFN (13.11 s) and front (7.62 s) are now the second-largest cost after the experts. The grouped
GEMMs are scalar fp32 on Polaris (no DP4A/tensor cores); consider larger tiles/occupancy, the CPU for the dense FFN
(the host has AVX-512), or a mixed split. The text/ids gate and the phase table decide.

### E. Dynamic prompt hot set (optional)

The same-prompt prompt figure (23.39 tok/s) needs the prompt's picks before the prompt, i.e. a two-pass prefill. That
is only worth it for a repeated prompt or a warm conversation; measure the first pass's cost and keep it opt-in.

## Remaining W8 vision work

- The marker tokens and sequence (`<|image>`, one `<|image|>` per row, `<image|>`), the CLI/tool image request, and
  the encoder's 1.1127 GiB + work buffers reserved before the text expert budget.
- The one-picture, two-picture-with-text, follow-up and resume-after-picture runs; the row-limit refusal; image
  chunking above the 256-row batch capacity.
- The SVE accuracy gate (global cosine ≥ 0.999 against a llama.cpp tanh-GELU/PAD_NONE reference) is **NOT RUN**;
  no encoder accuracy claim is made until it is. The raw-embedding and SWA/full mask halves are done.
- W7 (multi-GPU) cannot be validated on this single-GPU box; it is documented as untested, not claimed.

## Order and validation

A → B → C → D, with E and the W8 remainder after; each is its own implementation + quality review. The default
all-GPU path and the four text goldens stay byte-identical throughout; every new path (CPU misses, adaptive set,
MTP, vision) is opt-in until the measurement supports otherwise. The measured negative results (the W3 prefetch, the
W4 batched verify, the all-GPU miss copies) stay in the docs as limits.

### Workstream D status (committed 2f3a0c0d5, approved 2026-12-02)

The grouped GEMMs' token group (`TOKENS`) is a specialization constant; the model uses **32 for Q4_K/Q8_0/F32 and 8
for Q6_K** (`--dense-tokens` overrides; the serial path never uses the grouped GEMM).  The experts' compact grouped
GEMMs keep the W1 group of 8 (the dense experiment only).  The Q6_K cap is measured: the V shape is 8.61/11.57/22.07
ms at groups 8/16/32 (n=256) and 1.32/1.37/2.37 at n=32; a group 16 for everything is 146.6 ms/layer at n=256
against the per-kind 32 choice's 114.4.

Dense microbenchmark (`--dense-bench N`, layer 0, real weights, Xeon 4210 + RX 580, 2026-12-02), n=256: Q 32.52 ->
22.52 ms (1.44x), K 16.10 -> 11.10 (1.45), V 8.61 -> 8.53 (1.01, group 8), O 37.33 -> 18.68 (2.00), gate 16.59 ->
11.35 (1.46), up 16.54 -> 11.38 (1.45), down 30.04 -> 29.30 (1.03), router 1.56 -> 1.52 (1.03); per layer 159.3 ->
114.4 ms (1.39x).  n=32: 19.51 -> 15.32 ms/layer (1.27x).  The per-shape times are one shared-card run; an
independent re-run measured O 57.91 ms and down 131.86 ms under contention (Q/K/gate/up/V stayed close), so the
per-shape magnitudes are not stable, while the group-32 direction is.  The weight bandwidth is only 0.2-2.6 GB/s: the kernel is
instruction-bound, and the group cuts the per-group scale decode and barrier reduction; the larger group does not
change any token's reduction order.

Prompt, 1,022 tokens, `--temp 0 --ignore-eos`, 32 CPU threads: CPU batch 256 same 42.94 -> 37.24 s (23.80 -> 27.44
tok/s), cross 58.56 -> 52.12 (17.45 -> 19.61); batch 32 same 53.67 -> 49.78 (19.04 -> 20.53), cross 75.08 -> 70.90
(13.61 -> 14.41); all-GPU batch 256 76.07 -> 69.49 s (13.44 -> 14.71).  The dense phases at batch 256 fall from
front 7.62 / FFN 13.11 s to 5.97 / 8.23 s.  The before/after ids and CPU-vs-all-GPU ids match; the six-prompt batch
test and 128/64 serial ids pass; default and CPU-mode text goldens 4/4.  `ctest` with model+mmproj: 25 passed, 3
draft/spec checks skipped, 1043.18 s; batch test 348 s, parity 492 s.  Remaining split after the change (CPU batch
256 same): experts **21.37 s (57%)**, dense front+FFN **14.20 s (38%)**, gather 4.12, attention 1.40, head 0.06.  The
next gain is the expert side; a per-tile workgroup mapping or a vectorized decode inside the grouped shader would be
the dense follow-up.  No VRAM change; the batch path is opt-in and the serial path is unchanged.

### Workstream C status (committed 365f1f50f, approved 2026-12-02; measured negative)

`--cpu-experts` now runs with `--spec`; the target's verify rows (sequential `forward` or `verify_batch`) use the same
CPU-miss tier, the draft's step and the accepted hidden/keep semantics are unchanged, and the draft's 226 MiB
reservation and the enlarged ring are kept.  The refusal is removed; the spec path remains opt-in.

Measured on the Xeon 4210 + RX 580, 2026-12-02, prompt "The capital of France is", `--temp 0 --ignore-eos
--cpu-threads 32`, 3 guesses:

| Arm | 64 tokens | 128 tokens | Acceptance | Verify | Draft | Cache |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| plain, no spec | 5.59 tok/s | 5.67 | - | - | - | 5368 MiB |
| spec sequential | 5.17 | 5.13 | 78.6% / 88.5% | 11.68 / 23.59 s | 0.70 / 1.34 s | 5140 MiB |
| plain, `--prompt-batch 32` | 5.31 | 4.98 | - | - | - | 5297 MiB |
| spec batched | 4.86 | 5.19 | 78.6% / 88.5% | 12.66 / 23.49 s | 0.51 / 1.18 s | 5071 MiB |

The MTP does **not** pay with the CPU misses.  The sequential verify forwards the same target rows as the plain
decode (it stops at the first mismatch), so the high acceptance buys no row saving; the draft's 226 MiB shrinks the
target's resident set (5140 vs 5368 MiB) and adds 36 CPU misses a position, and the draft steps add 0.70/1.34 s: 64
and 128 tokens are 8-9% slower.  The batched verify writes all T rows, 75/139 rows for 64/128 tokens (11-12 extra)
against the plain prompt-batch's 63/127; the CPU-computed extra experts are cheap, and at 128 tokens the batched arm
is 4.2% faster than the plain prompt-batch (5.19 vs 4.98) because the batch graph's per-row dense/attention work is
lower, but it is still slower than the plain serial decode (5.67).  The 32-token seed run: plain 6.39 vs sequential
5.36 (62.5% acceptance).  The W4 all-GPU baselines were 2.57 spec vs 2.55 plain sequential and 15-21% slower batched;
llama.cpp's 20.38 tok/s includes 68% accepted drafts.  Spec+CPU remains opt-in and is not claimed as a win.

The phase table (128 tokens): sequential spec 196 ms/position vs plain 176 ms: layer 37.8 vs 37.2, gather 8.4 vs 8.3,
experts 122.0 vs 116.8 (CPU products 113.6 vs 108.4 ms), head 7.8 vs 7.9, logits 8.8 vs 6.5, plus the draft 1.34 s.
Batched 128: 139 positions at 176 ms: front 7.5, attention 7.6, ffn 13.7, gather 4.6, experts 119.9 (CPU 112.9),
head 5.7; the plain prompt-batch was 202 ms/position.  The draft + CPU-miss auto process held **7,845,388,288 bytes
(7.31 GiB)**; the explicit 4000 MiB budget held 2058 + 4000 + 226 MiB (about 6.1 GiB).  The 7.5 GB ceiling is met.

W4 matrix with the CPU tier (explicit `--expert-vram-mib 4000` to give plain and spec the same resident set): oracle
64 tokens all accepted, corrupt 0/1/2 at 0.0/31.6/56.5% acceptance; every arm's ids and text match the plain decode.
The 32-token `--window-hashes` traces match row for row: 31 rows, 0 logits/hidden/ring hash differences for the
oracle and all three corrupt arms.  The 1107-token ring control at `--prompt-batch 32`: the oracle ring matches the
plain ids and the `--spec-no-ring` negative differs.  `-n 3` and `--ctx 20` truncation match; the CPU stop check
passes (44 rows, stop 106 at 44, ids 224 bytes); two oracle 32 runs have identical ids and rows; the 128 and 300-token
frozen runs match the plain decode.  `ctest` with model+mmproj+draft is **28/28** (all run), 1360.05 s; the new
`strata_vulkan_spec_stop_check_cpu` runs the stop check with `--cpu-experts` (82 s).

Remaining: the draft's 226 MiB cache cost, the sequential verify's lack of extra-row savings, the batched verify's
11-12 extra rows, the CPU share at the smaller cache, and no speed win.  Sampled acceptance and interactive
speculative turns remain out of scope.

### Workstream B status (committed dd7cb9e5b, approved 2026-12-02)

The Q4_K/Q8_0/Q5_0/Q6_K expert dot has an AVX-512 kernel: one weight row is dequantized once into a 32/256-float
block, then up to four activation rows are accumulated in 16 float lanes each (Q4_K/Q6_K and F32 too).  The three
public products (`cpu_expert_dot`, `cpu_expert_dot4`, `cpu_expert_dot_row`) dispatch through
`__builtin_cpu_supports("avx512f"/"avx512bw"/"avx512vl"/"fma")`; the scalar functions are exported and remain the
fallback for every other CPU.  The target attribute means the binary needs no `-march=native` and runs on a CPU
without AVX-512; no AVX2-specific kernel was added (AVX2-only CPUs take the scalar path).  The SIMD lane order is not
the scalar order: the tests compare SIMD against scalar at 2e-5 relative for the dots (no dot exceeded it) and 3e-4
for the full synthetic F32 expert (worst **2.75e-4 / 2478 ulp**, the 128-term down sum amplifying the per-dot
difference); the real Q4_K/Q8_0 slices are within **7.6e-7 / 1.0e-6** of the double reference.

Microbenchmark (`strata_vulkan_expert_cpu_test --bench`, synthetic blocks at the model's k, Xeon Silver 4210):

| Shape | Scalar | AVX-512 | Speedup |
| --- | ---: | ---: | ---: |
| Q4_K gate/up, 4 weight rows (serial dot4) | 15,584 ns (3,896 ns/row) | 14,402 ns (3,600 ns/row) | 0.66-1.08x (run-dependent; no real gain) |
| Q4_K gate/up, 1 weight row x 4 compact rows (batch) | 8,223 ns (2,056 ns/row) | 4,412 ns (1,103 ns/row) | 1.86x |
| Q8_0 down, 4 weight rows (serial dot4) | 3,650 ns (913 ns/row) | 2,136 ns (534 ns/row) | 1.71x |
| Q8_0 down, 1 weight row x 4 compact rows (batch) | 1,776 ns (444 ns/row) | 639 ns (160 ns/row) | 2.78x |

Prompt, 1,022 tokens, Xeon 4210 + RX 580 (scalar figures from the approved CPU tier; SIMD this tree):

| Configuration | Scalar | SIMD | CPU product |
| --- | ---: | ---: | ---: |
| batch 256, same-prompt profile | 43.69 s (23.39 tok/s) | 43.21 s (23.65) | 8.84 -> 6.34 s |
| batch 256, cross-prompt profile | 67.48 s (15.14) | 58.65 s (17.43) | 39.64 -> 31.92 s |
| batch 32, same-prompt profile | 60.57 s (16.87) | 54.23 s (18.85) | 25.71 -> 18.93 s |
| batch 32, cross-prompt profile | 90.69 s (11.27) | 76.11 s (13.43) | 59.01 -> 42.88 s |

At `--cpu-threads 32` the four prompt rows measured 23.77/17.45 (batch 256 same/cross) and 19.04/13.61 (batch 32),
CPU products 6.25/32.01 and 18.37/43.05 s, 0.2-1.4% above the 40-thread default.  The 128 greedy SIMD thread sweep is
8/16/20/32/40 = 5.05/6.70/7.23/7.98/7.83 tok/s (CPU 124.5/81.9/71.5/57.4/58.4 ms); 32 remains best. All-GPU remains 13.44 tok/s at batch
256 and 4.25 at batch 32. Decode with the cross-prompt profile: 128 greedy
7.40 -> 7.98 tok/s at 32 threads (7.30 -> 7.83 at 40); 64 sampled 7.52 -> 7.43 at 32 (within run variance; CPU
products 74.9 -> 69.7 ms) and 7.05 -> 7.35 at 40; decode CPU products 65.3/66.7 -> 57.4/58.4 ms. The six-prompt batch
test and the 128/64 ids match; CPU-mode text goldens 4/4; default goldens 4/4.

The SIMD gains are modest because the scalar dequantizer still dominates Q4_K/Q6_K (the serial dot4 shape is only
1.08x) and the CPU product overlaps the resident GPU submission at batch 256 (the same-prompt 8.84 s is mostly
hidden, so the wall moves 1%). The batch compact shape pays more (1.86-2.78x) and the batch-32 prompt wall gains
10-16%. Full `ctest` with model+mmproj 27/27 (25 passed, 2 skipped), 1060.32 s (batch 347 s, parity 514 s).
Remaining: an AVX2 kernel for older CPUs, a vectorized Q4_K/Q6_K dequantizer, and the dense FFN/front (workstream D)
for the rest.

### Workstream A status (committed 60a4e20d9, approved 2026-12-02; measured negative)

`--cpu-adaptive` (opt-in, needs `--cpu-experts`) now collects the prompt's own per-layer router picks during the
prefill, ranks them after the prompt, and preloads each layer's top `slots` before the first decode token.  The
preload skips slots whose expert is unchanged; the prompt time is unchanged because the preload runs after the prompt
and the decode wall includes it (the decode rate reported is the net rate).  `--expert-profile`, if also given, still
fills the cache at load so the prompt runs with the static set; the adaptive set replaces it for decode.  The model
test forces layer 1 to 100..107 and layer 2 to expert 5 for a 32-token prompt, checks the adaptive set placed them,
and the four ids match the serial path; the parity script has adaptive greedy/sampled cases.

Measured on the RX 580, 2026-12-02 (all-GPU this session; static cross-prompt is the fair profile; net = preload +
decode):

| Workload | All-GPU | Static cross | Preload | Adaptive net | Net tok/s | Steady tok/s | Decode resident |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 6-token prompt, 128 greedy | 5.90 tok/s | 7.30 | 6.25 s, 5.28 GB | 28.42 s | 4.50 | 5.73 | 41.1% |
| 6-token prompt, 64 sampled | 4.57 | 7.05 | 6.96 s, 5.28 GB | 17.18 s | 3.72 | 6.16 | 46.4% |
| 1,022-token prompt, batch 256, 128 greedy | - | 4.14 | 8.18 s, 4.98 GB | 37.46 s | 3.42 | 4.34 | 86.1% |
| 1,022-token prompt, batch 256, 512 greedy | - | 3.99 | 9.20 s, 4.98 GB | 126.51 s | 4.05 | 4.36 | 86.9% |

The adaptive set does **not** pay at 64/128 tokens.  After a 6-token prompt the 48 picks cover only 41-46% of the
decode, worse than the static cross profile, so even the steady rate is worse and the preload cannot be recovered.
After a 1,022-token prompt the set covers 86-87% and the steady decode improves by 5-9% (CPU products 43.9-50.2 ms
against 66-70 ms), but the 8.2-9.2 s preload makes 128 tokens a net loss; 512 was break-even to 1.3% better, so the
break-even is roughly 300-500 decode tokens.  The preload moved 4.98-5.28 GB at 0.54-0.84 GB/s (host gather plus the
per-copy barrier), slower than the 1.46 GB/s estimate.  The earlier 10.66-11.56 tok/s same-prompt figure was an
**oracle** profile built from the full 128-token decode run including the generated tokens; a prompt-only set cannot
contain the continuation's experts.  The flag stays off by default and is documented as useful only for a long prompt
followed by several hundred decode tokens.  The default path, the static profile path and the prompt time are
unchanged; adaptive VRAM is the same 7.30 GiB automatic (no device buffer).
