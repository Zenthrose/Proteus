# Benchmarks

Every number here was measured on this laptop with the binary built from `src/`
(`make -j8`). Each table names its date, backend and thread count. Numbers from
different tables are not comparable unless the knobs match; compare rows inside
one table.

## Current state (15 December)

The resident rows (1.3B, Gemma 4 E2B and the two LFM3 files) are from the
15 December 15:51 `tools/models.sh` run. The four streamed rows were measured
again on 15 December, 16:43-16:50, one model at a time on the adaptive-residency
build, with the same knobs and prompt plus `--diag`: one run each, 8 threads on
cores 0-11, greedy, 32 tokens of decode, one `-n 0` run for prefill and one
`-n 32` run for decode. The prompt is the same sentence (42 tokens for 1.3B and
Devstral, 41 for Gemma 4 E2B, Qwen3VL-8B and Qwen2.5-14B, 40 for Kimi-VL A3B, 39
for the two LFM3 rows). Raw rows: `bench/models-2026-12-15.tsv` for the resident
rows and `bench/models-2026-12-15-streamed-diag.tsv` for the streamed rows and
`--diag` fields. Two prefill columns, because the two clocks answer different
questions. The kernel clock is the prompt compute from the separate `-n 0` run;
on a streamed file it overlaps the disk read, whose wait is separate. The wall
clock is the `-n 0` status time and includes tokenization and time outside the
kernel and disk wait. The llama.app reference in §9 is still the 13-14 December
run; llama.cpp was not re-run today, so compare rows inside this table. Full
table and limits: §9. What failed: §8 and Appendix A. The image towers have
their own table in §9aj.

| model | how held | prefill tok/s (kernel) | prefill tok/s (wall) | decode tok/s | ms/token | RSS | what limits it |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 1.3B | resident | 114 | 39.6 | 26.5 | 38 | 2.0 GiB | kernel |
| Gemma 4 E2B | resident | 55.4 | 39.0 | 12.8 | 78 | 3.5 GiB | kernel |
| Qwen3VL-8B | streamed, partial resident, adaptive | 9.6 | 9.2 | 5.1 | 195 | 5.0 GiB | kernel; 90% of weight bytes from RAM, disk wait 0.08 s |
| Kimi-VL A3B | streamed, partial resident, direct cold | 12.7 | 8.5 | 2.9 | 343 | 6.4 GiB | kernel and hot-slice copies; disk wait 11% |
| Qwen2.5-14B | streamed, partial resident, adaptive | 7.2 | 6.3 | 0.41 | 2424 | 6.2 GiB | disk wait 53%, kernel 45% |
| Devstral-24B | streamed, partial resident, adaptive | 2.9 | 2.7 | 0.19 | 5215 | 6.5 GiB | disk wait 50%, kernel 49% |
| LFM3-Omni 2B Q8_0 | resident | 37.5 | 41.5 | 15.5 | 65 | 2.0 GiB | kernel |
| LFM3-Omni 2B F16 | resident | 16.4 | 21.3 | 5.4 | 184 | 3.5 GiB | kernel |

What moved since 14 December:

* **The three streamed dense files were re-measured on the adaptive build at
  16:43-16:50 (one run each).** Decode is 5.14 tok/s on the 8B (0.76 on
  14 December, 2.59 at 15:51), 0.41 on the 14B (0.33 on 14 December, 0.41 at
  15:51) and 0.19 on the 24B (0.20 on 14 December, 0.23 at 15:51). Prefill is
  9.6 kernel / 9.2 wall tok/s on the 8B, 7.2 / 6.3 on the 14B and 2.9 / 2.7 on
  the 24B. RSS is 5.0 GiB, 6.2 GiB and 6.5 GiB. Adaptive residency promoted 5,
  3 and 1 dense tensors (135, 114 and 90 MiB held) with no demotions.
* **Gemma 4 E2B decode rose from 8.9 to 12.8 tok/s** (+43%) and its time per
  token fell from 112 to 78 ms, while prefill stayed level at 55.4 kernel and
  39.0 wall tok/s. The 1.3B moved slightly up to 26.5 decode, 114 kernel and 39.6
  wall prefill tok/s (26.2, 108 and 37.5 on 14 December). The LFM3 files stayed
  close: Q8_0 15.5 decode and 41.5 wall prefill, F16 5.4 decode and 21.3 wall
  prefill.
* **Kimi-VL A3B was re-measured as a cold direct read at 2.9 tok/s (343 ms per
  token).** Its file was 0% in page cache at open (`direct`, `cold`). Prefill is
  12.7 kernel / 8.5 wall tok/s and RSS is 6.4 GiB. Its routed-expert slices
  filled 3323 MiB of the 3324 MiB hot budget; kernel is 55% of the 32-token run,
  disk wait 11% and `other` 34% (mostly hot-slice copies). The warm buffered run
  on 14 December reached 7.2 decode tok/s, so the page cache still decides much
  of this row.
* **The 8B default plan is now kernel-bound in the 32-token run.** It serves
  90% of weight bytes from RAM and 9% from cache, with only 0.69 GiB from disk
  and 0.08 s of disk wait. The file still streams and RSS is 5.0 GiB. §9's
  `--mem 11000` resident run (3.24 decode, 22.3 kernel prefill) is an older
  measurement and is not a row in this table.

How to read this table:

* The kernel column is the prompt compute clock, useful for kernel changes. The
  wall column is the `-n 0` status time and also holds tokenization and work
  outside the kernel and disk wait, so a short prompt on a small model spends
  most of that time outside the kernel: the 1.3B needs 0.37 s of kernel inside
  a 1.06 s run.
* The streamed rows still read the part of the file that is not resident on
  every token, or keep hot slices in RAM. The `--diag` table below splits the
  32-token run into kernel, disk wait and other time. In the new 8B run, disk
  wait is 0.08 s; the 14B and 24B spent 53% and 50% in disk wait. For Kimi the
  `-n 0` run had 4.06 s of disk io, 3.16 s of kernel and 1.35 s of disk wait
  inside a 4.73 s run.
* The two LFM3 files are fully resident; their rates are kernel-bound. The F16
  row keeps 3.5 GiB of RSS, all 39 prompt tokens are handled from memory, and
  prefill is 21.3 tok/s on the wall clock.

### Streaming diagnostics (`--diag`, 15 December 16:43-16:50)

The four streamed rows above were run with `--diag`, one model at a time, cores
0-11, 8 threads, greedy, the same prompt, one `-n 0` run and one `-n 32` run
per model. All four files used `O_DIRECT` and were 0% in page cache at open.
The shares are from the 32-token status line; prefill columns are from the
`-n 0` run.

| model | prompt tokens | prefill s (`-n 0`) | prefill tok/s (kernel / wall) | decode tok/s | ms/token | kernel / disk wait / other | resident / cache / disk bytes | disk GB/s | cache hit / miss | adaptive promoted (held / budget) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Qwen3VL-8B | 41 | 4.44 | 9.6 / 9.2 | 5.14 | 195 | 94% / 1% / 5% | 90% / 9% / 0% | 1.87 | 1028 / 30 | 5 (135 / 148 MiB) |
| Kimi-VL A3B | 40 | 4.73 | 12.7 / 8.5 | 2.91 | 343 | 55% / 11% / 34% | 87% / 0% / 13% | 1.72 | 0 / 1027 | 0 (3323 / 3324 MiB hot slices) |
| Qwen2.5-14B | 41 | 6.48 | 7.2 / 6.3 | 0.41 | 2424 | 45% / 53% / 2% | 45% / 2% / 52% | 1.60 | 544 / 7913 | 3 (114 / 129 MiB) |
| Devstral-24B | 42 | 15.72 | 2.9 / 2.7 | 0.19 | 5215 | 49% / 50% / 1% | 29% / 0% / 71% | 0.77 | 0 / 7792 | 1 (90 / 168 MiB) |

`disk GB/s` is the status line's bytes over read time; that read time is summed
over overlapped read jobs and can exceed wall time. `other` includes tokenize,
sampling and time outside the kernel and disk wait. For Kimi it includes the
copies into the hot-expert budget, and the 3323 MiB in the last column is routed
expert slices rather than adaptive whole tensors. Dense models promoted tensors
after two uses with real wait, capped at 128 MiB of copies per pass; no tensor
was demoted in these short runs. The default context fit was 15360 tokens on the
8B, 99840 on Kimi, 11520 on the 14B and 13568 on the 24B, with the default k/v
reservation capped at a quarter of the plan. Raw rows and fields:
`bench/models-2026-12-15-streamed-diag.tsv`.

## 1. Setup

| item | value |
| --- | --- |
| CPU | Intel Core i7-1365U, 12 logical CPUs (2 fast cores with SMT, 8 small cores) |
| L3 | 12 MB |
| RAM | 15.3 GiB total, no swap |
| Disk | NVMe. Buffered read 7575 MiB/s (page cache warm), O_DIRECT 1038 MiB/s |
| OS | Linux, x86-64 |
| Build | C11 + hand-written asm, `make -j8`, no `-march=native` |
| Backends | scalar, sse2, sse41, avx, avx2. avx512 compiles but this CPU cannot run it |
| int8 kernel | int8 activations for Q4_K on every backend, two levels, default on a dense model; `--no-int8` turns it off. A mixture of experts keeps the float kernel, `--int8-act` forces it (§7b) |
| Reference engine | llama.app 1.1.1-dev (llama.cpp build 13112), same machine, same files |

The machine was never idle. Other programs used one to three cores. One run can
land 6% above or below the next on a quiet day and 30% apart on `--bench`, so
every row here is a median of three or more runs unless it says "one run".

Knobs when a table does not say otherwise: chunk 16 MiB, batch 64 (a routed
streamed file takes the whole prompt up to 256, §9ac), greedy sampling, the
backend the CPU picks (avx2), the engine's own cache and resident rules, and one
prompt batch.

The block cache changed on 11 December: it now takes a quarter of the memory
plan instead of up to 4 GiB, and it is mapped lazily. A streamed run therefore
uses far less RAM, and reads more from disk. §6a measures both sides of that
trade. Tables §4, §5, §7, §8 and the §6 baseline come from the 10 December
build, so its 4 GiB cache sits behind their RSS column and behind the decode
rate of a streamed row. Compare a rate with another rate inside one table, not
across two builds.

## 2. Models in `Models/`

| file | arch | size | params | runs |
| --- | --- | --- | --- | --- |
| deepseek-coder-1.3b-instruct.Q4_K_M.gguf | llama | 0.81 GiB | 1.35 B | yes |
| gemma-4-E2B_q4_0-it.gguf | gemma4 | 3.12 GiB | 4.63 B | yes |
| Qwen3VL-8B-Instruct-Q4_K_M.gguf | qwen3vl | 4.68 GiB | 8.19 B | yes |
| Kimi-VL-A3B-Thinking-2506.i1-Q4_K_M.gguf | deepseek2 (MoE + MLA) | 9.82 GiB | 15.96 B | yes |
| Qwen2.5-Coder-14B-Instruct-Q4_K_M.gguf | qwen2 | 8.37 GiB | 14.77 B | yes |
| mistralai_Devstral-Small-2505-Q4_K_M.gguf | llama (mistral) | 13.35 GiB | 23.57 B | yes |
| gemma-4-E2B-it-mmproj.gguf | clip | 0.92 GiB | 0.48 B | vision projector only |
| mmproj-Qwen3VL-8B-Instruct-Q8_0.gguf | clip | 0.70 GiB | 0.58 B | vision projector only |
| LFM3-Omni-2B-Q8_0.gguf | lfm3 (conv + attention) | 1.72 GiB | ≈2 B | yes |
| LFM3-Omni-2B-F16.gguf | lfm3 (conv + attention) | 3.23 GiB | ≈2 B | yes |
| mmproj-LFM3-Omni-2B-F16.gguf | clip | 0.88 GiB | — | vision projector only |
| Kimi-VL-A3B-Thinking-2506.mmproj-Q8_0.gguf | clip | 0.58 GiB | — | vision projector only |

The six Q4_K_M language models are 82% Q4_K and 18% Q6_K, and the 1.3B also has
Q5_0 and Q8_0 rows. The two LFM3 files are Q8_0 and F16. The Q4_K and Q6_K
kernels decide the speed of most rows here; §9 measures the wider LFM3 rows.

The loader reads the tensors and metadata inside a file, not its arch name.
A dense block, per-head q/k norm, attention bias, tied output, a non-square q
matrix, mixture of experts, latent attention and per-layer token embeddings all
run. Fused q/k/v (`attn_qkv`) does not. `--inspect <file>` prints what a file
holds and whether this build runs it, for files that cannot run as well.

## 3. Method

* One process per row, greedy sampling, the same prompt for every row.
* `-n 0` gives the prompt time alone (`t0`), `-n 32` gives prompt + decode
  (`t32`). Then `prefill tok/s = prompt tokens / t0` and
  `decode tok/s = 32 / (t32 - t0)`, so start-up cost is never in the rate.
* Prefill numbers use a 41-token prompt (`tools/models.sh`) or a 44/46-token
  prompt (§5, §7), and each is one batch: the weights are read once.
* `weights: disk X GiB in N reads` in the `[proteus]` status line is real disk
  traffic;
  `RAM Y GiB in M blocks` is served from the resident copy or a cache hit.
  `disk io` and `disk wait` time only the first kind, so a resident run reports
  0 there and no disk bytes.
* Every run appends a row to `bench/models-<date>.tsv`: the two times, how the
  file was held (`resident` or `streamed`), the read path the engine used
  (`direct` or `buffered`), the backend and the RSS. A subset run (`ONLY=`) writes
  its own file, so it cannot overwrite a full day.
* `--no-batch`, `--no-batch3`, `--no-batch-q6`, `--logits-all`, `--no-overlap`,
  `--no-resident` and `--isa <name>` exist only to A/B the paths below.

## 4. Kernel numbers (`--bench`)

### 4.1 Plain float, one core

Median of three runs of `tools/bench.sh 3`, pinned to core 0:

| backend | dot GFLOP/s | matvec GB/s |
| --- | --- | --- |
| scalar | 12.1 | 21.2 |
| sse2 | 44.9 | 57.0 |
| sse41 | 43.1 | 58.1 |
| avx | 85.7 | 66.1 |
| avx2 | 85.2 | 69.5 |

avx512 has no row: the backend reports "not usable" on this CPU.

### 4.2 Quantized matvec, 5632x2048, GB/s of packed weight bytes

| backend | F16 | BF16 | Q4_0 | Q4_K | Q6_K | Q8_0 | Q5_0 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| scalar | 1.62 | 3.70 | 1.34 | 1.29 | 0.95 | 2.61 | 0.89 |
| sse2 | 7.17 | 13.93 | 3.12 | 3.45 | 4.11 | 6.17 | 3.75 |
| sse41 | 7.58 | 13.50 | 3.25 | 3.38 | 4.27 | 6.06 | 3.83 |
| avx | 6.79 | 14.88 | 3.90 | 4.00 | 4.58 | 7.51 | 4.40 |
| avx2 | 7.87 | 12.11 | 6.90 | 5.88 | 6.97 | 11.38 | 5.47 |

avx2 is 1.7x sse2 and 4.6x scalar on Q4_K. Each backend is one translation unit
with its own flags, so an old CPU never runs the new paths.

### 4.3 Several tokens on one read

Two tokens per read, 5632x8192 (bigger than L3), GB/s, and the gain per token:

| backend | Q4_0 | Q4_K | Q6_K | Q8_0 | Q5_0 | gain/token (Q4_K) |
| --- | --- | --- | --- | --- | --- | --- |
| sse2 | 2.37 | 2.47 | 3.04 | 4.77 | 2.80 | 49% |
| sse41 | 2.48 | 2.47 | 2.99 | 4.64 | 2.89 | 46% |
| avx | 3.23 | 3.13 | 3.76 | 6.17 | 3.69 | 56% |
| avx2 | 5.75 | 4.77 | 5.49 | 9.50 | 4.77 | 70% |

Four tokens per read, Q4_K only (avx2 is the only backend with this kernel):

| backend | 2 tok GB/s | 4 tok GB/s | gain/token |
| --- | --- | --- | --- |
| avx2 | 4.77 | 3.43 | 44% |

The four-token kernel is faster per read (3.43 GB/s at four tokens means 13.7
token-GB/s) but lower in GB/s than the two-token one, because it decodes more
tokens per byte.

### 4.4 int8 activations (AVX-VNNI)

5632x2048 Q4_K, one core:

| kernel | GB/s | against float |
| --- | --- | --- |
| float (avx2) | 7.79 | — |
| int8 (AVX-VNNI) | 12.99 | +67% |

The gain is instruction count: one `vpdpbusd` does 32 products, one `fmadd` does
8, and the float path must widen each 4-bit code to float first. Two fixes were
needed: four accumulators instead of one dependent add chain, and a vectorized
activation quantization (the pool calls one matvec per row block, and the scalar
form of that step cost more than the kernel saved).

That table is the one-level kernel. The default form now carries a second int8
level for the rounding residue of x: on the same row it measures 10.7 GB/s
(+38% over float) with max rel 3.45e-04 against the double reference, where the
one-level form above is 12.99 GB/s (+67%) at 4.15e-02. The branchless scale
unpack of §9c took the two-level form from 10.2 to 10.7 GB/s. The two-level
form runs by default on a dense model; a mixture of experts keeps the float
kernel (§7b).

## 5. End to end, every model and every backend

44/46-token prompt, 8 threads, greedy, median of three `-n 32` runs, avx2 unless
the row names another backend. 10 December build, whose block cache took up to
4 GiB: the RSS column of a streamed row is higher than a run today (§6a).

| model | backend | prefill tok/s | decode tok/s | s/token | read/token | RSS | held |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 1.3B | scalar | 7.4 | 2.84 | 0.35 | 0.80 GiB | 1.12 GiB | resident |
| 1.3B | sse2 | 30.1 | 9.07 | 0.11 | 0.80 GiB | 1.12 GiB | resident |
| 1.3B | sse41 | 29.5 | 9.41 | 0.11 | 0.80 GiB | 1.12 GiB | resident |
| 1.3B | avx | 28.6 | 9.76 | 0.10 | 0.80 GiB | 1.12 GiB | resident |
| 1.3B | avx2 | 33.1 | 13.79 | 0.07 | 0.80 GiB | 1.12 GiB | resident |
| 8B | scalar | 0.9 | 0.45 | 2.21 | 4.53 GiB | 2.68 GiB | streamed |
| 8B | sse2 | 3.1 | 0.65 | 1.53 | 4.53 GiB | 2.68 GiB | streamed |
| 8B | sse41 | 3.1 | 0.64 | 1.57 | 4.53 GiB | 2.68 GiB | streamed |
| 8B | avx | 3.1 | 0.64 | 1.57 | 4.53 GiB | 2.68 GiB | streamed |
| 8B | avx2 | 4.2 | 0.66 | 1.52 | 4.53 GiB | 2.68 GiB | streamed |
| 14B | scalar | 0.5 | 0.21 | 4.66 | 8.21 GiB | 2.91 GiB | streamed |
| 14B | sse2 | 1.4 | 0.28 | 3.57 | 8.21 GiB | 2.98 GiB | streamed |
| 14B | sse41 | 1.3 | 0.29 | 3.47 | 8.21 GiB | 2.98 GiB | streamed |
| 14B | avx | 1.5 | 0.27 | 3.75 | 8.21 GiB | 2.47 GiB | streamed |
| 14B | avx2 | 2.1 | 0.33 | 3.04 | 8.21 GiB | 2.91 GiB | streamed |
| 24B | sse2 | 0.9 | 0.17 | 5.84 | 13.41 GiB | 2.85 GiB | streamed |
| 24B | avx2 | 1.2 | 0.20 | 4.92 | 13.41 GiB | 2.88 GiB | streamed |
| 16B-A3B (Kimi) | avx2 | 3.4 | 1.06 | 0.94 | 1.87 GiB | 2.97 GiB | streamed |
| Gemma 4 E2B | avx2 | 12.9 | 6.44 | 0.16 | 1.40 GiB | 3.61 GiB | resident |

32 generated tokens plus the prompt, from the medians:

| model | total | tok/s |
| --- | --- | --- |
| 1.3B | 3.71 s | 8.6 |
| Gemma 4 E2B | 8.38 s | 3.8 |
| 8B | 59.0 s | 0.54 |
| 16B-A3B | 43.1 s | 0.74 |
| 14B | 117.9 s | 0.27 |
| 24B | 196.7 s | 0.16 |

A three-token answer, from prefill plus three decode steps:

| model | latency |
| --- | --- |
| 1.3B avx2 | 1.6 s |
| Gemma 4 E2B avx2 | 3.9 s |
| 8B avx2 | 15.0 s |
| 16B-A3B avx2 | 15.8 s |
| 14B avx2 | 30.0 s |
| 24B avx2 | 51.7 s |

What the table says:

* **Decode on a streamed model is set by the disk.** The 14B lands between 3.0
  and 4.7 s/token on every backend with no order by ISA, and the 8B between 1.52
  and 1.57 s/token. Sustained rate is 8.21 GiB / 3.04 s = 2.7 GiB/s, against
  1.18 GiB/s for one O_DIRECT stream in `--selftest`; three read slots plus a
  partly warm cache give the 2.3x.
* **Prefill is set by the kernel.** 44 tokens take 31.4 s on sse2 and 21.0 s on
  avx2, 1.5x the tokens per second. On the 24B it is 0.9 to 1.2 tok/s.
* **A resident model is set by compute.** The 1.3B has no disk work at all:
  2.84 tok/s on scalar, 9.07 on sse2, 13.79 on avx2.
* **RSS stays flat on a streamed model.** 2.9 GiB for the 13.35 GiB file,
  3.0 GiB for the 8.37 GiB one. A resident model costs its own file size.

### Kimi-VL (deepseek2, MoE + MLA)

Decode reads 1.87 GiB per token, not the 9.82 GiB file: the router picks 6 of 64
experts per layer and the cache keeps the ones that repeat. Grouping the prompt
tokens by expert, so one pass reads only the experts that some token chose,
changed prefill a lot:

| 41-token prompt | time | weight bytes read |
| --- | --- | --- |
| one token at a time | 52.3 s | 42 GiB |
| grouped by expert | 12.8 s | 8.5 GiB |

The latent attention cache holds 576 values per position per layer (127 MB at
2048 ctx), not a k and a v per head. The router follows deepseek v3: the bias
only picks the experts, the bias-free score is the weight, the top 6 weights are
normalised, then scaled by 2.446.

The weight chunk follows the model: a routed file gets 2 MiB, a dense file
16 MiB. Kimi, 8 decoded tokens, 4 threads, same prompt and the engine's own
cache (1728 MiB):

| chunk | time | tok/s | disk read | cache hit / miss |
| --- | --- | --- | --- | --- |
| 16 MiB | 10.14 s | 0.79 | 14.74 GiB | 262 / 266 |
| 8 MiB | 9.90 s | 0.81 | 14.45 GiB | 513 / 275 |
| 4 MiB | 8.50 s | 0.94 | 14.03 GiB | 960 / 267 |
| 2 MiB | 8.25 s | 0.97 | 13.66 GiB | 1865 / 414 |
| 1 MiB | 10.69 s | 0.75 | 13.50 GiB | 3740 / 845 |

A smaller chunk holds more blocks in the same cache, because an expert block is
about 1.6 MiB and a 16 MiB slot was almost all empty. Below 2 MiB the read count
(28415 at 1 MiB against 21198 at 2 MiB) costs more than the hits gain. The text
is byte for byte the same at every chunk size.

The size now follows the disk as well as the model. `ws_pick_chunk()` reads 12 MiB
of the file before the weights are opened, and keeps 2 MiB for a routed file on a
fast disk (this machine's NVMe, where the table above was measured), or 8 MiB
when the measured rate is under 300 MB/s, on the reasoning that a seek costs more
than the cache hits a smaller chunk wins. That slow-disk value is not measured:
the next run on the FX-8350 should report it. `--chunk` still overrides.

### Gemma 4 E2B

Resident, so 89% of its time is the kernel and the disk does nothing. Its decode
is fast per token because the tied output matrix is the token embedding, which
sits in the same buffer. Five things in that file differ from the other models:
the k/v of the last 15 layers come from earlier layers of the same attention
type (18 for sliding, 19 for global), v goes through a weightless norm, the
softmax scale is 1, the layer scalar multiplies the output after the per-layer
input is added, and logits are capped at 30.

## 6. Per-model baseline, fixed knobs

This is the reference point for every engine change: 4 threads, cores 0-3, the
backend the CPU picks (avx2), the engine's own cache and resident rules, greedy,
a 41-token prompt, 32 decoded tokens. Measured on 10 December 2026, median of
three repeats, `tools/models.sh 3 32`. Raw rows: `bench/models-2026-12-10.tsv`.
The table was taken with the float Q4_K kernel, before int8 activations became
the default on 12 December: a dense model is about 6% faster now on the 14B, and
level on the 1.3B and the 8B (§7b). Re-run `tools/models.sh 3 32` to move it.

The two LFM3 rows joined on 13 December with the same knobs (`ONLY=lfm3 sh
tools/models.sh 3 32`), raw rows in `bench/models-2026-12-13-partial.tsv`. The
41-token text encodes as 39 tokens in that vocabulary. The F16 file's plan holds
3306 MiB of its 3.23 GiB and streams the rest, and that counts as resident here.

| model | held | prefill tok/s | decode tok/s | ms/token | RSS |
| --- | --- | --- | --- | --- | --- |
| 1.3B | resident | 46.6 | 12.80 | 78 | 966 MiB |
| gemma-4-E2B | resident | 13.6 | 5.45 | 183 | 3.5 GiB |
| qwen3vl-8B | resident | 7.8 | 2.29 | 437 | 4.9 GiB |
| kimi-vl-a3b | streamed | 4.5 | 1.35 | 741 | 4.2 GiB |
| qwen2.5-14B | streamed | 3.3 | 0.43 | 2337 | 4.2 GiB |
| devstral-24B | streamed | 1.9 | 0.25 | 3988 | 4.3 GiB |
| lfm3-omni-2b-q8 | resident | 32.0 | 11.27 | 89 | 2.0 GiB |
| lfm3-omni-2b-f16 | resident | 8.8 | 4.03 | 248 | 3.5 GiB |

Read it this way: the models that fit in RAM are bound by the kernel, the
streamed rows are bound by the disk. Prefill follows the kernel on every row,
including the streamed ones, because the 41-token prompt is one weight pass. The
F16 LFM3 row is the one where that pass leaves memory idle: §9 splits its
prefill into 45 ms per token of kernel and the file read.
These rates are lower than §5 for the same files because §5 used 8 threads on a
quieter machine.

Vision towers, one 384x384 image, one run each. "rows" is how many image rows
the tower makes, and the text model sees that many positions, so a tower that
makes more rows does more work.

| tower | rows | seconds | rows/s |
| --- | --- | --- | --- |
| gemma4v | 64 | 5.39 | 11.9 |
| qwen3vl | 144 | 24.87 | 5.8 |
| kimivl | 196 | 40.28 | 4.9 |

### 6a. Re-check on the 11 December build

Same knobs as §6 (4 threads, cores 0-3, 41-token prompt, 32 tokens). 1.3B and
14B: three runs; kimi and 24B: one run. The only engine change that touches
these rows is the memory plan: a smaller block cache, mapped lazily.

| model | held | prefill tok/s | decode tok/s | RSS |
| --- | --- | --- | --- | --- |
| 1.3B | resident | 48.3 to 50.0 | 17.9 to 18.5 | 967 MiB |
| qwen3vl-8B | streamed | 9.1 | 0.71 | 1.46 GiB |
| kimi-vl-a3b | streamed | 4.6 | 1.34 | 695 MiB |
| qwen2.5-14B | streamed | 4.7 to 4.8 | 0.34 to 0.35 | 1.39 GiB |
| devstral-24B | streamed | 2.4 | 0.22 | 1.52 GiB |

Against §6: the 14B keeps 0.34 instead of 0.43 tok/s and drops from 4.2 GiB to
1.39 GiB of RSS, kimi drops from 4.2 GiB to 695 MiB, and the 24B reads 0.22
tok/s at 1.52 GiB instead of 4.3 GiB. That is the trade: a smaller cache means
more disk reads per token, and on a disk-bound model that costs about 20% of
decode. The 1.3B is resident, so the cache does not touch it, and prefill is
one pass over the file on every row: the higher numbers in those two columns
are a quieter machine, not the plan.

The 8B is the one row that changed shape, not just rate. On 10 December its
4.68 GiB file was held whole (2.29 tok/s, 4.9 GiB). The plan now holds a file
whole only when it is at most half of the plan, and on this machine that half is
about 3 GiB, so the 8B streams: 1.46 GiB and 0.71 tok/s. It saves 3.4 GiB and
costs 3.2x of decode. On a machine with more free RAM, `--mem` raises the plan
and the file stays whole again.

To measure a change, run the same command and compare against the baseline file:

```
sh tools/models.sh 3 32 --compare bench/models-2026-12-10.tsv
```

Three repeats take about 25 minutes on this machine, mostly the 14B and 24B
rows. One repeat (`1 32`) takes about 8 minutes and is enough to see a change
larger than the 6% spread.

### 6b. Block cache above the plan's quarter (12 December)

The plan gives the block cache a quarter of the total, so a `--cache` request
was cut to that share: a request for 4000 MiB was served as about 1600. A size
the user names now goes past the quarter. It stays inside three limits: the
plan left after the resident share, the file size, and the memory free now. A
tenth of the plan stays for the k/v cache.

Same 41-token prompt, 8 tokens, defaults (10 threads, int8 on), three
interleaved runs per setting:

| model | cache | disk per token | disk wait | wall | k/v tokens |
| --- | --- | --- | --- | --- | --- |
| 14B | about 1600 MiB | 8.0 GiB | 14.05, 13.71, 13.81 s | 31.74, 31.80, 31.87 s | 12800 |
| 14B | 4000 MiB | 6.7 GiB | 11.42, 11.22, 11.21 s | 28.48, 28.16, 28.37 s | 6400 |
| 8B | about 1600 MiB | 4.1 GiB | 5.54, 5.64, 5.64 s | 14.89, 15.33, 15.40 s | 17152 |
| 8B | 4000 MiB | 3.1 GiB | 5.14, 5.29, 9.26 s | 13.78, 13.92, 17.75 s | 8448 |

The 14B wait falls by 2.5 s, 18%, and the wall by 3.4 s, 11%. Its disk read
falls from 64.2 to 53.5 GiB per 8 tokens. The 8B falls less, 6% on two runs,
and one run lost 4 s to a disk that was still writing back the 14B cache; its
read falls from 32.6 to 24.8 GiB. RSS rises from 1.36 to 3.48 GiB on the 14B
and to 3.31 GiB on the 8B, because a cache slot is committed by its first read.

Two limits show in the 14B row. The cache covers offsets below its own size,
so 4000 MiB of a 8.37 GiB file is half the file: 1312 blocks hit and 548 miss.
A cache of 8.5 GiB would hold it all, which is over the resident rule, so the
plan would rather hold such a file whole (`--mem`). And the k/v cache falls
from 12800 to 6400 tokens, because the two shares come from one total.

## 7. What was tried, and what it gave

Prefill only, one 46-token prompt (14B: 44), 8 threads, three rounds with the
starting mode rotated. Positive change means the new path is faster.

| change | 1.3B (resident) | 14B (streamed) | kept |
| --- | --- | --- | --- |
| batched Q4_K prompt path, 8 tokens per weight decode | 1.33 s -> 1.24 s, +7% | 17.97 s -> 15.46 s, +14% | yes |
| three weight rows live, four tokens per tile | 1.32 s -> 1.17 s, +11% | 14.10 s -> 11.17 s, +21% | yes, default |
| Q6_K in the batch path, 8-token tile | 1.42 s -> 1.33 s, +7% | 13.04 s -> 11.69 s, +12% | yes |
| Q6_K three-row tile | 1.32 s -> 1.18 s, +11% | 14.11 s -> 9.94 s, +30% | yes, default |
| output matrix once, for the last token (`--logits-all` off) | 1.08 s -> 1.05 s, none | 10.61 s -> 10.02 s, +5.6% | yes |
| resident copy instead of the block cache | 2.90 -> 13.79 tok/s, 4.8x | 0.66 -> 2.36 tok/s, 3.6x | yes |
| keep small matrices on one thread (`MH_POOL_MIN_BYTES`) | 13.29 s -> 3.71 s wall for 32 tokens | Kimi prompt kernel 12.40 s -> 5.60 s, wall 19.6 s -> 12.8 s | yes |
| int8 activations (then `--int8-act`, one level) | 9.69 -> 9.83 tok/s, none | 0.28 -> 0.31 tok/s, +8%, kernel -18% | yes, two levels, dense only |
| block cache above the plan quarter (`--cache 4000`) | n/a, resident | disk wait 13.8 -> 11.2 s, wall 31.8 -> 28.3 s, +11% | yes, on request |

The batched path won less than expected, and the numbers say why: the 2/4-token
kernels already decode one weight block once for several tokens, so most of the
sharing was there. What is left is one multiply per weight per token, which no
sharing removes. The wide feed-forward planes of the 14B spread the fixed cost
of a row over more weights, which is why it gains more than the 1.3B.

The resident copy wins because the block cache is direct-mapped by offset, and
the small tensors in these files evicted each other: with a whole-file cache the
1.3B had 96 hits against 5580 misses in 32 tokens. One buffer has no replacement
policy to get wrong. The cost is RSS equal to the file size, which is why the
rule is "at most half of the memory plan", not "always".

### 7b. Kernel variants by model shape (11 December)

One setting decided whether a matvec went to the thread pool: a block smaller
than 2 MiB stayed on the calling thread, for every model. The model's own matvec
shape decides it better. Same 41-token prompt, 8 tokens, 4 threads; "before" is
the 2 MiB rule, "after" is the profile's value and the table names the variant
each model gains from.

| model | shape key | before, 2 MiB | after | change |
| --- | --- | --- | --- | --- |
| DeepSeek-Coder-1.3B | dense, head 128 | 1.67 s | 1.60 s, 128 KiB | -4% |
| gemma-4-E2B | dense, head 512 | 4.41 s | 4.10 s, 512 KiB | -7% |
| Kimi-VL | routed | 9.22 s | 9.29 s, 2 MiB | same rule |
| Qwen3VL-8B | dense, head 128 | 17.44 s | 17.48 s, 128 KiB | none |
| Qwen2.5-14B | dense, head 128 | 41.62 s | 39.08 s, 128 KiB | -6% |
| Devstral-24B | dense, head 128 | 61.54 s | 56.97 s, 128 KiB | -7% |

The first four rows are medians of three runs (Kimi and the 8B: two; Kimi keeps
the same rule, so its two rows show the spread, about 1%). The 14B and 24B are
one run each. Both are disk bound, so their direction is not settled; the
largest changes are on the two resident models, where the kernel is the run.

The 1.3B and gemma move in opposite directions. The key is the width of a head:
a 128-wide head gives many rows per block, so the pool earns its wake-up, while
a 512-wide head gives q/k/v blocks that are slower split than run whole. A
routed model keeps 2 MiB because its expert rows are 1.4 to 1.7 MB.
`MH_POOL_MIN_KB` pins the value, so any row above can be repeated.

The prompt tile threshold (`g_batch_min`, the slice length at which the 8-token
tile replaces the pair or quad kernel) was measured the same way, with a 6-token
prompt and one token out, medians of three:

| model | tile at 4 tokens | tile at 8 tokens |
| --- | --- | --- |
| DeepSeek-Coder-1.3B | 0.29 s | 0.27 s |
| gemma-4-E2B | 0.54 s | 0.54 s |
| Kimi-VL | 1.48 s | 1.41 s |
| Qwen3VL-8B | 3.26 s | 3.19 s |

No model gains from the lower threshold, so the profile keeps 8 for all of
them.

#### Threads follow the machine (12 December)

The default was a fixed number per model shape (8 for a dense model with narrow
heads, 2 for a routed one or a wide head). That number is a property of the
machine, not of the model: a 6-cpu laptop, a 24-cpu server and a `taskset` of
4 cpus each need a different count, and the affinity mask already carries it.
The profile now returns 0, which means "every cpu that exists", and
`ws_set_threads` reads `sched_getaffinity` instead of the count of online cpus.
A request above the mask is clamped, so the pool never starts a thread with no
cpu to run on.

| mask | threads |
| --- | --- |
| all 12 cpus (this chip) | 8 (2 fast + 6 small) |
| `taskset -c 0-5` | 4 |
| `taskset -c 0-3` (2 cores, 2 threads each) | 4 |
| `taskset -c 0-1` | 2 |
| `taskset -c 0` | 1 |

After the mask, two rules of the chip apply: one thread per physical core, then
three small cores per fast core. On this chip that is 2 fast cores plus 6 small,
so 8. A 12 December change took the second thread of each fast core out of the
automatic count: it gave 4 fast threads and the same 6 small, and that mix was
8% slower than one thread per core (§9m). The cap counts fast *cores*, not fast
threads, otherwise each hyperthreading thread would buy three more small cores.
An explicit `--threads` above the core count still asks for those threads, so
`--threads 12` keeps 12.

Same 8-token pass, kernel seconds, 3 runs, before and after:

| threads | before | after |
| --- | --- | --- |
| 8 | 0.58, 0.45 | 0.55, 0.59, 0.58 (the default now lands here: 2 fast + 6 small) |
| 10 | 0.53, 0.48 | 0.55, 0.59, 0.58 (4 fast + 6 small) |
| 12 | 0.84, 0.77 | 0.80 (only when asked for) |

#### int8 activations on every ISA (11 December)

The Q4_K kernel used int8 activations only on a CPU with AVX-VNNI, and only for
one token. It now exists on every backend, the prompt tile included, and each
backend answers for its own instruction set through `i8_ok`: before this change
`ws_matvec.c` asked for `avx_vnni`, so a 128-bit CPU could never reach its own
kernel.

Same model, same 8 tokens, one backend at a time, kernel seconds, medians of
three runs (`--int8-check` reports the error of the VNNI object only, so it
cannot compare backends: these are end-to-end passes):

| backend | instruction | float | int8 | change |
| --- | --- | --- | --- | --- |
| avx2 | `vpdpbusd` (VNNI) | 0.48 | 0.45 | +7% |
| sse41 | `maddubs` + `madd`, 128-bit | 0.72 | 0.59 | +22% |
| avx | `maddubs` + `madd`, 128-bit | 0.83 | 0.78 | +6% |
| scalar | plain C | 3.26 | 3.19 | +2% |
| avx512 | 512-bit, dot stays 256-bit | not run | not run | - |

On these short passes the float path is not the whole cost, so the per-backend
standing is what matters: the 128-bit backends gain the most, because their
float kernel spends more per weight. On one row with one token in cache the VNNI
dot is 12.99 GB/s against 7.79 GB/s for float (section 4.4), and plain C has no
such edge: an integer multiply-add costs what the float form costs.

The AVX-512 row is empty on purpose: this machine has no AVX-512, so the kernel
is compiled and its ISA check runs, but no number was taken. Its dot stays 256
bits because the two halves of a 64-byte code vector carry two different
sub-block scales, and building a 16-lane scale vector per pair costs more than
the wider dot saves.

End to end, 41-token prompt, 8 generated tokens, default threads, kernel seconds
(median of two runs each):

| model | float | int8 | change |
| --- | --- | --- | --- |
| DeepSeek-Coder-1.3B | 1.06 | 1.10 | -4% |
| gemma-4-E2B | 4.24 | 4.23 | 0% |
| Qwen3VL-8B | 11.14 | 8.45 | +32% |
| Kimi-VL-A3B | 5.84 | 4.82 | +21% |
| Qwen2.5-14B | 20.94 | 16.49 | +27% |

A small model that lives in RAM does not gain: its kernel is not the critical
path there. The three models that stream gain a quarter.

Accuracy kept the kernel opt-in until 12 December. The gate is the one the q8
latent cache uses: top-1 must match and the top 100 logits must stay under 2e-2.
The table below is the record of that time; the two-level form in this section
now holds the gate on every dense model and is the default.

| prompt, characters | top-1 | max rel. error, top 100 | gate |
| --- | --- | --- | --- |
| 24 (the tile does not run below 8 tokens) | same | 0.00e+00 | pass |
| 99 | same | 2.54e-02 | fail |
| 132 | same | 1.84e-03 | pass |
| 9, sse41 | same | 4.2e-03 | pass |
| 9, avx | same | 7.6e-02 | fail |

So it was a flag at that time. Both ideas it names were built on 12 December:
one step per 16 values, and a second int8 level for the rounding residue of x.
The second level is the default now; the gate table and the Kimi failure are
further down in this section.

#### Prompt tile on int8: measured, not selected

The int8 tile is there (`--int8-tile` runs it), and it lost on a 179-token
prompt.

| model | float tile | int8 tile |
| --- | --- | --- |
| DeepSeek-Coder-1.3B | 2.11, 2.09, 2.94 s | 2.95, 2.75, 2.79 s |
| Qwen3VL-8B | 16.34, 15.76, 16.25 s | 20.55, 16.26, 19.39 s |

This is the third shape of the same result (BENCHMARK.md 8): the scale of a
group in the tile is `d*sub*step`, and `step` belongs to the token, so it cannot
be hoisted out of the token loop. Every token pays a multiply and a broadcast
per group on top of its own `vpdpbusd`, and that costs more than the block
decode it shares. The prompt path keeps the float tile. The row kernel, where
there is no tile to share, is where int8 wins.

#### Small cores that join a chunk

The class split gives a small core a third of the rows of a fast core. That
answer was still short: asking for more threads than 2 fast + 6 small made the
pass slower, because the extra small cores share one L3 and one memory path.
Same 41-token prompt, kernel seconds, three runs:

| threads asked | before the cap | after the cap |
| --- | --- | --- |
| 8 | 0.55, 0.57, 0.57 | 0.53, 0.56, 0.55 |
| 10 | 0.67, 1.08, 1.10 | 0.59, 0.59, 0.54 (runs 8) |
| 12 | 0.83, 0.77, 0.76 | 0.62, 0.73, 0.72 |

The pool now keeps at most three small cores per fast core (`MH_SMALL_CAP`
pins the number), so `--threads 10` on this chip runs eight threads. Twelve
threads still means twelve: that is two per core, a deliberate request.

#### Prompt slice width

`MH_BATCH_MAX` was 64 tokens per prompt slice for every model. Same 179-token
prompt, 2 tokens out for the first four rows and 1 for the last two; each cell
lists every run.

| model | slice 32 | slice 64 |
| --- | --- | --- |
| DeepSeek-Coder-1.3B | 5.58, 6.68 s | 6.60, 6.56 s |
| gemma-4-E2B | 14.80, 14.82 s | 14.85, 15.02 s |
| Kimi-VL | 28.29, 33.74 s | 23.17, 25.48 s |
| Qwen3VL-8B | 39.50, 35.05 s | 34.53, 39.13 s |
| Qwen2.5-14B | 64.96 s | 61.86 s |
| Devstral-24B | 109.78 s | 104.40 s |

#### Thread count

The thread count was the last setting that served every model. The first sweep
said two threads were never slower, which was wrong for a reason worth keeping:
the pool split the rows by cpu clock, and on this chip the small (E) cores run
three times slower while their clock is only 1.3x lower (4.8 against 3.8 GHz).
The split therefore gave the small cores far too many rows, and every pass waited
for them. Eight threads on one 1.3B weight pass (`MH_POOL_DEBUG=1` prints the
picked cpus and their shares):

| split | cpus | shares | one pass |
| --- | --- | --- | --- |
| by clock | 0,2,4,5,6,7,8,9 | 0.15 x2, 0.12 x6 | 0.29 s |
| `taskset -c 0-7` | 0,1,2,3,4,5,6,7 | 0.14 x4, 0.11 x4 | 0.13 s |

The fix: `ws_set_threads` classes the cpus by their clock and weights a small one
at 0.33 of a fast one instead of 0.79, so the shares come out 0.25 on a P core
and 0.08 on an E core. The same pass at 8 threads fell from 0.29 s to 0.15 s;
2, 4 and 8 threads now give 0.21, 0.17 and 0.15 s. A measured calibration burst
was tried first and removed: on this machine its shares jumped between runs (cpu
0 came out at 0.08 in one run and 0.20 in the next), because the desktop work
moves the clocks while it runs. `MH_SMALL_CORE` pins the ratio; 0.33 was the best
of five values tried.

With that split the thread count follows the model again. Medians of three runs,
same 41-token prompt and 8 tokens, seconds (lower is better), measured before the
split fix unless marked:

| model | 2 threads | 4 threads | 8 threads |
| --- | --- | --- | --- |
| DeepSeek-Coder-1.3B | 1.54 | 1.98 | 1.67 |
| gemma-4-E2B | 4.22 | 4.21 | 4.22 |
| Kimi-VL | 9.32 | 9.57 | 9.58 |
| Qwen3VL-8B | 16.32 | 17.31 | 16.83 |
| Qwen2.5-14B | 34.02 | 37.05 | 34.65 |
| Devstral-24B | 55.32 | 58.23 | 54.98 |

That table was measured with the clock split, so it says what the old engine
did, not what the kernel can do. After the class split, same runs (3 runs each):

| model | 2 threads | 8 threads |
| --- | --- | --- |
| DeepSeek-Coder-1.3B | 1.47 s | 1.43 s |
| gemma-4-E2B | 8.40 s | 9.66 s |
| Kimi-VL | 14.19 s | 14.05 s |
| Qwen3VL-8B | 16.64 s | 16.07 s |

On the whole run the difference is small for three of the four: the load and the
file read cover it. The isolated one-pass numbers above are where the split
shows: 0.21 s at 2 threads against 0.15 s at 8. gemma is the one model that
clearly loses at 8 (13%), so the shape decides it: `mh_profile_threads` returns
8 for a dense model with heads up to 128 wide and 2 for a routed model or a
wider head; `--threads` still overrides and `MH_THREADS` pins the default for a
measurement. The 14B and 24B were not re-measured; both stream from disk, so the
kernel is a small part of their time.

The one-pass measurement also shows the cost of the old split plainly: 0.29 s
from twelve cores against 0.13 s for the same eight pinned to 0-7 (four P
threads and four E cores). Even with the class ratio the eight-thread pass stops
at 0.15 s, so six E cores together still give less than their share of the
work suggests; a calibration on the real kernel, or a cap on how many small
cores join a chunk, is the next step if that gap matters.
`MH_POOL_DEBUG=1` prints the cpus and shares of any run.

The 64-token slice reads the file once per 64 tokens, so it wins where a run is
one pass over the weights: Kimi by 22%, the 14B and 24B by 5%. A 32-token slice
never won clearly. The 1.3B looks 7% better at 32, but its runs at one setting
spread wider than that (5.58 to 6.68 s), so I do not count it. gemma and the 8B
are flat. Every model measured keeps 64, and the width is now per model
(`g_batch_max`, `MH_BATCH_MAX=<n>` to repeat a row) so a future shape can
change it without a rebuild. The setting is now per model and printed, so a future shape can change it
without touching the kernel. The 14B and 24B were not measured here: a short
prompt still reads the whole file, so the disk hides the kernel.

## 8. What failed, and why

### Wider prompt tiles (code removed)

| tile | 1.3B | 14B | why it lost |
| --- | --- | --- | --- |
| 64 rows, block decoded to float once, accumulators in memory | 1.35 s vs 1.30 s | 15.74 s vs 15.67 s | the extra accumulator traffic ate the decode it saved |
| 12 rows, all accumulators in registers | 1.34 s vs 1.33 s | 14.90 s vs 14.37 s | 2.25 instead of 2.375 uops per token per 8 weights: at most 5% |
| two weight rows live, six tokens per tile | 1.43 s vs 1.27 s for 8 tokens | 13.19 s vs 15.42 s for 8 tokens | won only when the weights streamed, so it needed a second kernel and a rule |

A wider tile only shares the weight decode, which is 0.75 of 2.375 uops per
token, so it can win at most 5%. Sharing the x load instead (two or three weight
rows live) is worth 11% to 21%. That is why the three-row tile stayed and the
wider ones went.

### int8 in the batched tile (first removed, now back and opt-in)

Tried again at eight tokens a row on 11 December: it still loses on a long
prompt (7b, "Prompt tile on int8"). The kernel is back because it is the only
way to measure the question again, and `--int8-tile` selects it. Its first form
quantized the whole prompt again in every row block, and a matvec has about 80
row blocks, so that form was never a fair test: §9l gives the prepared form and
its numbers.

| 4 rounds, rotated | float tile | int8 tile |
| --- | --- | --- |
| 1.3B, resident | 1.12, 1.24, 1.42, 1.49 s (1.33) | 1.83, 1.83, 1.92, 2.68 s (1.88) |
| 14B, streamed | 9.87, 10.83, 11.01, 16.86 s (11.0) | 24.42, 24.84, 24.98, 25.11 s (24.9) |

The float tile decodes a block of weights once for four tokens, and the row
scale `d*sc` is one vector built once per row. In the int8 tile the scale is
`d*sc*dx`, where `dx` belongs to the token, so it cannot be hoisted: every token
pays a multiply and a broadcast per group on top of its two `vpdpbusd`, and four
tokens of that cost more than the shared decode it removed. The int8 kernel
keeps its place at one token, where there is no decode to share.

### The logit gate: one step per 16 values, or a second int8 level

The single-level kernel with one step per 32 values missed the 2e-2 gate once
(8B, a 99-char prompt). Two forms came next, both behind an env switch
(`MH_I8_COLS=16`, `MH_I8_LEVELS=2`), and both were measured on 6 prompts for each
of three models. The error below is the worst logit difference as a fraction of
the largest logit of that step, over the top 100 logits.

| model | 32 values, 1 level | 16 values, 1 level | 32 values, 2 levels |
| --- | --- | --- | --- |
| 1.3B | 1.52e-02 | 8.21e-03 | 7.85e-05 |
| 8B | 2.09e-02 | 1.41e-02 | 1.32e-04 |
| 14B | 1.30e-02 | 9.20e-03 | 3.55e-05 |

gate 2e-2. Worst case over 18 prompt\(\times\)model pairs: 32/1 failed on the 8B
(2.09e-02), 16/1 passed with 30% left (1.41e-02), 32/2 passed with a factor of
150 in hand (1.32e-04). Top-1 matched the float path on all 54 rows, and the
greedy text was the same on every row. Those three rows were measured before the
steps were fixed at 1/128, which is why their errors are below the current ones.

The same gate on the three models that were left out of the first table, and a
re-run of the first three, all with the current form (two levels, step2 =
step1/128), 6 prompts each, one model at a time:

| model | tokens | file | worst top-100 error | over gate 2e-2 | top-1 | text |
| --- | --- | --- | --- | --- | --- | --- |
| 1.3B | dense | Q4_K_M | 6.57e-05 | no | same | same |
| 8B | dense | Q4_K_M | 1.46e-04 | no | same | same |
| 14B | dense | Q4_K_M | 7.15e-05 | no | same | same |
| devstral 24B | dense | Q4_K_M | 1.72e-03 | no | same | same |
| Kimi-VL-A3B | mixture of experts, latent attention | i1-Q4_K_M | **8.51e-02** | **yes, 4.3x** | same | same |
| gemma-4-E2B | dense | Q4_0 | 1.56e-02, Q4_0 tile | no | same | same |

gemma-4-E2B is Q4_0 with Q6_K, so it holds no Q4_K tensor. Its row is the Q4_0
tile, measured on the same six prompts (§9q).

Kimi fails the gate. The worst prompt is "What is 17 times 4?" at 8.51e-02, and a
second prompt reaches 3.16e-02. Both int8 runs and both float runs of that prompt
repeat to 0.00e+00, so the gap is the int8 import and not run-to-run noise. The
second level does help there (one level 1.22e-01, two levels 8.51e-02, one step
per 16 values 7.45e-02), but not enough. A mixture of experts is the likely cause:
6 of 64 experts are chosen per token, so a small change in the router logits picks
a different set, and the row then differs by far more than the weight rounding
would explain. Top-1 and the greedy text stayed the same on all six prompts, so
the model still answers as before, but the gate is not met.

### Kimi: which plane, and why no plane rule works

`MH_I8_SKIP=<substrings>` holds named planes on the float kernel, so one plane at
a time can be tested. Two of the failing prompts:

| planes on the float kernel | "What is 17 times 4?" | "Explain what a cache does" |
| --- | --- | --- |
| none (two levels) | 8.51e-02 | 3.16e-02 |
| `ffn_gate_exps` | 2.13e-03 | 2.34e-02 |
| `ffn_up_exps` | 3.39e-03 | - |
| `ffn_down_exps` | 8.48e-02 | - |
| `ffn_gate_inp` (the router) | 8.51e-02 | - |
| `attn_` | 4.14e-02 | 1.03e-03 |
| `attn_`, `ffn_gate_exps` | 7.31e-02 | 1.68e-02 |
| `attn_`, `ffn_gate_exps`, `ffn_up_exps` | 3.49e-04 | 1.95e-04 |

The router is not the cause: holding it in float changes nothing. The last row
passes both prompts, but the row above it shows why it cannot be a rule: adding
`attn_` to the float set moved the first prompt from 2.13e-03 to 7.31e-02, so the
error does not fall as more planes are made exact. The model amplifies a small
change in a way that no per-plane choice controls. The second level cannot fix it
either: with one large value in a 32-value group the step is set by that value,
and step1/128 still leaves the small values coarse, which is why one level
(1.22e-01) and two levels (8.51e-02) differ by only a third.

So the decision for a mixture of experts is the float Q4_K kernel, taken from the
model's metadata (`m->is_moe`) in `fwd_init`, not from a plane or file name:

| Kimi-VL-A3B | gate | kernel seconds, 3 runs |
| --- | --- | --- |
| default (float for this model) | 0.00e+00 | 3.95, 4.58, 4.60 |
| `--int8-act` | 8.51e-02 | 4.40, 4.24, 4.19 |

The speed is the same either way (best 3.95 against 4.19, median 4.58 against
4.24), so the gate is held for no measurable time on this model. The answer is
set in `fwd_init` and not in the loader because a vision tower is a second model
in its own file: a load there would overwrite the text model's answer. Dense
models keep the two-level form, and `tools/golden.sh` stays 6 of 6 with Kimi on
the float kernel.

One row of 5632 values against 2048 rows, `--int8-check`, GB/s:

| float | 32/1 | 16/1 | 32/2 |
| --- | --- | --- | --- |
| 7.31 | 11.55 (+58%) | 10.73 (+38%) | 9.66 (+24%) |

The 16-value step builds one scale vector per group, the same as the 32-value
step, so it keeps most of the speed. The second level needs two dpbusd, two cvts
and two fmAs per group, so it gives back a third of the win.

#### The two steps are now fixed at 1/128

The first version of the second level searched the residue for its own largest
value and built a second scale vector per group. That was the wrong shape for a
narrow row. Now step2 = step1/128, which gives two things at once:

1. the row loop builds the second scale from the first with one multiply, not a
   vector of four multiplies and a broadcast;
2. q2 = round(x*128/step1) - 128*q1, because 128*q1 is a whole number and
   rounding does not move under a whole shift. So the residue search is gone, and
   so is the second amax pass in the quantiser. |q2| <= 64, so it always fits.

The error in the op check went from 1.63e-04 to 3.45e-04 (gate 6e-2). One row of
5632 values measured 9.47 GB/s just after the change and 10.21 GB/s later the
same day, against a float kernel of 7.66 to 7.78 GB/s in the same commands: the
machine drifts by more than the change, so only the direction is recorded. On the
8B and 14B the wall time is the same as before, so the change is about the narrow
row, which is where the old form was paid for.

#### The 1.3B was a measurement fault, not a kernel fault

The earlier table said the two-level form cost 40% on the 1.3B. That was wrong.
The three modes were run one after the other, not side by side, and the machine
drifted during the sequence: the float kernel itself went from 1.01 s to 1.49 s
between two rounds with no change to the binary. With the modes interleaved in
one round, and the best of the round taken, the gap disappears.

41-token prompt, `-n 8`, default 10 threads, kernel seconds, modes interleaved in
each round, one model at a time:

| model | rounds | float best / median | 32/1 best / median | 32/2 best / median |
| --- | --- | --- | --- | --- |
| 1.3B | 5 | 0.97 / 1.41 | 1.00 / 1.30 | 0.95 / 1.31 |
| 8B | 3 | 9.34 / 9.54 | 8.96 / 9.52 | 9.65 / 9.66 |
| 14B | 3 | 19.33 / 19.73 | 17.40 / 18.07 | 18.23 / 18.51 |

So the second level costs nothing measurable on the 1.3B or the 8B, and about
2% against one level on the 14B, where it still gains 6% over float. The 8B shows
no gain on this run because the weights were warm in the page cache; the earlier
run pulled them from disk and showed 9.21 s for the same form.

Decision: the two-level kernel is the default. It held the gate on every prompt
of the four dense models (worst 1.72e-03) and left the greedy text of all six
golden models unchanged (`tools/golden.sh` 6 of 6, also after the 1/128 change).
Kimi, a mixture-of-experts model, misses the gate at 8.51e-02 with the same
top-1; that failure is recorded above and is the open item. The 16-value step also
held 6 of 6 golden text but only 30% of gate headroom, and `MH_I8_COLS=16` showed
one golden model changing text during this work, so it stays a switch.
`MH_I8_LEVELS=1` gives the old form. `--no-int8` keeps the float kernel.
`MH_I8_CHECK_W` and `MH_I8_CHECK_R` set the width and the row count of the op
check, so a narrow row like a 1.3B one can be measured directly.

### The second int8 level on every backend

The AVX-VNNI object had the two-level form first. The same form now sits in the
128-bit header (`fused_i8_sse.h`, used by sse41 and avx), in the avx512 object
and in the scalar object, so a cpu without AVX-VNNI gets the same accuracy. Each
kernel keeps its own cpu check: `mh_i8s_levels()` for sse41 and avx (no
instruction beyond the backend's own set), `mh_x512_entry_ok()` for avx512
(cpuid and xgetbv), and `s_i8_levels()` for scalar. All of them answer 2 except
the scalar backend, which answers 1 and so keeps the float kernel by default (see
below). `mh_i8_form()` in `simd/common.h` is the
one place that reads `MH_I8_COLS` and `MH_I8_LEVELS`, so one switch moves them
all.

One 5632x2048 row, `--isa <name> --int8-check`, best of 5, GB/s of weight bytes:

| backend | float | two levels | form 2 vs float | one level | form 1 vs float |
| --- | --- | --- | --- | --- | --- |
| scalar | 1.66 | 0.85 | -49% | 1.70 | +2% |
| sse41 | 4.38 | 5.66 | +29% | 7.79 | +78% |
| avx | 5.10 | 5.46 | +7% | 7.65 | +43% |
| avx2 (VNNI) | 7.63 | 9.10 | +19% | 12.05 | +65% |
| avx512 | - | - | - | - | - |

Error of the same check against the double reference, worst relative over 256
rows: scalar 1.80e-04, sse41 and avx 1.74e-04, avx2 1.63e-04. One level on the
same rows is 4.15e-02 on every backend. So the second level gives a factor of
about 230 on the accuracy, on all of them.

The scalar kernel is the one case where the second level loses to float: it does
twice the integer work with no vector unit, so 0.85 against 1.66 GB/s. One level
there is 1.70, so the default on that backend is the float kernel: `s_i8_levels()`
answers 1, and `ws_matvec` keeps the float kernel unless `--int8-act` asks for
the int8 one, which then runs the one-level form (1.70 GB/s, error 4.15e-02,
inside the 6e-02 gate). `MH_I8_LEVELS=2` still asks for the two-level form, which
is the 0.85 row above.

The avx512 kernel is compiled but could not be run: this machine reports no
avx512f, so the row above is empty and that backend is unverified.

End to end on the 8B, 41-token prompt, `-n 8`, kernel seconds, 2 runs:

| backend | float | two levels |
| --- | --- | --- |
| sse41 | 15.36, 17.82 | 17.98, 18.16 |
| avx | 16.44, 18.54 | 16.60, 17.69 |
| avx2 | 10.13, 10.17 | 9.74, 9.21 |

The sse41 and avx rows sit inside their own spread or slightly behind the float
path, even though one int8 call is faster in the op check: on this model the
kernel is not the only cost, and the second level doubles the quantised
activation and the group work. Only the avx2 backend shows a gain end to end.

The greedy text of the 1.3B and the six golden models is the same with the
two-level form on sse41, avx and avx2 as with the float kernel.

### int8 activations at 8 threads

| threads | float tok/s | int8 tok/s | change |
| --- | --- | --- | --- |
| 1 | 3.86 | 4.31 | +12% |
| 2 | 6.63 | 7.77 | +17% |
| 4 | 6.36 | 6.16 | -3% |
| 8 | 7.09 | 7.41 | +5% |

1.3B, 16 tokens per row. The win is only where the kernel is on the critical
path. At 8 threads on the small model it is not, and two of the four rows sit
inside the run-to-run spread.

### Shared int8 activation preparation

The pool split one matvec by rows, so every worker quantized the same activation
vector again. The kernel now takes a prepared form and `--no-int8-prep` keeps the
old path for A/B. Both give the same numbers (`--int8-check` prints
`prepared vs per-call: 0.00e+00`), and the speed does not move:

| threads | prepared | per-worker | paired ratio, median |
| --- | --- | --- | --- |
| 2 | 7.80 tok/s | 8.38 tok/s | 0.996 (0.842 to 1.022) |
| 8 | 8.66 tok/s | 8.54 tok/s | 1.002 (0.923 to 1.122) |

The quantization of a 5632-wide vector costs 1.1 to 1.3 us against 528 to 580 us
for one int8 call, so it can be at most 1.7% of a worker's share. The prepared
path stays because it removes duplicated work and gives identical numbers, not
because it is faster.

### Reading overlap off

`--no-overlap` on the 14B was 10% slower, with the io counter lower and the wait
twice as high. That is inside the 6% band plus drift, so only the direction is
worth keeping.

### Eight threads on a small matrix

The routed expert matrices are 1.4 to 1.7 MB. Splitting one across eight threads
costs more in hand-off than it saves. The pool now keeps work below 2 MiB of
rows on one thread, which cut the Kimi 41-token prompt from 19.6 s to 12.8 s
(§7).

### 8 threads against 1, 2 and 4, 1.3B prefill

| threads | total | kernel | prefill tok/s |
| --- | --- | --- | --- |
| 1 | 2.65 s | 2.40 s | 19.9 |
| 2 | 1.77 s | 1.51 s | 32.2 |
| 4 | 2.36 s | 2.04 s | 22.8 |
| 8 | 3.03 s | 2.64 s | 17.1 |

Two threads beat eight on the small resident model: a 16 MiB chunk against a
12 MB L3 makes the threads fight for the same cache, and the reads come from the
page cache at 7.6 GiB/s, so there is little work to share. On the 14B the same
pass took 20.9, 27.7 and 20.8 s with 2, 4 and 8 threads, no trend this machine
can resolve. The default stayed at 8 threads on that evidence. The three-run
sweep over every model (§7b) settled it the other way: two threads were never
slower, so the profile now gives 2 when the caller passes no `--threads`.

### A 216-token prompt

Same prompt repeated five times, avx2, `-n 1`, earlier build:

| model | batches | prefill s | prefill tok/s | drop from 44 tokens |
| --- | --- | --- | --- | --- |
| 1.3B | 4 | 12.1 | 17.9 | -34% |
| 14B | 4 | 111.1 | 1.94 | -26% |
| 24B | 4 | 182.6 | 1.18 | -26% |

Prefill throughput falls about 30% at 216 tokens: the prompt spans four batches,
so each batch pays a fresh pass over the cache and the L3 working set does not
stay hot between batches.

### What one token of cache costs (from the model, not the file)

The k/v footprint comes from the model's own widths: a latent plus a rope key
per layer for deepseek2, or a k row plus a v row for the others. `--inspect`
prints it.

| model | per token | tokens per GiB |
| --- | --- | --- |
| Kimi-VL (deepseek2) | 60.8 KiB | 17260 |
| gemma-4-E2B | 84.0 KiB | 12483 |
| Qwen3VL-8B | 288.0 KiB | 3640 |
| Devstral-24B | 320.0 KiB | 3276 |
| Qwen2.5-14B | 384.0 KiB | 2730 |
| DeepSeek-Coder-1.3B | 384.0 KiB | 2730 |

This is the number that decides the context, not the file size. On this laptop
the plan gave the k/v cache 5124 MiB, so Kimi opened at 86272 tokens instead of
its 131072 and printed the line that says so. Before this change the turn ran
until the cache could not grow, then failed.

The same number decides whether a compressed cache is worth its error. Kimi's
row is a 512-value latent plus 64 rope values, so a q8 latent would take it from
60.8 to about 32.8 KiB per token and double the tokens one GiB holds. The
trigger is the model, not the file: use the compressed store when the float
cache at the model's own limit does not fit the plan's k/v share. The store is
not in the tree yet; the reference check and the golden files are its gate.

### q8 latent k/v cache (deepseek2)

Kimi's float cache at its own 131072 tokens needs 7776 MiB, and the plan gives
the k/v cache about 5200. The latent row is 512 values, so it is stored as int8
with one float scale per 32 values; the 64 rope values stay float. A token costs
21.9 KiB against 60.8 (`--inspect` prints both), so the full context fits: 47798
tokens per GiB.

Float against q8, same 33 token prompt, one token generated, greedy, 4 threads;
`--logits-dump` on both runs and `tools/logit_cmp.py`:

| check | result |
| --- | --- |
| top-1 token | same |
| top-10 logits, max rel | 2.1e-03 |
| top-100 logits, max rel | 7.4e-03 |
| all logits at least 10% of the largest | 6.1e-02 |

The limit is 2e-2 on the top 100, because those are the logits a sampler can
pick from. The 6.1e-02 tail starts at rank 1000 and below, where the relative
error of a small logit says little; the tool prints it for the record.

Two variants were dropped. One scale for the whole 512 value row gave 1.3e-01
on the same check: the largest value sets the step for every value in the row.
Blocks of 16 gave 1.5e-01, worse than 32, so the error is not a smooth function
of precision: a slightly different latent can change the attention weights or
an expert choice, and the output jumps. Blocks of 32 stay.

Not measured: a long context. The error grows with the number of stored
positions, so the 33 token gate is the best case, not the worst.

### Read path: page cache against O_DIRECT

The read path used to be O_DIRECT for every file the plan would not hold whole.
The page cache is the better path for a file that fits in free memory: it is
DRAM speed and costs no RSS. Same 8-token run, 4 threads, greedy:

| model | file | O_DIRECT | page cache |
| --- | --- | --- | --- |
| Kimi, routed | 9.82 GiB | 0.95 tok/s | 1.17 tok/s, 2.06 warm |
| 14B, dense | 8.37 GiB | 0.25 tok/s | 0.16 tok/s |

The rule is now: a routed model whose file fits in memory goes through the page
cache, everything else uses O_DIRECT. Size alone does not decide it. The 14B is
smaller than Kimi and still loses on the page cache, because a dense model reads
all 8.37 GiB per token and evicts its own read-ahead. Kimi reads 1.7 GiB of its
9.8 GiB per token, so the cache keeps the rest. Warm means the file was already
read once; the first run after a cold cache is the 1.17 row. The page cache
holds reclaimable bytes, so it costs no RSS of this process and cannot start the
OOM killer.

### Read-ahead depth: two chunks against four and six (code removed)

The store keeps one chunk under compute and two on the device, each with its
own buffer and its own reader thread. The 43% wait looked like a queue that
empties, so a ring of up to six chunks was built and measured: same 41-token
prompt, 8 tokens, three interleaved runs per depth.

| model | wait at 2 chunks | at 4 | at 6 |
| --- | --- | --- | --- |
| 14B | 14.10, 18.21, 14.25 s | 14.36, 14.57, 13.88 s | 14.57, 13.61, 13.71 s |
| 8B | 5.65, 10.42, 5.57 s | 6.01, 5.85, 6.04 s | 5.89, 6.03, 5.85 s |

The wait did not fall, and the 8B rose by about 0.3 s. Bytes and rate do not
change with the depth: the 14B reads 64.23 GiB in every run and spends 52 s
inside pread against a 31 s wall, so the device is already saturated. A deeper
queue only adds staging memory (112 MiB at six) and threads. Two chunks stay.
The wait follows the bytes a token reads, not the depth: it falls only when a
token reads fewer bytes (§6b, block cache) or the file is held in RAM (§6).

### Keyed block cache (code removed)

The cache put a block in slot `off / chunk`, and it cached only offsets below
`cache_bytes`. On a 9.8 GiB file that means only the first 1.7 GiB of the file
could ever hit. A hash key with CLOCK replacement was tried so that any block
could stay, wherever it sits. It lost every hit and changed the text:

| run | hits | misses | disk | reply |
| --- | --- | --- | --- | --- |
| direct map, 16 MiB chunk | 262 | 266 | 14.74 GiB | baseline |
| keyed, CLOCK, 16 MiB chunk | 0 | 1332 | 16.96 GiB | changed |

Two causes. One token touches about 166 blocks against 108 slots, so CLOCK
evicts the whole set before the next token asks for it again. And a matvec keeps
three blocks live (one computing, two read ahead), while a key is written only
when a read settles. Two of the three could therefore claim the same free slot,
and one read overwrote the bytes of the other. A retry needs a pin for every
live block and a cache larger than one token's set. At 1.7 GiB neither is worth
it; the 2 MiB chunk rule in §5 gets the hits with no new policy.

## 9. Against llama.cpp

llama.app 1.1.1-dev (build 13112, commit 0a59041a3), same 41-token prompt, 32
tokens, 8 threads, no GPU, quiet machine, and its own `-st` timings for prefill
and decode. Ours: three runs per row, one at a time, median; the 8B runs with
`--mem 11000` so that it is resident.

**Prefill here is the kernel clock from the run line (`kernel X s`), not the wall
clock.** The wall clock of a `-n 0` run also holds the model open, the plan and
the resident copy, and that start-up is larger than the prompt work on every
row. llama.cpp reports prompt eval alone. Dividing our wall time by the token
count mixed the two and made the gap look two to three times wider than it is;
the numbers in the previous version of this table (1.3B 32.8, E2B 17.0, 8B 7.5,
14B 6.5, 24B 3.6) were built that way. Start-up is now its own column.

| model | how held | start-up | ours prefill | ours decode | llama prefill | llama decode | prefill gap | decode gap |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1.3B | resident | 0.76 s | 105 tok/s | 26.9 tok/s | 303.7 tok/s | 28.5 tok/s | 2.9x | 1.06x |
| Gemma 4 E2B | resident | 0.30 s | 30.4 | 8.3 | 230.9 | 12.4 | 7.6x | 1.49x |
| 8B | resident, `--mem 11000` | 2.63 s | 22.3 | 3.24 | 74.1 | 5.0 | 3.3x | 1.54x |
| Kimi-VL A3B | streamed, buffered | 0.14 s | 19.4 | 0.99 | 27.8 | 11.1 | 1.43x | 11x |
| 14B | streamed | 0.45 s | 6.3 | 0.33 | 27.4 | 2.7 | 4.3x | 8.3x |
| 24B | streamed | 0.47 s | 3.5 | 0.20 | did not load | did not load | — | — |

Prompt tokens: 41 or 42 for the dense models, 38 for Kimi, 22 for the two LFM3
rows (a chat prompt; see their own section below). Start-up is the `other`
time in the same run. On the streamed rows the kernel clock includes the file
read, which runs inside it: the 14B shows 6.48 s of kernel and 6.35 s of io in
the same run.

* **Decode on a file that fits is 1.1 to 1.5 times behind llama.cpp.** On the
  1.3B the two are level, 26.9 against 28.5 tok/s. The int8 activation kernel is
  the default on a dense model since 12 December, and the eight-row prompt tile
  (§9s) took the weight traffic of a prompt down.

  The 8B row needs `--mem 11000` to be resident, and that flag is what makes the
  3.24 a decode rate at all. With the default memory plan the same file streams,
  and the same settings give 0.71 tok/s, 1412 ms per token, 1871 MiB of RSS and a
  13.1 tok/s prefill (wall clock, startup included). That is the median of three
  runs of `ONLY=8B THREADS=8 CORES=0-7 sh tools/models.sh 3 32` on 13 December.

* **A streamed row is behind by the disk, and the 11x on Kimi is not the expert
  path.** 14 December, the §9 prompt, 32 tokens, 8 threads, median of three:
  0.99 tok/s (`ONLY=kimi THREADS=8 CORES=0-7 sh tools/models.sh 3 32`, the row
  in the table above). The TSV records that run as `streamed, buffered`: the plan
  picks the page cache when the file fits the free room with a 3 GiB margin (§6).
  The same prompt at 16 tokens on 13 December gave 0.60 tok/s
  cold, 0.73 on the next run and 0.71 on the third. Kimi reads 24.55 GiB for those
  16 tokens, 1.53 GiB per token, and its io time is 19.8 to 25.9 s against 9.4 s
  of kernel. The 24.55 GiB read does not fit the page cache on a machine with
  15.3 GiB of RAM, so a second run only recovers what the first pass left in
  memory. Forcing the int8 kernel on the mixture of experts (`--int8-act 1`, not
  checked for answer quality) moved the kernel from 9.4 to 8.6 s and the rate
  from 0.71 to 0.76: the remaining gap is the read, not the arithmetic. That is
  also why this row moves between 0.60 and 1.14 tok/s across runs.

* **Prefill is 1.4 to 7.6 times behind, not 9 to 14.** Kimi is closest at 1.43x.
  The 1.3B is 2.9x, the 8B 3.3x, the 14B 4.3x, and Gemma 4 E2B is the worst at
  7.6x.

* **The prompt kernel is at 45 to 58% of this machine.** The 1.3B kernel moves
  109 GFLOP in 0.40 s, or 273 GFLOP/s; the 8B moves 656 GFLOP in 1.84 s, or 357
  GFLOP/s. This CPU measured 614 GFLOP/s with eight threads on float FMA, so
  the kernel uses half the machine at best. That is where the prefill gap
  lives, not in the instruction set:
  the CPU has AVX2 and FMA and nothing wider, and llama.cpp runs the same
  instructions on it.

* **Start-up is larger than the prompt on every row that fits.** 0.76 s of the
  1.3B run and 2.63 s of the 8B run happen before the prompt dot product starts.
  This is what a short prompt mostly measures, and it is why the wall figure was
  low.

* **The 24B is still the row llama.cpp cannot run.** It needs the 13.35 GiB file
  in RAM, and the load fails on this laptop every time: `llama_server exited with
  code 1` after the memory filled. This engine ran the same file at 3.5 prefill
  and 0.20 decode tok/s with 2.9 GiB of RSS.

The experiments behind the rows above are kept in order in Appendix A, after
§11.

### 9b. Where a resident model's decode time goes (12 December)

1.3B, 41-token prompt, 144 tokens, int8 default, one run per thread count. The
prompt is 41 tokens, so a short run is mostly prompt processing and reports too
little: an earlier table with 16 tokens gave 5.52 to 12.55 tok/s where the same
runs at 144 tokens give the numbers below. Kernel is 91 to 96% of the wall.

| threads | tok/s | weight GB/s |
| --- | --- | --- |
| 1 | 8.90 | 8.4 |
| 2 | 11.17 | 10.6 |
| 4 | 14.13 | 13.4 |
| 6 | 14.75 | 13.9 |
| 8 | 15.05 | 14.2 |
| 10 | 15.30 | 14.5 |

Ten threads give 1.7x what one thread gives, so the pool adds little past four
threads. Clocks are not the limit: at 8 threads the P cores hold 4520 MHz and
the small cores 3399 MHz, against a 20 W package limit.

A three-line read test on the same machine moves a 1 GiB buffer at 19.1 GB/s on
one thread and 37.3 GB/s on eight. So the memory can feed the kernel at 37 GB/s
and the kernel uses 14.5 of it, 39%. Llama.cpp's 29.9 tok/s on this file is
about 26 GB/s, 70% of the same memory, so the kernel and the pool are the
difference, not the machine (BENCHMARK.md 9).

Alone, the same kernel is much faster than in the model: `--int8-check` with
`MH_I8_CHECK_W`/`R` gives 10.3 GB/s at 2048x5632 and 2048x200000, 10.5 at
5632x2048 and 10.7 at 5632x200000, on one cpu. Size does not change it, so the
kernel body is not what holds the model back; the pass around it is. The model
runs 189 matvecs per token through the pool, and ten threads then give 1.7x the
rate of one, where the memory allows more.

The per-op split of the same run: ffn gate+up 33%, ffn down 28%, qkv 26%, attn
out 9%, logits 4%. Attention takes 35% of the kernel for about a seventh of the
weight bytes, so a part of the gap is also per-matvec cost on the small planes.

A second reading of the same question: the 14B through the page cache. Two
runs each, 8 tokens, `--buffered --cache 0`: 0.13 and 0.12 tok/s against 0.25
streamed, and 0.24 on the 8B against 0.54. On this laptop the desktop keeps
about 4 GiB and the 8.37 GiB file cannot stay resident in the cache, so the
page cache loses its read-ahead and the read falls to 0.6 GiB/s. The rule in
§8 stays: a file the plan cannot hold uses O_DIRECT.

### 9c. The int8 row loop: scale unpack and prefetch (12 December)

Two changes, measured on one cpu with `--int8-check` and a 230 MB matvec
(`MH_I8_CHECK_R=200000`), three runs each:

| change | int8 GB/s | kept |
| --- | --- | --- |
| eight branchy scale and min calls per block | 10.05, 10.11, 10.21 | baseline |
| one branchless unpack of all eight (`mh_q4_k_scales8`) | 10.70, 10.74, 10.68 | yes, +5.7% |
| the same, with two rows prefetched ahead | 10.12 | no, -5% |
| the same, with eight rows prefetched ahead | 10.02 | no, -6% |

The prefetch loses: the row loop already walks the weights forward and the
hardware prefetcher covers that stream, so the extra loads only add work. The
scale unpack wins because the branch ran eight times per 256 weights, and the
new form lets the compiler keep the eight values in registers.

The change is in every backend that has the kernel: avxvnni, avx512, the shared
sse41/avx header and the scalar path. The sse2 backend has no int8 kernel, so it
is not touched.

On the model the gain is below the noise: the 1.3B at 144 tokens gives 14.75 to
15.30 tok/s, and repeats of one build already spread by 5%, which is wider than
the 2% a 5.7% kernel gain would show. The kernel is 39% of what the memory can
stream, so the pool and the 189 matvecs per token are the larger term (§9b).

### 9d. Two rows per pass in the int8 kernel (12 December, code removed)

The pool gives only 1.7x what one thread gives, so the next attempt was to put
two rows in one pass of the AVX-VNNI int8 row loop: two rows mean two streams
of independent loads inside one worker. Measured with `--int8-check`:

| row loop | 2048x5632 | 5632x200000 |
| --- | --- | --- |
| one row, four accumulator chains | 10.32 | 10.71 |
| two rows, four chains each | 9.46 | 9.61 |
| two rows, two chains each | 9.70 | 9.72 |

Both two-row forms lose about 8 to 10%. Eight accumulator registers plus the
step temporaries do not fit, and the compiler spills; two chains per row fill
the gap only partly. The one-row loop is already close to the memory it can use:
alone it runs at 10.7 GB/s, and the model's decode at one thread runs at
9.0 GB/s of weights, 83% of that.

The code was removed and the one-row loop restored; `--int8-check` is back to
10.77 and 10.76 GB/s. The pool and not the row loop is what holds the model
back, and the next attempt there should be work stealing over row blocks
instead of a fixed split per pass, which makes every pass wait for its slowest
share.

### 9e. Work stealing instead of a fixed row share (12 December)

A pass used to split its rows once, from a speed table, and wait for the slowest
share. A token has 189 passes, so one small core slower than its weight, or a
desktop that takes part of one cpu, held every pass back. Now a pass is cut into
blocks of `rows / (threads * 4)` rows, never under 8, and every thread takes the
next block with one atomic add. A fast core simply takes more blocks.

One build with the two modes behind a switch, so the two runs share the same
machine state: 1.3B, 41-token prompt, 144 tokens, three interleaved rounds.

| threads | fixed share | work stealing | change |
| --- | --- | --- | --- |
| 4 | 12.65, 12.36, 12.79 | 12.81, 12.72, 13.08 | +1% |
| 10 | 14.00, 14.31, 14.15 | 15.57, 15.56, 15.56 | +10% |

Ten threads are no longer slower than four, and the spread between repeats fell
from 0.3 to 0.01 tok/s on the 10-thread row. The final build, switch removed,
gives 12.65 to 13.07 at 4 threads and 15.71 to 15.92 at 10.

The kernel is untouched: `--int8-check` runs on one cpu, so it reads the same
9.3 to 10.7 GB/s as before, depending on the state of the machine. The pins stay:
a thread is pinned to a cpu, and the cap on small cores per fast core stays, but
the rank no longer sets a row share.

### 9f. q, k and v in one pass (12 December, code removed)

A token makes 189 pool passes, so q, k and v as one pass would remove 48 of
them. The pool took a list of up to three jobs: their rows are stolen in one
block space (a block never spans two jobs) and the three tensors share one int8
prep. A switch chose between the fused pass and three calls on the same build:
1.3B, 41-token prompt, 144 tokens.

| threads | three passes | one pass |
| --- | --- | --- |
| 4 | 16.83, 13.26, 13.19 | 13.77, 13.26, 13.20 |
| 10 | 16.13, 16.23, 15.59 | 16.24, 16.17, 15.84 |

The medians are 13.26 against 13.26 at 4 threads and 16.13 against 16.17 at 10,
so nothing beyond noise. The first 4-thread row is the machine in a faster
state; the other two runs of the same mode read 13.2.

A pool pass is therefore cheap, about 0.3 ms of a 63 ms token includes the
wakeup and the work, and 48 fewer of them change nothing measurable. The cost of
a token is not in the pass count; it is the weight bytes one worker can pull,
which is what §9b and §9e measure. The code was removed and the three calls
are back.

### 9g. Work-stealing block size (12 December)

A pass is cut into `rows / (threads * K)` rows per block. K was 4; this measures
2, 4, 8, 16 and 32. 1.3B, 41-token prompt, 144 tokens, three interleaved rounds
per set, one build.

| K | 4 threads | 10 threads |
| --- | --- | --- |
| 2 | 12.32, 11.62, 11.75 | 9.88, 9.94, 10.61 |
| 4 | 12.61, 12.99, 12.79 | 13.56, 15.51, 15.11 |
| 8 | 14.65, 13.79, 13.71 | 16.32, 16.22, 15.56 |
| 16 | 14.07, 13.90, 14.22 | 16.01, 15.18, 15.10 |
| 32 | 14.13, 13.74, 13.97 | 16.06, 15.46, 14.79 |

K = 8 is the fastest at 10 threads (median 16.22 against 15.11 for four and
15.18 for sixteen) and level with the best at 4 threads. K = 2 is worst at both:
the blocks are small enough that the atomic costs more than the balance gains.
Past 8 the blocks grow again and the last block of a pass leaves threads idle.

Eight is now the constant; the final build gives 13.11 to 13.78 at 4 threads and
15.32 to 15.95 at 10.

### 9h. Where a worker's time goes (12 December)

`MH_POOL_STAT=1` reads a clock at the two edges of every pass and prints where
the run went. `perf` is not usable on this machine: `perf_event_paranoid` is 4
and the change to 1 was refused, so there are no hardware miss counters. The
report uses what the kernel does expose: schedstat (time a task was ready but
not running), page faults, and AnonHugePages.

1.3B, 41-token prompt, 144 tokens, 125.06 GB through the pool in every run.
The caller takes rows of its own, so its busy time is in the rate: the first
version divided by the workers alone and read 12.0 GB/s at two threads where the
run did 10.2.

| threads | tok/s | per thread, busy | all with busy | over the run | workers busy | tail of pass | late start | between passes |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | 9.29 | 8.06 GB/s (no pool) | 8.06 | 8.06 | - | - | - | - |
| 2 | 11.76 | 5.93 | 11.87 | 10.22 | 85% | 0.36 s | 0.14 s | 1.32 s |
| 4 | 13.67 | 3.69 | 14.75 | 11.87 | 81% | 0.51 s | 0.23 s | 1.27 s |
| 8 | 16.70 | 2.56 | 20.44 | 14.51 | 71% | 0.67 s | 0.29 s | 1.54 s |

"All with busy" is what the threads would move if none of them idled at a pass
edge; "over the run" is the bytes over the whole span, so it is the one to
compare with a token rate. "Between passes" is the run time minus the pool span
of work: the steps of a token that run on the caller alone. The task count in
the kernel line is the number of schedstat files that were read: 5 at two
threads and 11 at eight, because the read threads count too.

**The pass barrier is not the wall.** The caller waits 0.95 s at 8 threads, a
worker starts 0.29 s late in a whole run, and schedstat shows 0.49 s of
ready-but-not-running time over all 11 tasks. Those add up to about 4% of the
run.

**Not page faults.** There are 260k minor faults, one for each 4 KiB page of
the 1 GiB resident copy, all at load, and no major fault. The steady state has
none.

**Not the cache or the TLB.** I cannot count misses here, so I took them out by
test. One thread in the model moves 8.05 GB/s, the same as the int8 kernel
alone on one cpu in the same run (7.60 GB/s, and 10.3 to 10.8 GB/s in the §4.4
record). A single thread therefore pays nothing extra for the model's access
pattern, and the kernel alone reads at the same rate from an 11 MB matrix as
from a 1.1 GB one, which is 100 times more pages and cache misses per byte. The
huge page test could not be made to run: the resident copy is zeroed before the
hint, the kernel is set to `madvise`, so it hands out no huge pages and the
speed did not change.

**The two real losses:**

1. The shared memory path. One thread moves 8.06 GB/s with no pool, and with
   8 threads each moves 2.56 GB/s while it works, 20.4 GB/s together, where a
   pure read on 8 threads reaches 37.3 GB/s (§4). Each extra thread adds about
   15% and no more, from 2 threads on.
2. The work that is not a matvec. At 8 threads 1.5 s of the 9.0 s run is
   between passes, and 1.0 s is the tail of a pass where the slow cores hold
   the last rows. That is 28% of the run, and it is the part a pool change can
   win.

So the next pool work belongs at the tail of a pass (a smaller block for the
slow cores, or letting the caller take the last rows) and at the steps between
passes, not at the wakeup and not at the kernel.

### 9i. The four weak spots of the read paths (12 December)

Measured on 1.3B unless said otherwise, 8 threads, one prompt, back to back.

**Sampler.** `--greedy` against the default top-k sampler, 1.3B, 128 tokens:
22.01 against 18.40 tok/s, so 16% of a token went to sampling. `sampler.c` did a
partial selection sort, k*n comparisons (40 x 131,072 = 5.2M per token), and an
`mh_alloc` of n ints on every token. Now a heap of k entries (n log k) over one
scratch array that is grown once, and the weakest kept value is held in a
register so the scan is one sequential read per logit. Three interleaved pairs
after the change: 12.70 against 12.75, 12.48 against 12.58, 17.91 against 12.88
(the first is the machine in a faster state; both modes of a pair move together).
The gap is gone.

**Attention read order.** The loop was head outside, position inside, so a key and
value row was read once for every query head that shares it: four times on the
8B (32 heads, 8 kv) and five on the 14B (40 heads, 8 kv). Now the position is
outside and the rows of one kv head serve its whole group, with one score row per
head in `att_h`. The arithmetic per head is unchanged, so all six golden replies
match. I could not isolate the speed on this machine: both GQA models here were
disk bound on that day (the 8B moved 0.22 tok/s from disk; with the plan fix in
9j it is resident), and the 1.3B has as many kv heads as query heads, where the
change does nothing. The read count is the evidence.

**Expert matvecs and the pool minimum.** A routed model read 1.4 to 1.7 MB per
expert matrix and the pool refused anything under 2 MiB, so every expert ran on
the caller. With work stealing the split pays: Kimi kernel 5.42 s against 4.24 s
for 16 tokens, run 1.47 against 1.60 to 1.62 tok/s. The routed minimum is 1 MiB
now.

**Prompt slice size.** `MH_BATCH_MAX` 64 against 128 on a 190-token prompt:
3.80 s against 5.07 s. A bigger slice pays more inside the slice than it saves in
weight reads, so 64 stays.

**Kimi is not compute bound.** Its run reads 1.6 GiB per token and waits on disk
49% of the time. A bigger block cache cut the read from 25.5 to 21.8 GiB and did
not move the token rate (1.47, 1.50, 1.44), so the bytes per token set its speed,
not the threads.

**A 16-bit k/v cache.** At 600 positions the 1.3B reads 384 KiB of k and v per
position, 230 MB per token, and only a smaller cached type cuts that; the loop
order cannot, because this model reads each row once already. The store is in
now, and it pays: 147 ms of a token become 120 ms (§9k).

### 9j. The six models, one gate set (12 December)

Earlier sections measured the 1.3B and one or two others. This one runs every
model in `Models/` through the same checks after the sampler, attention, pool and
plan changes. `cores 0-3`, `--threads 4`.

**Logits against the double reference.** `--refcheck 2` runs two layers of the
model one after the other in double precision, then the output matrix, and
compares the logits of the fast path with the same prompt positions: 12 or 13
for most models, and 616 for the gemma-4 one (it has a window, see below). The
limit is 2e-4 of the largest logit.

| model | worst difference of the largest logit | top-1 | result |
| --- | --- | --- | --- |
| 1.3B | 1.72e-04 | same at every position | pass |
| gemma-4-E2B | 2.38e-06 | same at every position | pass |
| qwen3vl-8B | 1.71e-04 | same at every position | pass |
| kimi-vl-a3b | 1.52e-06 | same at every position | pass |
| qwen2.5-14B | 7.58e-05 | same at every position | pass |
| devstral-24B | 1.32e-04 | same at every position | pass |

Two gaps in the reference showed up as failures and were not failures of the
engine. The reference gave every position as it is, while the 1.3B divides it by
its rope scale of 4. It also left the qwen2 attention bias out, which put the
14B off from the first position. Both are in `ref_forward.c` now (`rope_scale`,
`bq/bk/bv`); with the fix the same two models pass. The fast path was right in
both cases: the golden reply matched before the fix.

**The gemma-4 block in the reference.** The reference has a gemma block of its
own now, not a llama block with flags. It needs more than the per-layer token
embeddings, the per-layer rope theta (10000 on the local layers, 1e6 on the
global ones) and the 512-wide sliding window: without the block's own norms, its
gelu, its per-layer head and ffn widths, the v norm that carries no weights, the
unit attention scale, the layer scalar and the logit cap, the logits still
differed. All of them are in `ref_gemma_layer()`.

A gemma layer that shares its k/v reads rows that the layer that computes them
wrote. The check holds one layer at a time, so its state for gemma keeps the k/v
of every layer of the file and outlives the layer loop; every other model still
gets a fresh state per layer. That shares the work: 35 layers check in one run.

A windowed model needs more positions than its window, or the window branch
never runs. The check gives gemma a 616-token prompt, so positions 512 to 615
attend to a cut window, and the reference agrees to 2.38e-06 there. The prompt
is skipped when more than four layers run (`--refcheck 35` keeps the 12-token
one), and the cost is about 3.5 minutes for the 616 positions of two layers in
double. Every other model keeps the short prompt.

All six models pass now: 1.3B 1.72e-04, gemma-4-E2B 2.38e-06, qwen3vl-8B
1.71e-04, kimi-vl-a3b 1.52e-06, qwen2.5-14B 7.58e-05, devstral-24B 1.32e-04,
and the top-1 token is the same at every position on all of them.

**Reply text and loops.** `tools/golden.sh`: 6 of 6 models match their recorded
reply byte for byte, greedy, 16 tokens. `tools/repeatcheck.sh` at 64 tokens: 6
of 6 run to the end with no repeated block. The new sampler runs on every one of
them (temperature 0.8, top-k 40, top-p 0.95, seed fixed): all six exit 0.

**Speed, interleaved against the last commit.** Two pairs of runs per model,
8 decode tokens, the old and new binary one after the other so the machine state
hits both sides.

| model | how held | older build | now | change |
| --- | --- | --- | --- | --- |
| 1.3B | resident | 16.67 | 12.80 | -23.2% |
| gemma-4-E2B | resident | 6.48 | 6.08 | -6.1% |
| qwen3vl-8B | resident | 2.01 | 2.60 | +29.6% |
| kimi-vl-a3b | streamed | 1.30 | 3.88 | +199.8% |
| qwen2.5-14B | streamed | 0.42 | 0.39 | -7.7% |
| devstral-24B | streamed | 0.25 | 0.23 | -7.2% |

The 1.3B line above is drift, not a loss. The same binary pair, run as three
tight pairs of 16 tokens on an idle machine, gave new against old of 21.05
against 17.78, 14.68 against 11.85 and 14.29 against 13.11 tok/s: the new build
wins every pair. This machine moves by up to 30% between runs, so a pair that is
minutes apart says little; a pair that is seconds apart says the rest. The three
slow models are disk bound, so their 6 to 8% is inside that drift too.

The two large gains have their own cause. Kimi gets the 1 MiB pool minimum for a
routed matvec (9i). The 8B gets its weights back in RAM; that is the next part.

**The memory plan, found by this test.** With the plan at 60% of free memory,
the 8B was given 7035 MiB of total, and the resident half of that (3517 MiB) was
smaller than its 4792 MiB file. So it streamed from disk: 0.82 tok/s. The same
model on the older build, whose plan took 85% of free memory, stayed resident at
2.29 tok/s. The share is 85% again, with the 2 GiB reserve kept as a hard cap on
the total, so a big desktop still has its memory.

| 8B, plan | total | resident copy | context | decode |
| --- | --- | --- | --- | --- |
| 60% (streamed) | 7035 MiB | 0 | 18688 | 0.82 tok/s |
| 85% (resident) | 9942 MiB | 4794 MiB | 18176 | 2.60 tok/s |

The context moves by 500 tokens and the speed by 3.2 times. Those contexts are
with float rows; §9k gives the ones with the half store, which is where the 8B
reaches 50688. The low-memory rule
still holds: `--selftest-model` passes at 447 MiB free (held down by another
process with `oom_score_adj 1000`), and `MH_MEM_ALLOW_MB=1 --selftest-model`
also passes. `make check` is green on the final build.

### 9k. 16-bit k/v rows on the dense path (12 December)

A dense model whose cache is large keeps its k and v rows as IEEE half (11 bits
of mantissa) instead of float. The rule is the shape and the context, not the
file size: the path is the plain dense one, not latent attention (deepseek2) and
not gemma-4 (its rows come from a PLE and a shared k/v), and one token's rows
times the context must reach 16 MiB. `MH_KV16=0` or `1` forces the answer.

The layout, the offsets and the attention loop do not change. A row is packed as
it is written and converted back into one scratch row (`c->kvrow`, the widest
element of the layer) as it is read, so the dot and the vector accumulate see
plain floats. F16C does eight values per instruction on this cpu; any other cpu
runs the same conversion in plain code, chosen once by
`__builtin_cpu_supports("avx2") && __builtin_cpu_supports("f16c")`.

**Gate 1, logits against the float run.** One prompt, 4 decode steps,
`--logits-dump-step` twice, `tools/logit_cmp.py` at 2e-2:

| model | top-1 | worst of the top 100 | limit | result |
| --- | --- | --- | --- | --- |
| 1.3B | same | 2.85e-04 | 2e-2 | pass |
| qwen3vl-8B | same | 1.39e-04 | 2e-2 | pass |
| qwen2.5-14B | same | 2.35e-04 | 2e-2 | pass |
| devstral-24B | same | 3.95e-04 | 2e-2 | pass |

**Gate 2, text and checks.** `tools/golden.sh` matches all six recorded replies
byte for byte with the store on, and `make check` is green. `--refcheck` forces
float rows (`mh_kv_set16(0)`), because that check measures the engine's math, not
the cache: the 1.3B still reads 1.72e-04. The 16 MiB rule leaves every model in
`--selftest-model` and in the cross-backend `--selftest` on float rows.

**Speed, 1.3B at 600 positions.** One run is one 600-position prompt and 256
decode tokens; the two settings of a pair run back to back after one warm run of
each, because the first run of a fresh binary is up to twice as slow here. Both
settings do the same prefill work (12.3 s each on a 200-position prompt), so a
difference in the total is a difference in decode.

| kv16 | totals, 3 pairs and one reverse-order pair | mean |
| --- | --- | --- |
| off | 93.16, 92.38, 92.61 | 92.72 s |
| on | 85.67, 86.42, 85.77, 85.86 | 85.93 s |

The order does not make the gap: run with the store on first, 85.77 against
92.61 and 85.86. The 6.8 s is 256 tokens, so 26 ms of a token: 147 ms become
120 ms, -18%.

Why decode and not prefill: a 600-position token reads 600 x 512 B x 24 layers
from this model's 16 kv heads, 230 MB, half of it 115 MB, and at the rate the
rest of the token keeps the memory system busy that is about 27 ms. Prefill
reads the same rows once per slice token, a small part of its time.

**Memory.** At 600 positions the rows take 230 MB as floats or 115 MB as halves:
the process after 24 decode tokens is 1357 MiB with float rows and 1154 MiB with
halves.

**The context the plan picks.** The memory plan used to count four bytes per k/v
value whatever the store, so a model on halves got the float context and left
half of its share unused. It now counts two bytes when the store is on
(`mh_kv_bytes_per_token_ctx`). The store and the length decide each other (the
16 MiB rule looks at the length, and the length follows from the bytes), so
`mh_kv_ctx_fit` asks again at the length it just picked. The bytes only fall, so
the second pass is the last one.

With the plan capped at 1000 MiB, the 1.3B (384 KiB per token as floats) gets
this:

| k/v rows | bytes per token | context | cache at that length |
| --- | --- | --- | --- |
| float | 384.0 KiB | 1792 | 672 MiB of the 750 MiB allowed |
| halves | 192.0 KiB | 3840 | 720 MiB of the 750 MiB allowed |

A 1864-token prompt then runs to the end with halves, and the same prompt with
float rows stops at token 1024 with `the k/v cache would need 408.0 MiB for
token 1087 ... over the 750.0 MiB ceiling`. The larger context is real, not only
a printed number.

At the plan the default machine draws (about 7.1 GiB for the k/v cache):

| model | float context | halves context | the model's own limit |
| --- | --- | --- | --- |
| 1.3B | 16384 | 16384 | 16384, already whole |
| qwen3vl-8B | 25088 | 50688 | 262144 |
| qwen2.5-14B | 18944 | 32768 | 32768, now whole |
| devstral-24B | 22784 | 45568 | 131072 |

The lines the run prints say which one it took: `ctx 3840 tokens: one token
needs 192.0 KiB of cache` and `k/v: rows as 16-bit halves, two bytes per value`.

**The other dense models.** The 8B, 14B and devstral pass both gates and take the
store. The next three tables measure them the same way: the same 600-position
prompt, a warm run per setting, then back-to-back pairs, so both settings do the
same work and the machine's drift hits both.

qwen3vl-8B, all weights resident (`--mem 11000`, 4795 MiB in RAM, no disk read),
256 decode tokens:

| kv16 | totals | mean |
| --- | --- | --- |
| off | 213.86, 212.77, 213.62 | 213.42 s |
| on | 211.92, 212.46, 212.91 | 212.43 s |

Both pairs have the half store ahead: 212.77 against 212.46, and 213.62 against
212.91, so the order does not make the 1.0 s. That is 0.5% of the run, and the
reason is the same arithmetic as the 1.3B: a 600-position token of this model
reads 169 MB of k/v rows, 84 MB as halves, against 4795 MiB of weights per
token, so the rows are under 2% of the memory reads. The context it gets grows
with the store, 19712 to 39424 tokens, at no cost in time.

### 9l. The prompt tile on int8, with the prompt quantized once (12 December)

The int8 prompt tile lost every earlier test (§8), and the reason was not the
dot: `mh_mv_q4_k_i8_batch` quantized all prompt rows inside every call, and the
pool calls it once per row block. A 1.3B prefill made 10,776 such calls, so the
same 42 rows were quantized 10,776 times, and the per-row scale matrix was built
once per row block too. The tile now takes an activation buffer prepared once
per matvec (`mh_i8_batch_prep`) and every worker only reads it; the eight
accumulators are named registers instead of an array indexed by a variable
token number, so no add reads memory.

The step is one per 16 values, one level. `vpdpbusd` sums four values per lane,
so a 32-value group needs a scale vector of two halves, and no instruction is
added over the 32-value step. That is the 16-value form that passed the logit
gate in §8 (worst 1.41e-02 against 2e-2).

One 41-token prompt, the default 8 threads (§9m), the tile and the float tile of
the same build, one after the other in each round; kernel seconds:

| model | held | float tile | int8 tile | change |
| --- | --- | --- | --- | --- |
| DeepSeek-Coder-1.3B | resident | 0.58, 0.59, 0.59 (0.59) | 0.55 | −7% |
| Qwen3VL-8B (`--mem 11000`) | resident | 3.76, 4.34 (4.05) | 4.00, 3.89 (3.95) | level |
| Qwen2.5-14B (`--cache 6000`) | streamed | 9.96, 9.97 (9.97) | 8.73, 8.75 (8.74) | −12% |

Wall time follows the kernel where the model is resident. On the streamed 14B
the wall went from 10.95, 11.15 s to 9.76, 9.77 s, although each run reads 8.15
GiB from disk in 7.0 to 7.4 s: the prompt is one weight pass, and the read runs
under the kernel. The 8B is a draw: it is resident, its prompt vectors are 4096
values wide, and its float tile already keeps the weight block in L2, so the
narrower activation read gains little.

The tile is the default. It changes one golden reply: `tools/golden.sh` matched
5 of 6, and devstral now says "The three primary colors are red blue and green"
where it used to ramble into "the secondary colors". The reply is better, the
top-1 token is the same, and the top-100 logits stay at 1.41e-02 against the 2e-2
gate (§8), so the baseline in `bench/golden/devstral-24B.txt` was rewritten on
12 December and the six files now pass. `--no-int8-tile` keeps the float tile
for A/B.

The two-level form of the same tile was also built. It passes the old golden
files because its error is 1e-4, and it is 15% slower than the float tile on the
1.3B (kernel 0.67 against 0.57): the second `vpdpbusd` per group costs more than
the float multiply it removes. So the one-level 16-value form is the one that
runs.

### 9m. The automatic thread count stops at the core count (12 December)

The profile returns "every cpu that exists", which on this chip is 12. The pool
then classed them by clock, kept a thread per physical core when it had enough
cores (10 cores: 2 fast and 8 small), and capped the small ones at three per
fast core. It only took the one-per-core list when the request was no larger
than the core count, so 12 cpus stayed a sorted list of 12: both threads of
each fast core, then 8 small ones, cut to 4 fast + 6 small = 10 threads.

That mix duplicates the fast cores while small cores are free. Measured on one
1.3B prefill, kernel seconds, one run per mask, the float tile:

| cpus that joined | threads | kernel |
| --- | --- | --- |
| cpu 0, 1 (one fast core, both threads) | 2 | 1.01 s |
| cpu 0, 2 (both fast cores, one thread each) | 2 | 0.93 s |
| cpu 0-3 (both fast cores, both threads) | 4 | 0.85 s |
| cpu 4-9 (six small cores) | 6 | 1.06 s |
| cpu 0, 2, 4-9 (2 fast + 6 small) | 8 | 0.59 s |
| cpu 0-3, 4-9 (4 fast + 6 small, the old default) | 10 | 0.64 s |

Eight threads beat ten. The change: an automatic call now stops at the number
of physical cores, so on this chip it starts 8 threads on cpus 0, 2, 4, 5, 6,
7, 8, 9. Two cores or fewer is the exception: there the second thread of each
core is the only spare parallelism, so a mask of `0-3` keeps 4 threads.

Same build, same prompt, the automatic 8 against the old 10 (`taskset -c 0-9
--threads 10` reproduces the old mix):

| run | prefill kernel, 8 | prefill kernel, 10 | decode tok/s, 8 | decode tok/s, 10 |
| --- | --- | --- | --- | --- |
| 1 | 0.53 s | 0.53 s | 26.80 | 14.40 |
| 2 | 0.55 s | 0.51 s | 24.94 | 14.59 |
| 3 | 0.57 s | 0.55 s | 18.09 | 14.86 |

Prefill is level: it is compute bound, and a second thread of a fast core still
adds some issue slots. Decode is not: it streams the weights, and the second
thread of a fast core competes with its sibling for the same loads. Eight
threads gave 24.94 tok/s as the median against 14.59, and every one of the
three pairs is ahead. A mask of `0-3` keeps its four threads and measures 0.70 s
on the same prompt, the same as `--threads 4`.

### 9o. Eight rows per activation read: what the register file allows (12 December)

llama.cpp packs the Q4_K rows of 8 output rows into one interleaved block at
load (`--repack`, on by default). One activation read then feeds eight rows,
and each 64-byte line of a row is used once. That is the last structural
difference left in the decode path.

The eight rows cannot be copied here without changing the numbers. This kernel
holds four accumulator chains per output row, and it needs all four: one chain
would make every add wait four cycles for the one before it, and the four
chains are also the order in which the four steps of a block are added. Eight
rows with four chains each is 32 vectors, and AVX2 has 16. The only ways to fit
are one chain per row (a different order of adds, so different bits) or a
layout change with a second int8 level per 256 values, which is llama.cpp's
Q8_K scheme and a different arithmetic. The most that fits with the same
arithmetic is two rows, which is what the prompt tile already does (§9l).

So the row form stays, and a two-row form of the decode kernel was built and
measured. It is bit-identical: `--int8-check` gives max rel 3.45e-04 on both
forms, and the six golden files match. It is not faster:

| model | one row per read | two rows per read |
| --- | --- | --- |
| DeepSeek-Coder-1.3B, 48 tokens, 3 pairs | 17.26, 17.44, 22.03 tok/s | 16.41, 16.32, 16.24 tok/s |
| Qwen2.5-14B, 16 tokens, streamed | 0.31, 0.34 tok/s | 0.34, 0.34 tok/s |

The kernel alone, one core, 2048 x 5632 (200 to 300 runs, best):

| core | one row per read | two rows per read |
| --- | --- | --- |
| fast core | 40.4 GFLOP/s | 36.3 GFLOP/s |
| small core | 15.9 GFLOP/s | 12.9 GFLOP/s |

Two causes, both in the kernel:

1. **The shared read saves nothing here.** At one token the quantized activation
   is 5632 bytes, and it stays in L1 for every row. Reading it again per row is
   an L1 hit, so the bytes a wider pass would save are already free. In the
   prefill tile the same share is worth 25% on a fast core, because there the
   shared read is eight tokens of 5632 bytes: 45 KiB, past L1.
2. **The two-level form does not fit.** The two-row loop keeps eight
   accumulators, the mask, zero and 1/128, plus the code vector, its low and
   high halves, two scale vectors and the int32 result. The object holds twelve
   vector stores to the stack in this loop; the one-row loop holds its four
   accumulators and spills none. Folding 1/128 into the value instead of the
   scale vector removed five of the seventeen stores and gave 34.9 to 36.3
   GFLOP/s, which is not enough to pass the one-row form.

llama.cpp's eight rows are not a byte trick: its Q8_K activation has one scale
per 256 values, so its loop needs about two accumulators per row and one
multiply per 64 values where this kernel does four per 32. That arithmetic is
different, so it cannot be copied under the bit-identical rule.

Keep the one-row form. `MH_I8_PAIR_DEC=1` runs the two-row form for an A/B.

### LFM3-Omni 2B, Q8_0 and F16 (14 December)

Measured on both engines: 8 threads, greedy, 32 tokens, one run at a time, median
of three. Both sides take the same chat turn ("Write a short paragraph about why
the sky is blue.", `enable_thinking` false). proteus runs `--chat -n 32 --greedy
--threads 8`; its decode rate is the turn time minus the prefill clock in the
same line. llama.app 1.1.1-dev (build 13112) answers `/v1/chat/completions` with
`cache_prompt` false, and its own `timings` fields give the two rates.

Both engines now build the same 22 prompt ids (`124894 124899 5922 ... 124901
124902`). They did not before this run: the lfm3 template in `session.c` wrote
the empty think block as the word `thinking`, where the model's own template
has the one token each for `<`, `think`, `>`, `</`, `think`, `>`. One token was
enough to flip a 0.81 against 0.17 choice, so the F16 row in the 13 December
version of this file was a template fault, not a kernel one.

| file | size | engine | prompt tok | prefill tok/s | decode tok/s | RSS |
| --- | --- | --- | --- | --- | --- | --- |
| LFM3-Omni-2B-Q8_0 | 1.72 GiB | proteus | 22 | 31.4 | 12.8 | 2013 MiB |
| LFM3-Omni-2B-Q8_0 | 1.72 GiB | llama.app | 22 | 54 | 13.4 | — |
| LFM3-Omni-2B-F16 | 3.23 GiB | proteus | 22 | 13.8 | 6.04 | 3556 MiB |
| LFM3-Omni-2B-F16 | 3.23 GiB | llama.app | 22 | 40 | 8.6 | — |

The three runs behind each row: Q8_0 proteus turns 2.8, 3.3 and 3.2 s with
prefill 0.5, 0.7 and 0.7 s; F16 proteus 6.8, 6.8 and 7.0 s with prefill 1.5, 1.6
and 1.6 s. llama.app decoded at 13.4 tok/s in all three Q8_0 runs and 8.6 in all
three F16 runs; its prompt passes were 51, 54 and 55 tok/s for Q8_0 and 40, 36
and 42 for F16.

* **Decode is 1.05x behind on Q8_0 and 1.42x on F16.** 12.8 against 13.4 tok/s,
  and 6.04 against 8.6. The Q8_0 file is 1.72 GiB and both engines hold it
  whole, so the two are level; the F16 plan holds 3306 MiB of the 3.23 GiB file
  and streams the rest, and proteus gains less from the wider rows.
* **Prefill is 1.7x behind on Q8_0 and 2.9x on F16, and the time is the prompt
  kernel, not the weight read.** 22 tokens in 0.7 s and 1.6 s against 0.41 s and
  0.55 s. With the file in memory the stats line puts 97 to 98% in the kernel and
  0.00 s in io. Two raw prompts on the F16 file, `-n 0`, 8 threads: 28 tokens
  took 1.40 s and 56 tokens 2.58 s, and the weight traffic was the same 3.22 GiB
  in both (`RAM 3.22 GiB`, 432 and 460 blocks). The pass reads the file once and
  the time follows the tokens: about 45 ms per token, against llama.app's 25
  (0.55 s for 22). In those 1.40 s the kernel moves 2.3 GB/s of weights, while a
  decode step moves 3.22 GiB in 0.17 s, 19 GB/s: the prompt kernel leaves memory
  idle, so the arithmetic per byte is the thing to change. Threads move it (the
  22-token chat prompt takes 1.6 s on 4 threads, 1.0 s on 8, 1.0 s on 12) and
  `--batch 22` does not. The read only adds time on a cold file: `--mem 5000`
  forces streaming, and a 12-token prompt then shows 1.6 s of io inside a 2.5 s
  turn. The three F16 runs in the table above took 1.6 s for the 22-token turn
  against 1.0 s with the file already in memory, so about 0.6 s of each was the
  read.
* **Both files give the same text as llama.app.** `GEN=32 tools/llamacmp.sh` says
  `pass` on both, and both texts run "The sky appears blue because the
  atmosphere scatters sunlight in all directions. Sunlight is made up of all
  colors, but the shorter wavelengths (blue and violet)". The F16 break at 79
  characters seen earlier (`,` 0.51 against `.` 0.45) came from the 1.05 repeat
  penalty the session carries by default; with `--repeat 1.0` on both sides the
  texts match for all 32 tokens.

### deepseek-coder 1.3B: the right prompt (13 December)

The file's GGUF carries a chatml template, but its vocabulary holds no
`<|im_start|>`: that piece is 7 plain tokens (`27 91 308 62 4779 91 29`), and
`</s>` is not special either. So no engine can turn the template into a prompt,
and llama.app tokenizes it as plain text. This is the instruct model's own form,
and it is what the sweep sends to both engines for this file:

```
### Instruction:
<prompt>
### Response:
```

It goes as one raw text, with `--no-bos`: the file's metadata asks for a bos, but
llama.app's `/completion` does not add one (tokens_evaluated is the text alone),
so without that flag the two prompts would differ by a token. With it both build
the same 14 ids (`13518 3649 3475 25 185 16 10 16 28 185 13518 21289 25 185`).

**The teacher-forced comparison (14 December).** Two flags make it possible:
`--logits-dump` writes the last prompt position's logits, and `--rope-scale`
overrides the file's linear scale. llama.app generated 16 tokens for the prompt
above; each of llama's own tokens was then fed back as the prefix and both
engines were asked for the distribution at that position. The prompt ids matched
at all 16 positions (checked against `tokens_evaluated`).

| variant | top-1 same | mean abs dlogp over llama's top-5 | worst |
| --- | --- | --- | --- |
| default (int8 on, scale 4) | 14 of 16 | 1.41 | 6.16 |
| `--no-int8`, scale 4 | 14 of 16 | 1.39 | 6.11 |
| `--rope-scale 1` | 11 of 16 | 2.42 | 9.54 |
| `--rope-scale 2` * | 3 of 4 | 2.46 | 6.93 |
| `--rope-scale 0.5` * | 0 of 4 | 3.19 | 8.05 |
| `--rope-scale 0.25` * | 0 of 4 | 3.53 | 8.92 |

\* the three short rows were measured on the first four positions only.

* **The int8 activation path is not the cause.** Turning it off moves the mean
  by 0.02 nats and leaves the top-1 count at 14 of 16. It is rounding here.
* **The rope scale is not the cause, and 4.0 is what both engines use.** Removing
  it makes every measure worse (11 of 16, 2.42), so the file's value is the right
  one and proteus applies it the way llama.app does.
* **Almost all of the difference is one step.** 14 of llama's 16 tokens are also
  proteus's top-1. The first step is the big one: llama.app puts 0.42 on `I`,
  proteus 0.79 on a newline, and `I` sits 9th on proteus's list, 5.3 nats down.
  The second miss is at position 9 of the reply.
* **The model tracks llama.app everywhere else.** On prose the top-1 agrees at 2,
  4, 8, 9, 20 and 40 tokens (one miss in seven lengths, worst gap 2.2 nats), and
  on the same prompt cut before its last newline (19 tokens) the two agree
  within 0.1 nats. So the file, the tokenizer, the rope and the kernels are right
  and the disagreement is at the step the reply starts from, where llama.app is
  42% on `I` and proteus is 79% on an empty line.

**What makes that step different (14 December).** The step is not a wrong
position: it is the one step in this prompt where the model itself has no
favourite. Every prefix of the prompt was fed to both engines, one position at a
time, from llama.app's `/detokenize` of the ids so the text is identical:

| prefix (ids) | llama.app top-1 | proteus top-1 | mean abs dlogp |
| --- | --- | --- | --- |
| 2 | 8070 -0.39 | 8070 -0.40 | 0.07 |
| 4 | 185 -0.08 | 185 -0.12 | 0.54 |
| 15 | 185 -0.12 | 185 -0.11 | 0.37 |
| 16 | 185 -0.45 | 185 -0.50 | 3.18 |
| 17 | 185 -0.77 | 1633 -0.83 | 0.92 |
| 18 | 25 -0.00 | 25 -0.01 | 1.23 |
| 19 | 185 -0.01 | 185 -0.03 | 0.78 |
| 20 | `I` 40 -0.87 | 185 -0.24 | 4.66 |

18 of the 20 prefixes pick the same token. The two that do not, 17 and 20, are
the prompt's two least confident steps (top-1 at 0.46 and 0.42); llama.app is
certain at 18 and 19 (0.99 on the next piece of `### Response:`, 0.99 on the
newline) and proteus agrees there within 0.02 nats. So the reply's first step is
the place where a whole newline and a whole sentence start are both plausible,
and the half-nat-level drift between the engines is what settles it.

**The drift is not any of the paths a flag can change.** At the 20-token prompt
every A/B in this tree reads the same logits to 0.05 nats: `--isa` scalar, sse2
and avx2 (1.470, 1.503 mean abs dlogp against llama's top-12), `--no-int8`,
`--no-int8-tile`, `--no-batch`, `--no-batch3`, `--no-batch-q6`, `--logits-all`,
`--batch` 4/8/16/20/32/64, `--threads` 1/4/12, `--no-resident`, `--direct`,
`--chunk` 1 and 4, and `MH_KV16=0` (float k/v rows) against `MH_KV16=1`: the
dump is byte-identical for the last eleven. Running the same command twice gives
the same md5, so the answer is deterministic. `--refcheck 24` puts the fast path
within 4.5e-04 of the double reference (0.037 of a max logit of 83.5), so the
drift is not proteus's rounding either: it is a reading of the file that differs
from llama.app's by about half a nat on mid-rank tokens, and by 5.3 on `I` at
this one step.

**The control files do not drift.** The same comparison on Qwen2.5-Coder-14B and
on Kimi (both Q4_K files with Q6_K `attn_v`, Q6_K `output.weight` and Q5_0 rows)
agrees to 0.02 nats, top-1 included, at the first position:

| file | llama.app top-3 | proteus top-3 |
| --- | --- | --- |
| Qwen2.5-Coder-14B | 12095 -0.17, 1304 -3.81, 510 -3.92 | 12095 -0.17, 1304 -3.82, 510 -3.94 |
| Kimi-VL-A3B | 17374 -0.34, 261 -3.29, 5624 -3.80 | 17374 -0.30, 261 -3.44, 5624 -3.92 |

The 14B also shows that `--rope-scale` is applied the way `--rope-freq-scale` is:
with `--rope-scale 1` both engines read 12095 -0.17 and 510 -3.92, and with a
scale of 4 both read 12095 -0.16 and 30743 -4.11, to 0.01 nats. So the rope path
is shared and correct, and this file is the one that leaves a gap.

**The gap enters in attention (14 December).** A
standalone numpy script, kept out of the build and deleted after use, reads this
GGUF itself: it dequantizes Q4_K, Q5_0, Q6_K, Q8_0, F16 and F32 from the block
layout and runs the 24 layers with float64 matmuls. It is a third reader of the
file, and it agrees with proteus to 0.01 nats at both ends of the prompt:

| run | top-5 logprobs |
| --- | --- |
| reference, one token (`Hello`) | 185 -2.59, 32014 -3.52, 11 -3.70, 950 -3.72, 7 -3.93 |
| proteus, same | 185 -2.59, 32014 -3.52, 11 -3.70, 950 -3.72, 7 -3.93 |
| reference, 20 tokens | 185 -0.24, 207 -2.70, 315 -4.79, 16 -4.98, 243 -5.45 |
| proteus, same | 185 -0.24, 207 -2.70, 315 -4.79, 16 -4.98, 243 -5.45 |
| llama.app, same | `I` 40 -0.87, 546 -1.82, 769 -2.90 |

So the disputed distribution is the one proteus and the numpy script give: an empty
line at 0.79, and `I` at -6.17, which is 5.9 nats below the top. Both used the
same half-split rope pairing; llama.app did not (see the fix below).

**Attention, not the feed-forward.** Copies of the file with one weight type
zeroed remove one half of each layer, and each copy went through all three
readers in turn:

| file | reference | proteus | llama.app |
| --- | --- | --- | --- |
| feed-forward off (`ffn_down` zeroed) | 4052 -1.39, 21268 -2.40, 8458 -2.72 | 4052 -1.32, 21268 -2.44, 8458 -2.68 | 4052 -1.97, 21268 -2.80, 8118 -2.89 |
| attention off (`attn_v` zeroed) | 31095 -1.22, 25754 -1.68, 20412 -1.82 | 31095 -1.20, 25754 -1.66, 20412 -1.83 | 31095 -1.23, 25754 -1.68, 20412 -1.83 |

With the feed-forward gone, llama.app is 0.6 nats out on the top token and swaps
two ranks. With attention gone, all three agree to 0.03 nats. So the two engines
compute the same feed-forward, and the drift sits in the attention block, which
is the only place this file's `rope.scale_linear 4.0` acts. That fits the rest of
the record: the drift grows with the number of prompt positions, 0.05 nats at one
token and 0.7 by five.

Two candidates inside the block were tested and cleared. Rounding the down
projection's activation to 8 bits, as llama.cpp does for a Q5_0 or Q8_0 plane,
moves the reference by 0.01 nats (185 -0.24 to -0.23). Halving the down rows by
format (the Q5_0 twelve, then the Q8_0 twelve) leaves proteus and the reference
on the same numbers and llama.app off in both, so no one row format carries it.
Patching `block_count` to run one layer at a time does not work on llama.app: it
refuses the file (`done_getting_tensors: wrong number of tensors`).

**The cause: the llama rope pairing (15 December).** A llama file stores q and k
in llama.cpp's adjacent-pair layout (`GGML_ROPE_TYPE_NORMAL`, pairs `(2j, 2j+1)`),
because the converter permutes those rows. qwen, gemma and lfm keep the
half-split pairs of NEOX. Proteus turned half-split pairs for every plain model,
and the double reference did the same, so the two agreed with each other and
drifted from llama.app only on the two llama files. With `rope_adj` set for arch
`llama`, the 1.3B now reads `Here` -0.47 against llama.app's -0.45 at the 20-token
prompt and writes the same reply; the 14B is unchanged. Devstral, the other llama
file, went from a rambling line to `Red, blue, and yellow are the three primary
colors.`; both golden baselines are updated.

## 10. Correctness (`--selftest`, same binary)

Older cpus (12 December). Every backend runs the same selftest with `--isa`:
scalar, sse2, sse41, avx and avx2 each report `5 backend(s) ran, 0 failure(s)`
(one backend per run, the five that this chip can run). `--int8-check --isa
sse2` says `sse2 has no int8 kernel that this cpu can run`, and a 1.3B run on
sse2 streams and decodes through the float Q4_K kernel with no int8 line.
The objects were checked by disassembly as well: the sse2 and sse41 objects hold
no VEX or ymm instruction, and `vpdpbusd` appears only inside the VNNI leaf
kernels, not in the entry check. The one call from outside the avx2 backend into
the `-mavx2` object was `mh_i8_levels()` in `--isa list`; it now asks the chosen
backend instead, so a cpu without AVX2 never enters that object.

| backend | worst relative error | result |
| --- | --- | --- |
| scalar | 6.30e-06 | pass |
| sse2 | 6.48e-06 | pass |
| sse41 | 6.54e-06 | pass |
| avx | 1.15e-05 | pass |
| avx2 | 5.29e-06 | pass |
| avx512 | — | not usable on this CPU; its int8 kernel is off by default |

Five backends ran, no failures. The limit is 2e-5.

The AVX-512 int8 kernel is off by default (12 December). It has not run on this
machine, and a report from AVX-512 hardware reads a relative error of 4.0
against the 0.06 gate, so an AVX-512 cpu now keeps the float Q4_K kernel: a slow
answer beats a wrong one. `MH_I8_AVX512=1` turns it on for whoever runs
`--selftest --isa avx512` there.

The memory plan keeps an 8 MiB floor for the k/v cache. With no floor, a machine
with 0.5 GiB free gave the cache 0, the first forward stopped at token 0, and
`--selftest-model` read logits that were never written: exit 139. The floor lets
the tiny model pass at 477 MiB free, and the two unchecked forwards in the
cross-backend check now stop that check with a message instead of a crash. The avx2 check also runs the
batched Q4_K kernel, eight tokens against one weight block, inside the same
5.29e-06.

The tiny model of `--selftest-model`, two shapes, both against double:

| tiny model | covers | worst logit error | slice vs one by one |
| --- | --- | --- | --- |
| llama block, 25 tensors | q/k norm, dense ffn, rope, cache, Q4_0 and Q4_K planes | 2.74e-05 | 1.14e-06 |
| deepseek2, 30 tensors | latent attention, routed + shared experts, router bias | 8.75e-05 | 0.00 |

The slice column compares four tokens in one pass with the same tokens one at a
time, with a 1e-5 limit. The int8 path is checked under the same gate as every
other kernel:

| path | planes | kernel calls | worst logit error | limit |
| --- | --- | --- | --- | --- |
| float | 2 Q4_K + Q4_0 + Q8_0 | — | 2.74e-05 | 2e-4 |
| int8 activations, two levels | 2 Q4_K | 8 | 1.89e-04 | 6e-02 |

The per-op int8 error, `--int8-check`:

| shape, form | float max rel | int8 max rel | int8 rms | int8 vs its own math |
| --- | --- | --- | --- | --- |
| 5632x256, two levels | 4.00e-06 | 3.45e-04 | 4.33e-05 | not compared |
| 5632x256, one level | 4.00e-06 | 4.15e-02 | 4.04e-03 | 1.71e-05 |
| 13824x32, one level | — | 4.76e-03 | 2.49e-03 | — |

"int8 vs its own math" is empty for the two-level row because the double
reference in `ref.c` carries the one-level, 32-value form; the check says so
instead of printing a number that would judge the wrong thing. `MH_I8_CHECK_W`
and `MH_I8_CHECK_R` set the width and the row count of this check.

Limits are max rel 6e-2 and rms 8e-3, and both shapes pass. The max is taken
only over rows at least a tenth of the largest, because a row whose true dot is
near zero divides by a small number. The 13824 row exists because the 14B
feed-forward plane is that wide.

Every check here was made to fail on purpose once, so none is vacuous: making a
kernel 0.1% wrong, planting a VNNI instruction outside the kernels, feeding Q6_K
blocks to a Q4_K tile, and forcing the stream path into the resident case all
printed FAIL and exited 1.

### 10a. Greedy carries no repeat penalty (13 December)

`--greedy` used to keep the sampler's repeat penalty (1.1 in a one-shot run, 1.05
in a chat turn), so when the model was sure of a token it had just used, the
penalty decided the step. It now sets the penalty to 1.0. `--repeat` still sets
one, and a chat turn that is not greedy keeps 1.05.

Two golden baselines moved with it:

| file | before | after |
| --- | --- | --- |
| 1.3B | ` A. The primary colors of the sky is blue and white, secondary` | seven blank lines, then `A: The primary colors of the rainbow` |
| devstral-24B | `The primary colors are red blue green and yellow. The secondary colors are red orange` | the same first sentence again, `The primary colors are red blue` |

Both are the model's own top-token choice, loops included. `tools/golden.sh
--update` wrote them, the other seven files were written back byte for byte, and
`tools/golden.sh` now reports 9 of 9. `make check` passes.

The external check next to this change: `tools/llamacmp.sh` says `differs` for the
1.3B and `skip` for devstral-24B. The 1.3B's chat template cannot be built from
its vocabulary at all; with its deepseek form as one raw prompt the engines part
at token 2, a 0.86-nat gap (§9). llama.app cannot load the 13.35 GiB devstral
file on this machine, so that file has no external check.

## 11. Reproduce

```
make -j8
sh tools/models.sh 3 32                        # the §6 baseline, writes bench/models-<date>.tsv
sh tools/models.sh 3 32 --compare bench/models-2026-12-10.tsv
./proteus --bench                        # §4 kernel tables
./proteus --selftest                     # §10 correctness + disk
./proteus --int8-check                   # int8 error and speed
./proteus --inspect Models/<any>.gguf     # what a file holds, and can it run
./proteus -m Models/<model> -p "<prompt>" -n 0 --no-batch   # A/B the prompt path
./proteus -m Models/<model> -p "<prompt>" -n 0 --no-resident # force streaming
llama cli -m <file> -p "<same prompt>" -n 32 -t 8 -st             # the §9 reference
```

Repeat each row three times and take the median: this machine spreads up to 6%.

## Appendix A. Earlier per-experiment notes (13 December)

These were written as §9 subsections and are kept here, in date order, so §9
stays the current state and the report can be read from the top. Nothing in this
appendix is part of the summary table at the top. The notes run 9p to 9ab; there
is no 9n.

### 9p. The prompt tile with the prompt tokens in the lanes (13 December)

The 16-value tile keeps four values of one token in the lanes, so its eight
accumulators are eight tokens. llama.cpp turns that around: its lanes are output
rows, and one scale multiply serves eight rows. This kernel turns it around the
other way, which fits this loop: the lanes are the eight prompt tokens of the
tile and one pass is four output rows deep. One weight vector gives four values
to every token, so one dpbusd holds four values of all eight tokens and one
multiply covers 128 products where the 16-value tile needs eight. The weight
read is the same nibble blocks, so no wider copy of the weights is needed.

**Kernel, one core, 2048 x 5632, eight tokens, 100 runs:**

| core | 16-value tile | tokens in the lanes |
| --- | --- | --- |
| fast core | 98.9 GFLOP/s | 149.0 GFLOP/s |
| small core | 29.2 GFLOP/s | 36.5 GFLOP/s |

**App, prompt kernel seconds:**

| model | prompt | 16-value tile | tokens in the lanes |
| --- | --- | --- | --- |
| 1.3B | 1000 tokens | 13.94, 17.52, 16.29 | 13.11, 13.00, 13.71 |
| qwen3vl-8B | 250 tokens | 18.18 | 16.78 |

The old form swings by 4 s between runs on the same command; the new one stays
inside 0.8 s.

**The gate found a bug, not a rounding step.** The first version ran the whole
8-token tiles and returned. A prompt slice whose token count is not a multiple
of eight kept the old value for its last tokens, and four of the six goldens
changed. The tail now runs through the 16-value loop for its own tokens. After
that fix five of six replies match the baseline byte for byte.

**Per-model decision.** The two forms add the same products in a different
order, so a token can flip. Measured against the 16-value tile, the top-1 token
is the same on all six models and the top-100 error is:

| model | top-100 error | reply |
| --- | --- | --- |
| deepseek-coder-1.3B | 5.33e-03 | same |
| gemma-4-E2B | 0.00e+00 | same |
| Qwen3-VL-8B | 1.64e-02 | same |
| Kimi-VL-A3B | 0.00e+00 | same |
| Qwen2.5-Coder-14B | 1.84e-02 | same |
| Devstral-Small-24B | 8.40e-02 | changed |

Devstral is over the 2e-2 limit. That, and the app measurement in §9q, is why
the token-in-lane form is not the default: `mh_profile_tile_tokens()` returns 0
for every model file and `MH_I8_TILET=1` pins the other form for a run. §9q has
the numbers: the token-in-lane tile is 1.5x faster in the isolated loop but
costs 2x the prompt in the app.

The remaining gap to llama.cpp on prompt processing is not in this loop: the
store feeds the tile at about 9 GB/s here, and llama.cpp sustains about 39 GB/s
of weight reads over the same passes on these files. That is the next lever.

### 9q. Which tile the prompt keeps, and the quantization that was not the gap (13 December)

Three forms of the prompt tile on one 1.3B run of an 882-token prompt, kernel
seconds:

| form | kernel | ffn down | ffn gate + up |
| --- | --- | --- | --- |
| 16-value tile (default) | 13.14 | 5.53 | 4.16 |
| tokens in the lanes (§9p) | 26.26 | 15.06 | 5.69 |
| no tile (`MH_BATCH_MIN=200`) | 17.92 to 23.36 | 4.96 to 6.50 | 6.90 to 8.95 |
| float tile (`--no-int8-tile`) | 32.26 | 13.93 | 9.54 |

So the int8 tile is the right prompt path, the 16-value form is the right one of
the two, and the token-in-lane form is a regression in the app: it was faster in
the isolated loop because the activation stayed in L2 there. It reads eight
bytes per value it quantized (one 32-byte vector holds four values of eight
tokens), and on a 5632-wide plane that turns a 5.5 s matvec into a 15 s one. It
stays behind `MH_I8_TILET=1`.

Three things this measurement settles:

1. **The wide plane is not a missing quantization.** An earlier note here said
   ffn down was Q6_K. It is Q4_K in this file, and the tile does reach it. The
   Q6_K tensors are `attn_v` of twelve layers and `output.weight`: together a
   fraction of one qkv matvec, not the 57% the earlier note claimed.
2. **The store is not the limit.** The same run reports 0.00 s of disk wait and
   11.66 GiB from RAM in 3511 blocks, with the kernel at 88% of the wall time.
3. **What is left on this plane is the tile's own rate.** ffn down runs at
   2 x 2048 x 5632 x 59 values per call in 5.53 s over 360 calls: about 89
   GFLOP/s, against 233 GFLOP/s for gate + up. Closing that gap is a kernel job
   on the 16-value form, not a new quantization.

**The tile's step, at the width where it is used.** The prompt tile used one int8
step per 16 values, and `--int8-check` compared it at 5632 wide only, against the
6e-2 ceiling that belongs to the two-level per-call kernel. At 13824, the 14B
feed-forward width, the tile read 6.12e-02: over. `vpdpbusd` scales one lane of
four values, so the tile can use one step per 4 values with no instruction in
the inner loop. That reads 3.72e-02 at 5632 and 3.51e-02 at 13824 (rms 2.85e-03
and 2.54e-03), so the 6e-2 ceiling holds for the tile at both widths.

The step is one per 4 values only from 8192 to 16384 wide. The check measures
5.03e-02 at 5632 with one per 16, under the ceiling, so that width keeps the
cheaper form and every model whose planes are that wide keeps its text. The 24B
file has 32768-wide planes, and no check covers that width, so they keep the
16-value step too, and its recorded reply does not move. The eight-row repacked
tile and the token-in-lane form read two scales per group by layout, so the prep
builds both copies; `MH_I8_STEP4=0` pins the 16-value form for an A/B. All six
golden replies match the baselines with this form.

`make tilegate` runs both wide files, six prompts each, against the float tile.
The 14B is under the 2e-2 limit on all six, worst 1.07e-02. The 24B was over it
on all six: 5.77e-02, 2.24e-02, 8.91e-02, 4.64e-02, 3.42e-02, 5.33e-02, with
the top-1 token the same on every prompt. So the one-level tile moved that
file's distribution well past the gate while the first token stayed, and the
reply change recorded for it came after the first token.

**The gate now covers five files.** `make tilegate` runs the 1.3B, the 8B and
gemma with two prompts each, and the 14B and the 24B with six. The 1.3B, the
only file on the eight-row repacked tile, reads 2.02e-03 and 3.46e-03. The 14B
reads 1.07e-02 at worst, and gemma 1.56e-02.

**The 8B takes the second level on every plane.** Its 12288-wide planes take
the 4-value step and, in this build, read 1.70e-02 at worst on the six prompts
(9.84e-03, 1.21e-02, 4.84e-03, 9.93e-03, 4.53e-03, 1.70e-02). An earlier build
read 2.06e-02 on prompt 2 and that did not reproduce here, but prompt 6's
top-1 token sat on a tie that a one-level form can move. With the second level
the six read 8.23e-05 to 3.21e-04, top-1 same on all, and the 8B golden reply
is unchanged. The cost on the 95-token cache prompt: kernel 18.7 s against
10.2 s for the float tile (one level read 8.0 to 10.5 s), and the run 21.0 s
against 11.9 s. The cheap residue correction (`MH_I8_CENTER=1`) reads 2.1e-03
to 5.0e-03 with one level, but prompt 6's tie still moved, so it stays an A/B
switch and is not the default.

**gemma now has a Q4_0 tile.** A Q4_0 block is 32 nibbles and one fp16 scale,
the value is d*(q-8), so `vpdpbusd` over the 0..15 codes and the int8
activations gives the dot, and only 8*sum(x) per block is left to take off.
The tile keeps one int8 level with a step per 4 values, the lane width, and
folds the rounding residue of each block into the -8 sum: with
S = sum(x - step*q) over the block, the -8 term uses sum(x) - S, so the error
becomes sum((q-8)*res) instead of sum(q*res) and the large constant part of q
cancels. One plain level read 2.59e-02 on the worst prompt and moved its top-1
token. The corrected form reads 1.56e-02 at worst on the six prompts,
3.13e-03 at best, with the top-1 token the same on all six. `--int8-check` at
6144 wide reads max 2.18e-02 and rms 2.53e-03, under its 6e-2 and 8e-3 limits.
Two levels read 2.87e-04, but the second dot per block made the model slower
than the float pair path, so it is not the form that runs.

On gemma's 50-token cache prompt the tile's kernel takes 1.45 s against 2.16 s
for the float pair path, and the run 2.04 s against 2.79 s (median of 3 each,
-33% and -27%). The machine was noisy: the float kernel read 1.84 to 2.24 s.
All six golden replies still match, gemma included. Kimi is not in the gate:
int8 is off for a mixture of experts
(§7b), and `--int8-act` reads 3.96e-02 over the 2e-2 gate on the golden prompt.

**The 24B takes a second level on every plane.** The reference check shows where
the error sits: its 5120-wide planes read 4.54e-02 with one level, and its
32768-wide planes the same class. A second level with step1/128, the form the
per-call kernel uses, brings the 5120 plane to 3.39e-04 and the 32768 plane to
3.04e-04; the cost is one more dpbusd and one more fma per group. The width does
not pick the file: the 14B also has 5120-wide planes, and its one-level tile is
1.07e-02, under the limit. So the second level is a profile choice
(`mh_profile_i8_level2`): the 24B (32768-wide feed forward) and the 8B (12288)
take it on every plane, for their own reasons. On the same six prompts,
tile against float tile: 7.15e-04, 2.70e-04, 8.87e-04, 2.83e-04, 4.84e-04,
3.67e-04, top-1 same, and both files pass 12 of 12.

The per-call kernel was the other candidate. With the tile off it reads
6.63e-04, 2.65e-04, 5.52e-04, 2.24e-04, 1.95e-04 and 3.16e-04 against the float
kernel, so it passes too, but it costs 58.7 s of kernel time on a 90-token 24B
prompt against 31.3 s for the two-level tile (one level 33.1 s, float tile
41.3 s). The tile stays the path, and `MH_BATCH_MIN=200` runs the per-call form
for A/B. With the second level the devstral reply is the float reply ("The
primary colors are red blue green and yellow. The secondary colors are red
orange"), where the one-level tile made it say "The three primary colors are red
blue and green": the baseline was rewritten on 13 December, and the tile no
longer changes that file's text.

### 9r. Eight rows in the lanes, four tokens per pass (13 December)

The 16-value tile reads the quantized prompt once per two output rows (§9q).
This prototype reads it once per eight rows: the lanes hold eight output rows
and four prompt tokens go through per pass. The prompt chunk is a single 4-byte
load, broadcast to all eight lanes, so the prompt costs one byte per value
where the token-in-lane form cost eight.

The codes are repacked once into a byte per value, eight rows interleaved. That
is twice the bytes of a Q4_K nibble block, which is fine for a resident file and
not fine for a streamed one.

One fast core, 10 or more runs, GFLOP/s:

| shape | tokens | 16-value tile | eight rows |
| --- | --- | --- | --- |
| 2048 x 5632 | 8 | 103.9 | 123.8 |
| 2048 x 5632 | 59 | 119.3 | 140.8 |
| 5632 x 2048 | 59 | 118.7 | 153.9 |
| 5632 x 2048 | 59, small core | 31.8 | 58.8 |

The first version of the prototype ran at 77 GFLOP/s because the inner loop
carried a branch between the two 16-value halves and recomputed the token
pointer per chunk. Unrolling that loop into two runs of four chunks is what took
it past the current kernel.

### 9s. The eight-row tile in the engine (13 December)

The store now keeps one repacked copy per Q4_K tensor, built the first time the
tensor is asked for, and only when it holds the file whole: a streamed file has
no copy and keeps the 16-value tile. The copy is capped at 3 GiB and at the free
memory less 1.5 GiB, so a large resident file cannot fill ram. `MH_REP8=0` turns
the path off for an A/B.

1.3B, 882-token prompt, 8 threads, two runs each, `-n 0`:

| | 16-value tile | eight rows |
| --- | --- | --- |
| kernel | 12.63 s / 16.58 s | 10.16 s / 11.22 s |
| wall | 17.42 s / 22.86 s | 16.03 s / 17.54 s |
| weights read | 10.88 GiB | 4.33 GiB |
| rss | 1120 MiB | 2187 MiB |

The kernel is 20 to 32 percent faster and the run is faster in both pairs. The
repack is a one-off cost of about one second on the first prompt of a run; the
`other` time rose by that much and the second prompt in a session pays nothing.
The weight traffic falls by 6.55 GiB because the chunk loop, and its reads, are
skipped for these tensors.

Gates: top-100 logit error against the 16-value tile 8.67e-3, limit 2e-2, top-1
the same; `make check` passes; `tools/golden.sh` matches 6 of 6 with the new
path on.

`bench/k8_proto.c` holds the prototype with its build line. It is not part of
the build and nothing in the engine calls it yet. To use it the engine needs a
repack buffer per Q4_K tensor (twice the bytes), filled from the store on first
use and dropped for a streamed file.

### 9t. The eight-row tile on a streamed file: measured, rejected (13 December)

The same tile can run on a streamed file if each chunk is repacked into a
scratch buffer right after the read, and the tile then reads that. It was built
and measured, and it is slower. 14B, 882-token prompt, one run each:

| | 16-value tile | eight rows per chunk |
| --- | --- | --- |
| wall | 179.55 s | 243.82 s |
| kernel | 151.53 s | 192.65 s |

The reason is weight traffic per token. The chunk is read once either way, but
the tile re-reads it for each pass of tokens: the eight-row form reads twice the
bytes for four tokens per pass, where the 16-value tile reads the nibble bytes
for sixteen tokens per pass. That is eight times the weight traffic for each
token. A small model held whole does not feel it, because its kernel is bound by
instructions. A streamed file does: the chunk is far larger than the cache, so
every pass goes to the memory channels again. The chunk repack adds its own pass
over the bytes and does not pay for itself.

The streamed path therefore stays on the 16-value tile, and `MH_REP8` applies to
a file the store holds whole only.

### 9u. Streaming: the reads are not the limit (13 December)

Three levers were measured on the streamed 14B with the 882-token prompt, one
run each, same binary:

| lever | wall | disk read | kernel |
| --- | --- | --- | --- |
| baseline, batch 64, chunk 16 MiB | 172.46 s, 179.55 s | 94.78 GiB in 9585 reads | 151.53 s |
| `--batch 256` | 183.53 s | 28.10 GiB in 3618 reads | 158.20 s |
| `--chunk 32` | 180.70 s | 29.66 GiB in 3084 reads | 154.67 s |
| eight-row tile per chunk (§9t) | 243.82 s | 99.86 GiB | 192.65 s |

The batch lever removes three quarters of the disk reads and the wall time does
not move. So the reads sit under the kernel and are not the limit. The kernel is:
24.7 TFLOP of prompt work in 152 s is 163 GFLOP/s, against 260 GFLOP/s for the
same tile on the resident 1.3B and a 406 GFLOP/s ceiling from the threads.

The ceiling for the batch is now 256 so the knob exists for a machine where the
disk is slower than this one, but the default stays 64, because a wider slice
measured no better here. What would help is a cheaper tile for a sliced prompt:
the same weight bytes for more tokens per pass, or fewer idle thread-seconds at
the start and end of each pass. That is the next experiment, not a read tweak.

### 9v. Where the pool threads wait on a streamed file (13 December)

`MH_POOL_STAT=1` on the streamed 14B, 882-token prompt, 171.42 s:

| item | time |
| --- | --- |
| passes | 9618, one per chunk |
| caller: its own rows | 125.32 s |
| caller: waiting at the barrier | 18.78 s |
| workers: busy | 146.89 s each of 171.41 s (86%) |
| workers: idle | 24.52 s each |
| idle: late start of the pass | 10.70 s each |
| idle: tail of the pass | 9.78 s each |

A pass is 17.8 ms. In it a worker idles 2.55 ms: 1.11 ms before it gets the
work, 1.02 ms after it runs out, and 0.4 ms of the rest. The kernel also reports
24.39 s where a thread was ready but not running, over 11 tasks: eight pool
threads and three read helpers.

Two fixes were tried, one run each, same binary and prompt:

| fix | wall |
| --- | --- |
| finer split, twice the work items per thread | 180.38 s |
| read helpers at lower priority | 176.74 s |

Neither helps. The steal is already one relaxed atomic add, so smaller items
buy a shorter tail and pay it back in per-item prologue. Lowering the read
helpers does not shorten the late start (10.88 s against 10.70 s). Both were
removed.

The wall moves by about 5 percent between identical runs (171.42 to 180.38 s on
this prompt), so the next fix has to beat that to be seen at all. The idle is
14 percent of the run at most, and it is spread over 9618 short passes: the
count of passes, not the split inside one, is what to attack next.

### 9w. A longer worker spin on a streamed file (13 December)

The spin in the pool worker is not specific to a resident file: the same worker
loop and the same 500 pause loops run for both. It pays on a resident file
because one pass follows the next with nothing between them. On a streamed file
a chunk read sits between two passes, so the worker sleeps and pays the wake on
every pass. The count was made settable and raised, one run each:

| spin count | wall | late start | tail | disk io |
| --- | --- | --- | --- | --- |
| 500 (current) | 171.42 s | 10.70 s | 9.78 s | 77.95 s |
| 20000 | 175.59 s | 10.61 s | 8.77 s | 75.69 s |
| 800000 (about a millisecond) | 188.48 s | 9.69 s | 8.49 s | 84.76 s |

A spin long enough to cover the read gap does shorten the late start by a
second, and it costs more than it saves: eight threads spinning through a disk
wait take cycles from the three read helpers, and the disk time rises by 7 s.
The wall ends 17 s worse. The count stays at 500 and the switch was removed.

The idle on this file is not a wake problem that a spin can fix: with the read
gone the same code runs at 86 percent worker busy on the resident 1.3B, and here
it runs at 86 percent too. The missing time is under the kernel, not in the
handoff.

### 9x. Where the 26 s outside the kernel goes (13 December)

The run line prints `other` as the wall time less the kernel and the disk wait.
`MH_OP=1` now also times the whole layer body, so the parts can be separated.
Streamed 14B, 882-token prompt, one run, 174.05 s, other 26.62 s:

| part | time | share of the run |
| --- | --- | --- |
| matvec calls (kernel with the reads inside them) | 149.09 s | 86% |
| attention math: qk dots followed by softmax and v | 16.15 s | 9.3% |
| layer glue: norms, rope, silu, residual | 7.76 s | 4.5% |
| outside the layers: load, tokenize, final norm, sample | 1.05 s | 0.6% |

The arithmetic: layer bodies take 173.00 s. Take away the matvec calls and the
attention block and 7.76 s is left for the glue. Take the layers from the wall
and 1.05 s is left outside them. The rest of `other` is read time that sits
inside a matvec call but outside the kernel clock, about 2.6 s, which is the
known overlap in that accounting.

**Is it worth fixing?** The attention block is. It moves 390 GFLOP of qk and av
work in 16.15 s, which is 24 GFLOP/s. The inner loop calls one 128-value dot per
key, per query head and per token, so each call does four vector loads and a few
fused multiply-adds and then returns. Blocking the loop over keys would reuse a
query row from registers and should give 2 to 3 times the rate, about 8 to 10 s
of the run (5 percent). It also sits on the critical path: a layer cannot start
its feed forward until the attention is done, so the time is wall time.

The glue is not worth touching. It is 7.76 s over 891 tokens and 48 layers for
about 1.5 G elements of norms, rope, silu and adds, and it is spread over many
small loops. A rewrite would earn a second or two.

### 9y. The attention block: blocking the key loop loses (13 December)

The block moves about 390 GFLOP of qk and av work in 16.15 s, 24 GFLOP/s. Three
shapes were tried on the prompt, one run each, streamed 14B:

| shape | attention | wall |
| --- | --- | --- |
| one key per pass, as before | 16.15 s | 174.05 s |
| four keys per pass | 22.28 s | 176.86 s |
| four keys per pass, arrays for the accumulators | 22.76 s | 170.65 s |
| two keys per pass | 20.06 s | 174.47 s |
| one key per pass, attention blocks of 32 tokens | 46.06 s | 193.39 s |

Every four-key and two-key form gave the same logits, bit for bit, once the sum
used the order of the one-key assembly; a plain left-to-right C sum moved the
top 100 by 1.6e-2 of the largest logit, close to the 2e-2 gate, which is why the
order was matched rather than accepted.

The reason the one-key order wins is the cache, not the call. It reads one k row
and uses it for every token and every head of the group, forty dots. The blocked
forms keep the query row in registers but re-read the k rows once for each token
and head pair, and forty query rows of 512 bytes do not fit in L1, so each dot
starts to wait on L2. The larger attention block of 32 tokens makes the score
scratch 570 KB per thread and loses more.

Blocking further needs four accumulators per dot for every row in flight, which
is sixteen registers for four rows, and that is where the exact order stops the
tiling. The block stays as it is. A change of sum order would make the tiling
possible, and it lands at 1.6e-2 of the largest logit, inside the gate but with
little room, so it would need its own decision about the gate, not a kernel
rewrite.

### 9z. A tiled attention block: the shift is over the gate, the exact form is not faster (13 December)

The tiled form reads one key row and uses it for four query rows, five loads per
eight values instead of eight. That needs a sum that runs left to right over the
hidden size, which moves the scores. Measured on the 14B, logits against the
one-key block:

| form | top-100 error | gate 2e-2 | attention |
| --- | --- | --- | --- |
| four rows, left-to-right sum | 2.16e-02 | over | not measured |
| two rows, four-accumulator sum as before | 0.00e+00 | pass | 16.82 s |
| one key per pass, as before | 0 | pass | 16.15 s |

The permission to take a 1.6e-2 shift was not enough: the four-row form moved the
top 100 by 2.16e-2, over the limit, so it could not be kept. The two-row form
keeps the sum order of the one-row dot and is bit for bit the same, but it
measured 16.82 s against 16.15 s, so it is not faster either. Both were removed
and the block is unchanged.

The block does not move for any of these reasons. Six shapes have now been tried
(§9y and here) and all land between 16 and 22 s except the 32-token block at
46 s. Whatever holds it at 24 GFLOP/s is not the load count of the dot loop. The
next step is to time its three parts apart, the scores, the softmax and the value
mix, inside `MH_OP=1`.

### 9aa. The attention block split in three (13 December)

`MH_OP=1` now times scores, softmax and the value mix apart. Each worker adds
its own seconds under a lock, so the three numbers are thread seconds; the block
figure is wall time. Streamed 14B, 882-token prompt, one run, 173.23 s:

| part | thread seconds | wall at eight threads | share of the block |
| --- | --- | --- | --- |
| scores (qk dots) | 16.48 s | 2.1 s | 13% |
| softmax | 7.11 s | 0.9 s | 6% |
| value mix (weighted sum of v) | 83.73 s | 10.5 s | 78% |
| whole block | 107.32 s | 16.05 s | 100% |

The value mix is the target, and it is not close. It moves the same 195 GFLOP as
the scores, at 19 GFLOP/s against 95 for the scores. The reason is the shape of
the loop: for every key and every one of the forty rows it calls a 128-value
scale and add, which reads the output row, adds, and writes it back, three
memory operations for every two flops, and a call for every row of every key.

The fix is to turn it round: hold one row of the output in registers, walk the
keys for that row, and write the row back once. Two hundred and thirty million
call and read-modify-write rounds go away. That is a value-mix kernel of its own,
not a change to the scores, and it is where the next attempt goes.

### 9ab. The value mix, one output row in registers (13 December)

The value mix walked the keys on the outside and called a 128-value scale and add
for every key and every one of the forty rows, so each call read the output row,
added, and wrote it back. Now one row of the output stays in eight registers
(sixty-four values at a time), the keys are walked for that row, and the row is
written once. The multiply is a separate instruction from the add, in key order,
which is the same arithmetic in the same order as before.

Streamed 14B, 882-token prompt, one run each:

| | before (§9aa) | after |
| --- | --- | --- |
| value mix, thread seconds | 83.73 s | 46.19 s |
| attention block, wall | 16.05 s | 11.62 s |
| whole prompt | 173.23 s | 169.78 s |

Logits against the old loop: 0.00e+00 on the top 100, so the change is not
lossy. `make check` passes and `tools/golden.sh` matches 6 of 6.

The value mix is still the largest part of the block at 46 s of thread time. Two
rows per pass would halve the key-row reads again, and the scores at 16.6 s are
next.

### 9ac. A routed streamed prompt in one slice (14 December)

The prompt slice was 64 tokens for every model, so a 111-token prompt prefilmed
as two slices of 64 and 47. A streamed routed model reads a different set of
experts for each prompt, so the second slice is a second read of nearly the whole
file. Kimi, 111-token prompt, 1 token out, 12 cpus, one run each:

| Kimi, 111 tokens | wall | disk read | kernel | disk wait |
| --- | --- | --- | --- | --- |
| two slices of 64 (before) | 27.95 s | 17.99 GiB in 106,390 reads | 9.93 s | 15.87 s |
| one slice of 111 (now) | 24.96 s | 12.71 GiB in 102,906 reads | 7.99 s | 14.87 s |

`fwd_prompt_slice` now gives a routed streamed file the whole prompt as one
slice, up to `MH_BATCH_MAX`. A dense streamed file keeps 64: the same prompt on
the 14B took 18.29 s in one slice against 16.74 s in two, because a 111-token
tile ran 140 ms a token against 122 and its second slice was hidden behind the
kernel (wait 11% at 64).

The tile gate was `g_batch_max` too, so a slice above 64 fell back to the 4-token
kernels. The 14B, 111 tokens, one slice, one run each:

| 14B, 111 tokens | wall | disk read | kernel |
| --- | --- | --- | --- |
| two slices of 64 | 16.74 s | 21.61 GiB in 2,256 reads | 13.56 s |
| one slice, old tile gate | 34.88 s | 14.81 GiB in 1,649 reads | 32.23 s |
| one slice, tile gate at `MH_BATCH_MAX` | 18.29 s | 14.79 GiB in 1,648 reads | 15.57 s |

The gate is `MH_BATCH_MAX` now, because each tile kernel takes a tail of its own
width. A later run of the same two-slice default read 21.58 GiB in 18.44 s with a
15.54 s kernel: the kernel column moves with the machine's load, the bytes do
not. `make check` passes and `tools/golden.sh` matches 9 of 9.

### 9ad. The latent attention read per token (14 December)

A 20-token Kimi prompt read 12.70 GiB and did 102,905 reads, and 96,988 of them
were under 64 KiB and carried 3.69 GiB. The shape count said why: `fwd_mla.c`
called `ws_matvec_rows` once per token and per head for k_b (512 by 128) and for
v_b (128 by 512), so a 111-token prompt read each of those blocks 111 times: 27
layers x 16 heads x 111 tokens calls. The block is small, so the cost was not the
bytes alone: every call is a wait of its own.

Both products are now `ws_matvec_rows_batch` over the whole slice, one read per
head. Kimi, 111-token prompt, 1 token out, one run each:

| Kimi, 111 tokens | wall | disk read | reads | kernel | disk wait |
| --- | --- | --- | --- | --- | --- |
| before (9ac) | 24.96 s | 12.71 GiB | 102,906 | 7.99 s | 14.87 s |
| now | 8.19 s | 9.08 GiB | 7,867 | 5.51 s | 1.90 s |

The file's experts are 9.14 GiB of the 9.82 GiB, so 9.08 GiB is one union of
experts plus the blocks that every pass reads: the per-token reads are gone. A
decode step has one token, so its rate does not change. `make check` passes and
`tools/golden.sh` matches 9 of 9.

### 9ae. The per layer input read per token (14 December)

Gemma has a second per token path of the same kind as 9ad. `fwd_ple_prepare`
read `ple_proj` once per token, and every layer read `inp_gate[l]` and
`proj[l]` inside the token loop: 35 layers x 111 tokens x 2 calls, and 111
calls for the projection. All three are `ws_matvec_batch` over the slice now,
one read per slice.

gemma-4-E2B, 111-token prompt, 1 token out, two runs each:

| gemma-4-E2B | wall | disk read | reads |
| --- | --- | --- | --- |
| resident, before | 3.29 s | 0 | 0 |
| resident, now | 2.87 s | 0 | 0 |
| `--mem 1200`, before | 7.95 s | 5.46 GiB | 9,075 |
| `--mem 1200`, now | 6.57 s | 3.88 GiB | 1,375 |

The streamed case loses 1.58 GiB and 7,700 reads: the reads that went with the
per token calls. The resident case gains from the call count alone. `make check`
passes and `tools/golden.sh` matches 9 of 9, gemma-4-E2B included.

### 9af. Reading the disk bytes in a run line (14 December)

A run with `-n 1` makes one decode step after the prompt. That step reads the
weights again for a streamed file, so its disk bytes are about two passes, not
one. Reading the numbers per tensor showed every chunk of `blk.8.ffn_down`
twice at the same offset, and `output.weight` once per pass: the second copy is
the decode step, not a fault in the read path. `-n 0` measures the prompt pass
alone.

Qwen2.5-14B, 111-token prompt, `-n 0`: 14.68 s, 14.86 GiB in 1,652 reads,
kernel 13.49 s (92%). The file is 8.37 GiB and a pass reads 7.4 GiB, so two
slices of 64 tokens read two passes. The pass is bound by the kernel, not the
disk: 13.49 s is 92% of the run.

Kimi, 111-token prompt, `-n 0`: 7.21 s, 7.93 GiB, kernel 5.10 s (71%). The
three-row tile is the right one for this shape: `--no-batch3` took 7.71 s with
5.58 s of kernel, and `--no-batch` 8.13 s with 5.61 s.

### 9ag. Why the routed experts run at half the dense rate (14 December)

Kimi, 111-token prompt, `-n 0`. A temporary per-plane timer split the 5.5 s of
kernel by the tensor a call reads:

| plane | kernel time |
| --- | --- |
| routed experts | 3.6 s |
| router | 0.01 s |
| everything else (attention, shared experts, output) | 1.9 s |

The routed work is 27 layers x 111 tokens x 6 experts x 3 matrices of 2048 by
1408: 311 GFLOP in 3.6 s, or 87 GFLOP/s, against 217 for the dense 14B. The
same phase reads 8.4 GiB, as 27 x 64 x 3 expert matrices of 1.62 MiB each.

That read size is the reason. `dd` on the same file, warm:

| read size | rate |
| --- | --- |
| 2 MiB, 600 reads | 1.7 GB/s |
| 64 MiB, 20 reads | 4.6 GB/s |

8.4 GiB at 1.7 GB/s is 4.9 s, which is the routed phase. The expert calls are
read-bound, so the GFLOP/s figure follows the disk, not the kernel. A dense 14B
plane is one 7 to 58 MiB call at the higher rate, and it runs the int8 tile,
which a routed model keeps out because that kernel moves the logits.

What was tried and rejected:

- The tile from two tokens for a routed model (`mh_profile_batch_min` 2): the
  expert calls carry 2 to 30 rows, so the tile looked right. Pinned A/B on Kimi,
  three pairs, kernel 4.29 s against 4.04 s with 8. The three-row tile pads a
  four-token call to twelve rows of weight passes. Reverted; the profile keeps 8.
- `--int8-act` on Kimi: 5.42 s of kernel became 4.68 s, but it changes the
  logits, so it stays off by default.
- Chunk 32, 64 and 128 MiB on the 14B: disk io falls from 11.9 s to 6.8 s, but
  the kernel rises from 12.9 s to 17.2 s and the run from 14.1 s to 18.7 s. The
  16 MiB chunk stays.

The lever left is to read several expert matrices in one request: a 64 MiB read
carries about 40 of them and runs at 2.7 times the rate. That needs a per layer
prefetch buffer in front of the expert loop. Not written.

### 9ah. The span read for routed experts, tried and rejected (14 December)

The idea was 9ag's: read several expert matrices in one request. Two buffers of
the biggest expert tensor sat in front of the expert loop; every layer read the
span of expert rows it uses as one request per tensor, issued the next tensor on
a reader thread while this one computed, and ran each expert on the same kernel
from the buffer. A wider span than the buffer holds is split into groups
(`MH_SPAN_MB` set the group size).

Kimi, 111-token prompt, `-n 0`, pinned to 6 cores, load 3 to 5:

| variant | wall | disk read | reads | disk io | kernel |
| --- | --- | --- | --- | --- | --- |
| one request per expert | 11.94 s | 7.40 GiB | 5,846 | 6.87 s | 8.26 s |
| span, 8 MiB groups | 12.49 s | 7.61 GiB | 2,801 | 7.54 s | 8.58 s |
| span, 16 MiB groups | 13.04 s | 8.13 GiB | 2,153 | 8.38 s | 8.84 s |
| span, 24 MiB groups | 13.12 s | 8.30 GiB | 1,961 | 8.75 s | 8.81 s |
| span, whole layer | 18.7 s | 8.44 GiB | 1,650 | 12.16 s | 12.25 s |

The read rate did not rise. The 1.6 MiB requests ran at 1.08 GB/s and the 8 to
24 MiB ones at 0.94 to 1.0. The `dd` numbers in 9ag measured the page cache: the
file is 9.8 GiB, it does not stay in cache, and a real device read of this file
runs at about 1 GB/s whatever the request size. Bigger requests also cost more
bytes, because a span carries the gaps between the used experts.

Reverted, so the tree is back to one request per expert. One trap worth
recording: an early version skipped an expert whose span did not fit the buffer.
It looked 40% faster and was wrong; the runs above all compute every expert.

On this machine the lever in 9ag does not exist. What would move the routed
phase is a faster device or fewer bytes in the file, and fewer bytes changes the
logits.

### 9ai. The resident rule and the read queue, measured (14 December)

Idea 1 of the follow-up list was to let a file stay in RAM when it fits the
machine, not only when it fits half of the memory plan. The 14B file is
8.37 GiB and the machine has 15.6 GiB, yet it streams.

Forced, to see what it is worth (6 cores, 111-token prompt, `-n 0`):

| 14B, 111 tokens | wall | disk read | kernel |
| --- | --- | --- | --- |
| streamed | 25.27 s | 14.61 GiB | 23.61 s |
| resident, rule bypassed | 22.18 s | 0 | 19.93 s |

12% of prefill, because prefill is kernel bound. Decode is another story, 8
tokens out of a short prompt:

| 14B, decode | rate | disk read |
| --- | --- | --- |
| streamed | 0.31 tok/s | 60.64 GiB |
| resident | 1.32 tok/s | 0 |

4.3 times, and that is what a chat or an agent turn feels.

The rule still holds, and the numbers say why. On this machine MemAvailable is
11.3 GiB, so the plan total is 85% of it, 9.6 GiB, and half of that is 4.8 GiB.
The 14B file does not fit even the whole total with a usable context: 8.37 GiB
plus its 384 KiB per token means 1.5 GiB of k/v at 4,096 tokens, or 11.7 GiB at
its full 32,768. Making it resident would cap the context near 2,700 tokens.
That is a choice for the user, not a rule the engine can pick, so nothing
changed.

Idea 3 was more reads in flight. The read ring went from 3 slots and 3 reader
threads to 6 of each. With the file in the page cache the two builds were level
(Kimi, 111 tokens: 4.90 s against 5.51 s, kernel 3.39 against 3.84, second pair
both about 5 s), and a cold read of this file is device bound at about 1 GB/s
whatever the depth. No gain, reverted.

What that leaves for prefill: the kernel time itself. On a warm cache the 14B
spends 3.4 s of 4.9 s in its kernels and Kimi spends 3.3 s of 4.8 s; the read
path is no longer where the seconds are.

### 9aj. The image towers: no per-token read, but one thread (14 December)

The check was the same bug class as 9ad and 9ae: a weight file read once per
token instead of once for the whole image. All four towers were read line by
line, `vision.c` (Qwen2VL and gemma3 style), `vkimivl.c`, `vgemma4.c` and
`vlfm3.c`:

- every matrix goes through `mmv` or `mv`, which hands one pointer per token of
  the image to `ws_matvec_batch`, so the weights are read and decoded once per
  layer per image, not once per token;
- the patch embedding, the position grid and the clamp vectors are read whole
  once (`ws_load_full`, `ws_read_vector`);
- the norms and biases are small vectors, read once per layer per image;
- the projector (`mm.0`, `mm.2`, `mm.input_projection`) is called on the merged
  rows, again batched.

So the read path had nothing to fix. What the measurement found was worse: the
tower's weight store never got a thread count, so its pool stayed at one thread
and every matvec ran on the caller alone.

`--visioncheck` on `bench/golden/vision.png`, 6 cpus, the tower runs twice:

| tower | rows | before | after | row sum (must not move) |
| --- | --- | --- | --- | --- |
| Kimi VL | 100 | 15.98 s | 9.40 s | 8499.4709 both |
| Qwen3VL-8B | 64 | 9.51 s | 5.26 s | 41151.6325 both |
| gemma-4-E2B | 36 | 2.70 s | 2.10 s | 28351.2071 both |
| LFM3-Omni-2B | 64 | 5.94 s | 2.50 s | 10491.4041 both |

The full image prompt on Kimi VL: the tower goes 16.5 s to 9.5 s, the text
prefill stays at 10.3 to 10.8 s, so the run goes 27.3 s to about 20.2 s.

Two things were needed, and the second one was not obvious. A thread count on
the tower's store was the first. The second: the pool pins its caller to one
cpu, so a second store that read the affinity mask after the text pool started
saw one cpu and clamped itself back to one thread. `ws_avail_cpus` and
`ws_set_threads` now read the process mask once, at the first call, before any
pinning, and keep it. The profile line also printed "all 1 cpus" for an image
run for the same reason; it now prints before the pin.

`make check` passes and `tools/golden.sh` matches 9 of 9, the vision models
included.


### 9ak. Audio and video input (15 December)

The multimodal path now takes WAV audio and video frames (a folder of images,
8-bit 420 `.y4m`, or one image as a one-frame video). The code is native C in
`src/audio` and `src/vision`; no third-party library is used. Audio is decoded,
mixed to mono, resampled to 16 kHz with a windowed-sinc filter, then goes through
one of two mel frontends (`gemma4a` or `lfm3a`). The `gemma4a` and `lfm3a`
towers are Conformer and LFM2-style encoders. Video pairs frames for
`qwen3vl_merger` and `lfm3vl`; `gemma4v` and `kimivl` encode each frame.

Checks on temporary files (`sine16.wav`, 1.5 s 440 Hz 16 kHz, and three 256x256
frames, with `--visioncheck`):

| tower | input | rows | time | result |
| --- | --- | --- | --- | --- |
| gemma4a | 1.5 s sine | 38 | 0.2 s | finite, same on two runs |
| lfm3a | 1.5 s sine | 19 | 0.1 s | finite, same on two runs |
| gemma4v | 3 frames | 108 (3 slices) | 4.8 s | finite, same on two runs |
| lfm3vl | 3 frames / 3-frame y4m | 128 (2 slices) | 3.2 s | finite, same on two runs |
| qwen3vl_merger | 3 frames | 128 (2 slices, 3 deepstack) | 7.7 s | finite, same on two runs |
| kimivl | 3 frames | 300 (3 slices) | 30.0 s | finite, same on two runs |

End-to-end (`--greedy`): LFM3-Omni on the test tone says it is a single sustained
musical note; on the frames it describes a minimalist animation. Gemma-4-E2B and
LFM3-Omni both answer an audio prompt without an error, and Qwen3VL and Gemma-4
answer a video prompt. The image path is unchanged: `tools/golden.sh` matches 9 of
9, and `make check` passes, now including WAV resample, both mel frontends, Y4M
and frame-folder checks.

One deviation from llama.cpp: the video path uses the image minimum target area
(65536 pixels) so a small frame is not enlarged to its video minimum (4096),
keeping the still-image path bit-identical.
