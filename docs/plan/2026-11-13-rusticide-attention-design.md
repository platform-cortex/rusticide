<!--
SPDX-FileCopyrightText: 2026 Elio Severo Junior and contributors

SPDX-License-Identifier: MIT OR Apache-2.0
-->

# Grouped attention: Milestone B (Design)

Status: draft, 2026-11-13. Milestone B of the
[runtime adapters design](2026-11-02-rusticide-runtime-adapters-design.md),
which named "attention and RoPE" as the next performance step. Branch
`feat/attention`.

## Intent

Two things should get faster (owner, 2026-11-13): a long prompt should
be answered sooner, and decode should not slow down as a conversation
grows. Both run through the same code, the attention loop in
`rusticide-transformer`, so one milestone covers both.

## Facts from recon

Profiles on the M1 (`sample`, symbol build, 2026-11-13):

- Prefill of a prompt of about 1100 tokens: attention (`mix_rows`,
  `dot_rows`, `softmax` and its `expf`) takes about 40% of the work on
  TinyLlama and about 45% on Qwen2.5, about as much as all the matrix
  products together.
- Decode with about 300 tokens of context: attention is about 13%, and
  its share grows with the context.
- RoPE and the norms are under 1% of either.
- About half of decode thread time is rayon idle.

How attention runs today (`crates/rusticide-transformer/src/attention.rs`):

- `attend` runs one parallel item per (token, query head). Each item
  scores the whole causal slice of the cache with `dot_rows`, takes the
  `softmax` and mixes the values with `mix_rows`.
- Under grouped-query attention every key and value row is shared by
  `group` query heads (TinyLlama 32/4 = 8, Qwen2.5 14/2 = 7, BitNet
  20/5 = 4), yet each head re-reads it from memory. In prefill every
  token of the batch also re-reads the cache the tokens before it read.
- The `f32` kernels live in `rusticide-simd::float`, are
  `#[inline(always)]`, and run in every adapter; `avx2::float` compiles
  the same bodies with `fma` enabled. On `aarch64` FMA is baseline, so
  the portable bodies already fuse there.

## Goals

- Faster prefill of long prompts and faster decode at long context, for
  every family (`llama`, `qwen2`, `bitnet-b1.58`) and every adapter.
- **Logits bit-identical to today's**, on every adapter, for non-NaN
  inputs (the same bound the AVX2 `f32` bodies already carry). Parity
  with llama.cpp and bitnet.cpp is then unchanged by construction.
- Two new bench rows per model that measure exactly these two cases
  (see Measurement).

## Non-goals

- A different softmax, a vectorised `exp`, an online (streaming)
  softmax, or blocked "flash" attention: each changes the arithmetic.
  They are the next step if the numbers here stay far from llama.cpp
  (approach B below).
- RoPE tables or a faster RoPE: under 1% in every profile. The earlier
  design grouped RoPE with attention; the profile says it is not worth a
  change (design author's call).
- Scheduling of the matrix products (the other half of the decode idle
  time), the KV cache layout, or a longer context than the models allow
  today.
- New explicit NEON intrinsics, unless the M1 numbers show the portable
  bodies fall short (see Left to the builder).

## Anti-goals

- Different results on different machines or adapters.
- Any row of `bench:gate` getting slower, short prompts and short
  decode included, to make the long rows faster.
- `SIGILL` on a CPU the adapter was not detected for.

## Approaches

- **A. Group the work by key-value head, same arithmetic (chosen, owner
  2026-11-13).** Each key and value row is read once for all the query
  heads that share it, and in prefill for a block of tokens at once.
  Every score and every accumulation keeps its current order, so the
  logits stay the same bits. Expected: attention memory traffic falls by
  about the group size, in prefill and decode alike.
- **B. Blocked attention with an online softmax.** The largest prefill
  gain, but the logits change, parity must be re-proven on three models
  and near-ties become a risk. Held back until A is measured.
- **C. Prefill attention as matrix products.** Needs an `f32` matrix
  product kernel that does not exist, and the score matrix grows with the
  square of the prompt. Most work; its gain overlaps B's.

## Architecture

### Kernels

Two new `f32` kernels, generic in `rusticide-simd::float_group` next to
`float`'s `dot_rows` and `mix_rows`, `#[inline(always)]` like them. Both
read the cache through a `Window { rows, row_stride, offset, width }`
(row `i`'s window is `rows_i[offset..offset + width]`, `width` being
`head_dim`): the kernels need the head width as a parameter, and with it
the loose `rows, row_stride, offset` arguments would pass clippy's
`too_many_arguments` limit. `rusticide-kernels` re-exports `Window`.

- `score_group(queries, window, scale, out, out_stride)`:
  `queries` holds `q` queries of `head_dim` each, back to back. For every
  row, in row order, it scores all `q` queries against the row's window
  before moving to the next row, so the row is fetched once. Query `j`'s
  score for row `i` lands in `out[j * out_stride + i]`. Each score is
  `dot(query_j, window) / scale`, the exact expression `dot_rows`
  computes.
- `mix_group(weights, weight_stride, window, out)`: the
  mirror. For every row `i`, in row order, it adds
  `weights[j * weight_stride + i] x window` into output `j` (the `j`-th
  `head_dim` slice of `out`) for all `q` outputs. Each output slot sees
  its rows in the same ascending order `mix_rows` uses, with the same
  fused `mul_add`.

The score stride (design author's call) leaves room after each query's
shared-row scores for its in-block scores, so every (token, head) score
row is contiguous for `softmax`. Queries and outputs stay packed: a unit
gathers its `b x group` queries from the token-major `query` buffer into
per-worker scratch, and scatters its outputs back into `mixed` after
mixing (design author's call). The copy is `b x group x head_dim` floats
per unit, small next to the cache rows the unit reads, and it keeps the
kernel signatures free of query and output strides. Because a unit's
outputs are not one contiguous chunk of `mixed`, units write their
results into per-unit scratch, and the scatter into `mixed` runs after
the parallel region (or through any other split that stays in safe
code; the builder picks).

Both join `F32Kernels`, behind facade functions in
`rusticide-kernels/src/facade.rs`. The portable adapter takes the
generic bodies; `avx2::float` wraps them with the `fma` proof the way it
wraps `dot_rows` today; NEON keeps the portable ones. The bounds rules
(`out`, rows and queries bound the work; rows stop at `out_stride` or
`weight_stride`; a window past the row scores zero or adds nothing; a
zero stride or width is one) match the existing kernels.

Bit-identity holds because the grouped kernels compute, per output
value, the same expression in the same order as the per-head kernels;
only the loop nesting changes. Tests assert it bit for bit against the
per-head kernels on every adapter, with offsets, tails, several group
sizes and rows past the window.

### Attention

`attend` changes its unit of parallel work from (token, query head) to
(block of tokens, key-value head):

- A unit holds the `group` query heads of one key-value head for `b`
  consecutive tokens, so `b x group` queries.
- Causality: token `t` sees rows `0..=start + t`. The rows every token of
  the block sees, `0..=start + t0` for the block's first token `t0`, go
  through `score_group` and `mix_group` at once. The few rows inside the
  block (at most `b - 1`) are scored and mixed per query, after the
  shared rows, with the existing `dot_rows` and `mix_rows`, so each slot
  still sees its rows in ascending order.
- `softmax` still runs on each (token, head) score row on its own,
  unchanged.
- Scores live in per-worker scratch (`for_each_init`, as today):
  `b x group x rows` floats.

Decode has one token, so its units are just the key-value heads: two
for Qwen2.5, fewer than the M1's cores. Decode therefore splits each
key-value head's query heads into subgroups, and one pool unit is
(key-value head, query subgroup). Each unit scores its queries against
every cached row with `score_group`, runs `softmax` per query over the
full row and mixes with `mix_group`, so every query keeps its arithmetic
whole; the cache rows are still shared inside a subgroup. Below 256
cached rows each unit is one query head, the parallelism decode had
before grouping, so short decode keeps its speed: cutting short caches
to 4 units cost TinyLlama's short `decode` about 5-6% on the M1. From
256 rows on, each group is cut into subgroups aiming for 4 units
(`DECODE_UNITS`, tuned on the M1), where `decode_long` is fastest. All
units go to the pool as one flat list: a nested split (key-value heads,
then subgroups inside each) sometimes collapsed Qwen2.5's short `decode`,
and the flat list removed those collapses.

The first plan split scoring by row ranges and mixing by column ranges
of `head_dim` instead. Measured on the M1 it lost on both ends
(implementation ruling, 2026-12-01): two parallel regions and a copy of
the scores per layer cost more than a one-token step gains (Qwen2.5
`decode_long` 80 to 72 tokens/s), and below its cutoff the single-thread
path cost TinyLlama's short `decode` 9%. Splitting mixing by row ranges stays out
for any design: it would need a reduction that reorders the sums.

The new code goes in its own module in `rusticide-transformer` (for
example `grouped.rs`), since `attention.rs` is at 241 lines; `Heads::mix`
and the per-head kernels stay for the in-block rows.

### Measurement

Two rows per model in `rusticide-bench` (`e2e.rs`), next to
`e2e/<model>/decode` and `e2e/<model>/prefill`:

- `e2e/<model>/prefill_long`: prefill of about 1024 tokens, built by
  repeating the tokens of `PREFILL_PROMPT` (no new prompt text is
  committed). Tokens per second, as `prefill`.
- `e2e/<model>/decode_long`: 64 greedy tokens decoded after that
  prefill, so with about 1024 tokens already cached. Tokens per second,
  as `decode`.

The rows land first, on today's code, and the baselines of both machines
(M1 and iMac Pro) are re-recorded with them before any attention change,
so the gate compares the new code against the old on the new rows. Like
every baseline rewrite, that is a reviewed change.

For context, not as a gate: `llama-bench -p 1024 -n 64` and
`-d 1024 -n 64` on the same machines for TinyLlama and Qwen2.5, and the
nearest bitnet.cpp equivalent for BitNet.

### Logits proof

The BitNet milestone's local logits hash covers only TinyLlama and
Qwen2.5, short prompts and the M1, so it never runs the new paths (blocks
with in-block rows, the decode split, BitNet, AVX2). A new one is
recorded on today's code before any attention change (design author's
call), on both machines, kept local and never committed like the old
one:

- all three models;
- the existing reference prompts as before, plus the ~1024-token
  prefill of the bench rows, in one batch and in two chunks;
- 64 decode steps after that long prefill, so decode runs in its
  long-context regime (fewer, larger units).

Every task that touches attention or the kernels ends by matching it.

## Success

- `mise run test:reference` passes on both machines with the default
  adapter, and the new logits hash (see Logits proof) matches before and
  after, on both machines.
- Pass bar (owner, 2026-11-15): `prefill_long` and `decode_long` both
  improve by more than the gate's 0.05 tolerance on both machines, and no
  other row regresses beyond it. With attention at about 40-45% of long
  prefill, a 4-8x cheaper attention would put `prefill_long` at roughly
  1.4-1.6x today; that is an estimate, not the bar.
- Checkpoint: once the gate numbers exist on both machines, work stops
  and they go to the owner before the docs, Results and release tasks
  run. A result under the bar is not integrated; the owner then decides
  between approach B, explicit NEON bodies, or closing the milestone.
- The results, with the llama.cpp context numbers, are written into this
  document's Results section, in both languages.

## Constraints

- Every rule in `AGENTS.md`: strict TDD, 100% coverage, no
  `unwrap`/`expect` in production code, files under 300 lines, ASCII
  only, SPDX headers, MSRV 1.98, `unsafe` only in `rusticide-alloc` and
  `rusticide-simd`.
- `#[inline(always)]` on the new generic bodies, so the AVX2 wrapper
  compiles them with `fma` (see the note in `rusticide-simd::float`).
- Never `target-cpu=native` in committed config.
- `bench:gate` before merge, on a quiet machine on AC power.

## Left to the builder

- The token block size `b`, and whether it adapts to the prompt length
  or the worker count; pick it from the M1 and iMac Pro numbers.
- The decode unit counts and the context where they change (the short
  `decode` row must not regress).
- Explicit NEON bodies for the two kernels, only if the M1 shows the
  portable ones losing to them; they must then match portable bit for
  bit, like the AVX2 ones.
- Module and function names inside `rusticide-transformer`.

## Results

To be written when the milestone is done.
