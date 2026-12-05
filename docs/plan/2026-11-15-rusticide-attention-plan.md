<!--
SPDX-FileCopyrightText: 2026 Elio Severo Junior and contributors

SPDX-License-Identifier: MIT OR Apache-2.0
-->

# Grouped Attention Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use
> superpowers:subagent-driven-development (recommended) or
> superpowers:executing-plans to implement this plan task-by-task. Steps use
> checkbox (`- [ ]`) syntax for tracking.

**Goal:** long prefill and long-context decode get faster on every family
and adapter, with logits bit-identical to today's.

**Architecture:** first measure and fingerprint today's code: two new
bench rows and a local logits proof. Then two grouped `f32` kernels that
read each cache row once for every query head sharing it, wired through
`F32Kernels`. Then `attend` switches its unit of work to (block of tokens,
key-value head) for prefill and splits decode by row ranges (scores) and
column ranges (mixing). The iMac Pro steps wait for the owner's return.

**Tech Stack:** Rust 2024, rayon, `rusticide-simd`, `rusticide-kernels`,
`rusticide-transformer`, `rusticide-bench`, llama.cpp `llama-bench` for
context numbers.

**Spec:** `docs/plan/2026-11-13-rusticide-attention-design.md` (read it;
"Architecture" fixes the arithmetic order every task must keep).

## Global Constraints

- MSRV 1.98, toolchain pin unchanged; no API newer than 1.98.
- `unsafe` only in `rusticide-simd`; every block has a `// SAFETY:`
  comment and Miri covers it.
- No `unwrap`/`expect` in production code; 100% coverage; files under 300
  lines, tests included; ASCII only; SPDX headers; no comments unless an
  invariant is non-obvious.
- Bilingual docs; conventional signed commits (`git commit -S`), no
  attribution trailers. Commit only with the owner's approval of the
  task's commit, as for every plan in this repo.
- Never `target-cpu=native` in committed config.
- `#[inline(always)]` on every new generic `f32` body in
  `rusticide-simd::float_group`, under the same `clippy::inline_always`
  expectation as `float.rs`.
- Logits bit-identical for non-NaN inputs, on every adapter: every task
  from Task 4 on ends by matching the logits proof (Task 2) on the M1,
  with the default adapter and with `RUSTICIDE_KERNELS=portable`.
- `bench:gate` on the M1 after Tasks 4 and 5, quiet machine, AC power.
- Ledger: `.superpowers/sdd/2026-11-15-rusticide-attention-plan/`
  (`progress.md`, `logits_proof.rs`, `logits-proof-<machine>-<adapter>.txt`,
  git-ignored).
- The iMac Pro (`ssh elio@192.168.18.146`) is on the owner's home LAN
  only and unreachable until they return: no task before Task 7 touches
  it, and no one retries ssh.

## Review Focus

1. A prompt whose length is not a multiple of the token block, including
   the smallest batch (2 tokens) and a block that ends exactly at the
   last token: same bits as the per-head path. Task 4 test
   `grouped_prefill_matches_per_head_for_every_block_tail`.
2. A batch that starts mid-cache (`start > 0`, a second chunk): causal
   slices start at `start + t0`, not at `t0`. Task 4 test
   `grouped_prefill_matches_per_head_after_a_cached_prefix`.
3. Decode right at and around the split cutoff (`rows` = cutoff - 1,
   cutoff, cutoff + 1) and with `head_dim` not a multiple of the column
   range: same bits as the per-head path. Task 5 test
   `split_decode_matches_per_head_around_the_cutoff`.
4. Group size 1 (no grouped-query sharing) and a head count not divisible
   by the worker count: Tasks 4 and 5 tests run group sizes 1, 2, 4 and 7.
5. Kernel inputs shorter than the strides promise (a short `out`, a short
   `weights`, a window past the row, zero width or stride): bounded work,
   never a panic. Task 3 test `grouped_kernels_bound_the_work_like_the_row_kernels`.

---

## Part 1: today's code, on the M1

### Task 1: the long bench rows and the M1 baseline

**Files:**

- Modify: `crates/rusticide-bench/src/e2e.rs`, `e2e_tests.rs`,
  `crates/rusticide-bench/src/lib.rs` (re-export), `src/main.rs`
  (`measure_model`)
- Modify: `crates/rusticide-bench/baselines/apple-m1-pro-8.json`

**Interfaces:**

- Produces: `pub const LONG_PROMPT_TOKENS: usize = 1024;`
  `pub fn long_prompt(tokens: &[u32], len: usize) -> Vec<u32>` (cycles
  `tokens` to exactly `len`; empty `tokens` gives an empty prompt);
  `e2e_metrics(name, model, decode_prompt, prefill_prompt, long_prompt, plan)`
  now also returns `e2e/<name>/prefill_long` (prefill of `long_prompt`)
  and `e2e/<name>/decode_long` (`DECODE_TOKENS` greedy steps after it).
- [ ] **Step 1:** Tests: `long_prompt_cycles_the_tokens_to_the_length`
  (`long_prompt(&[1, 2, 3], 7) == [1, 2, 3, 1, 2, 3, 1]`),
  `long_prompt_of_no_tokens_is_empty`; extend
  `e2e_metrics_time_decode_and_prefill_on_a_model` to expect the four
  keys in order `decode`, `decode_long`, `prefill`, `prefill_long` and
  `forwards == (runs + 1) * (2 + 3 + 4 + 2 * DECODE_TOKENS + 4)` for a
  4-token long prompt, and `resets == 4 * (runs + 1)`. Red.
- [ ] **Step 2:** Implement; `measure_model` passes
  `long_prompt(&prefill, LONG_PROMPT_TOKENS)`. Green; `mise run lint`.
- [ ] **Step 3:** `mise run bench:baseline` on the M1 (quiet, AC); the
  file gains 6 rows and the old rows stay within the gate's tolerance of
  the previous values (state the comparison in the ledger). The iMac Pro
  baseline is untouched here: its gate reports the new rows as `new`.
- [ ] **Step 4: Commit** `perf(bench): add the long prefill and decode rows`.

### Task 2: the logits proof on today's code

**Files:**

- Ledger only: `logits_proof.rs`, `logits-proof-<machine>-<adapter>.txt`

**Interfaces:**

- Produces: an integration test kept in the ledger and copied into
  `crates/rusticide/tests/` only while it runs (never committed), built
  like the BitNet plan's digest: `rusticide::models::registry()`, the
  three fixtures of `crates/rusticide/tests/fixtures/`. Per model it
  hashes (FNV-1a 64 over every logit's `to_bits()`, one hash per line,
  labelled):
  - each fixture prompt: `forward_batch(prompt, 0)`, then 8 greedy
    `forward` steps;
  - `long/one`: `forward_batch(long, 0)` with `long =
    long_prompt(encode(PREFILL_PROMPT), 1024)`, then 64 greedy steps;
  - `long/two`: `forward_batch(long[..512], 0)`,
    `forward_batch(long[512..], 512)`, then 64 greedy steps.
  `RUSTICIDE_PROOF=record` writes `logits-proof-<machine>-<adapter>.txt`
  to the ledger, `check` diffs against it and fails naming the first
  differing line. `<machine>` is the bench machine id.
- [ ] **Step 1:** Write it; run with `--release` and `RUSTICIDE_MODELS`
  on the M1, default adapter and `RUSTICIDE_KERNELS=portable`.
- [ ] **Step 2:** Record twice per adapter; the two records must be equal,
  else stop and report: the proof would be void.
- [ ] **Step 3:** No commit. Note in `progress.md` the commit the proof
  was recorded at.

## Part 2: kernels

### Task 3: the grouped kernels

**Files:**

- Create: `crates/rusticide-simd/src/float_group.rs` (+
  `float_group_tests.rs` if the 300-line limit needs it)
- Create: `crates/rusticide-simd/src/avx2/float_group.rs`
- Modify: `crates/rusticide-simd/src/lib.rs`,
  `crates/rusticide-kernels/src/{adapter.rs, facade.rs, lib.rs,
  portable/mod.rs, avx2/float.rs}`
- Modify: the design doc's Kernels section, both languages (signatures)

**Interfaces:**

- Produces in `rusticide_simd::float_group`:
  `#[derive(Clone, Copy, Debug)] pub struct Window<'a> { pub rows: &'a [f32], pub row_stride: usize, pub offset: usize, pub width: usize }`
  (row `i`'s window is `rows_i[offset..offset + width]`; a zero stride or
  width is one), and:
  - `pub fn score_group(queries: &[f32], window: Window<'_>, scale: f32, out: &mut [f32], out_stride: usize)`:
    query `j` is `queries[j * width..][..width]`; for every row `i` in
    ascending order, then every query, `out[j * out_stride + i] =
    float::dot(query_j, window_i) / scale`. Rows stop at
    `min(row count, out_stride)`; a slot past `out` or a missing query is
    skipped; a window past the row scores `0.0`.
  - `pub fn mix_group(weights: &[f32], weight_stride: usize, window: Window<'_>, out: &mut [f32])`:
    output `j` is `out[j * width..][..width]`; for every row `i` in
    ascending order, then every output,
    `slot = entry.mul_add(weights[j * weight_stride + i], slot)`. Rows
    stop at `min(row count, weight_stride)`; a missing weight or a window
    past the row adds nothing.
  `Window` replaces the design's loose `rows, row_stride, offset`
  parameters: with `width` added they would pass clippy's
  `too_many_arguments` limit.
- Produces in `rusticide_simd::avx2::float_group`: `score_group(token: Avx2, ...)`
  and `mix_group(token: Avx2, ...)`, the `avx2::float` pattern exactly.
- Produces in `rusticide_kernels`: `F32Kernels` fields
  `score_group: ScoreGroup`, `mix_group: MixGroup`; facade
  `pub fn score_group(...)`, `pub fn mix_group(...)` and a re-export of
  `Window`; portable takes the generic bodies, AVX2 the `*_with(proof)`
  wrappers, NEON inherits portable.
- [ ] **Step 1:** Tests in `float_group`:
  `score_group_matches_dot_rows_per_query_bit_for_bit` and
  `mix_group_matches_mix_rows_per_output_bit_for_bit` (random data from
  `fastrand` as in `avx2/float.rs`; group sizes 1, 2, 4, 7; widths 8, 12,
  19; offsets 0 and one head in; row strides 24 and 40; compare `to_bits`
  with one `dot_rows`/`mix_rows` call per query);
  `grouped_kernels_bound_the_work_like_the_row_kernels` (Review Focus 5).
  Red.
- [ ] **Step 2:** Implement the bodies. Green.
- [ ] **Step 3:** AVX2 tests `*_is_bit_identical_to_portable`, the kernel
  wiring tests (`the_adapter_runs_these_kernels` extended, facade routing)
  and the bodies. Green on the M1; the x86 tests run in CI's `gates` job
  (`gh workflow run cicd.yml --ref feat/attention` once the owner pushes
  the branch); locally run `cargo +nightly-2026-08-03 miri test -p
  rusticide-simd` for `aarch64-apple-darwin` and `x86_64-apple-darwin`
  with `MIRIFLAGS=-Zmiri-strict-provenance`, as the `miri` CI job does.
- [ ] **Step 4:** Update the design's Kernels section (both languages) to
  the `Window` signatures. `mise run ci:quick` green.
- [ ] **Step 5: Commit** `perf(kernels): add the grouped attention kernels`.

## Part 3: attention

### Task 4: grouped prefill

**Files:**

- Create: `crates/rusticide-transformer/src/grouped.rs` (+
  `grouped_tests.rs`)
- Modify: `crates/rusticide-transformer/src/attention.rs` (`attend`,
  `Heads` to `pub(crate)`), `lib.rs`

**Interfaces:**

- Consumes: `score_group`, `mix_group`, `Window` (Task 3); `dot_rows`,
  `mix_rows`, `softmax`.
- Produces: `pub(crate) const BLOCK_TOKENS: usize` (start at 16, tune in
  Step 4) and
  `pub(crate) fn attend_prefill(heads: Heads, cache: (&[f32], &[f32]), start: usize, block: usize, query: &[f32], mixed: &mut [f32])`;
  `attend` passes `BLOCK_TOKENS`, tests pass small blocks.
  A unit is (block of up to `BLOCK_TOKENS` tokens, key-value head). For
  the block's first token `t0` the shared rows are `0..=start + t0`
  (`score_group`, `mix_group`); token `t0 + k` then scores and mixes its
  `k` in-block rows with `dot_rows`/`mix_rows`, after the shared ones.
  Each (token, head) score row is contiguous at stride `start + t0 +
  BLOCK_TOKENS`, so `softmax` runs on exactly `start + t0 + 1 + k`
  scores. Queries gather into and outputs scatter from per-worker
  scratch; the scatter into `mixed` runs after the parallel region.
- `attend` calls `attend_prefill` when `tokens >= PARALLEL_MIN_TOKENS`;
  decode keeps today's path until Task 5. `Heads::mix` stays as the
  reference.
- [ ] **Step 1:** Tests comparing `to_bits` with a per-head reference
  (`Heads::mix` per (token, head), the cache sliced as `attend` does):
  `grouped_prefill_matches_per_head_for_every_block_tail` (tokens 2..=37
  with blocks of 1, 4 and `BLOCK_TOKENS`), `grouped_prefill_matches_per_head_after_a_cached_prefix`
  (`start` 5 and 33), group sizes 1, 2, 4, 7, `head_dim` 8 and 12. Red.
- [ ] **Step 2:** Implement. Green; the existing attention and decoder
  tests stay green unchanged.
- [ ] **Step 3:** Logits proof `check` on the M1, both adapters, and
  `mise run test:reference` (3/3). Any difference stops the task.
- [ ] **Step 4:** Tune `BLOCK_TOKENS` among 8, 16, 32, 64 on
  `prefill_long` and `prefill` (record the table in the ledger); then
  `mise run bench:gate` on the M1: no row may regress.
- [ ] **Step 5: Commit** `perf(transformer): group prefill attention by key-value head`.

### Task 5: split decode

**Files:**

- Modify: `crates/rusticide-transformer/src/grouped.rs` (+ tests),
  `attention.rs`

**Interfaces:**

- Produces: `#[derive(Clone, Copy, Debug)] pub(crate) struct DecodeSplit { pub(crate) min_rows: usize, pub(crate) row_range: usize, pub(crate) column_range: usize }`,
  `pub(crate) const DECODE_SPLIT: DecodeSplit` (start at `min_rows: 256`,
  `row_range: 128`, `column_range: 16`; tune in Step 4) and
  `pub(crate) fn attend_decode(heads: Heads, cache: (&[f32], &[f32]), split: DecodeSplit, query: &[f32], mixed: &mut [f32])`.
  Below the cutoff every key-value head runs `score_group`, `softmax` per
  query head and `mix_group` on the calling thread. At or above it:
  scoring splits each key-value head by row ranges into per-unit scratch
  (out stride = the range length), the ranges are copied into one
  contiguous score row per query head, `softmax` runs once per head over
  the full row, and mixing splits each key-value head by column ranges of
  `head_dim` (`Window { offset: kv_head * head_dim + c0, width: c1 - c0 }`,
  weight stride = rows), scattered into `mixed` after the region. Never a
  split by row ranges for mixing: it would reorder the sums.
- `attend` calls `attend_decode` for one token; the per-(token, head)
  production path is gone, and `Heads::mix` becomes `#[cfg(test)]`, the
  reference only.
- [ ] **Step 1:** Tests against the per-head reference:
  `split_decode_matches_per_head_around_the_cutoff` (Review Focus 3, with
  a `DecodeSplit` small enough to split 20-row caches and a
  `column_range` that does not divide `head_dim`), `single_thread_decode_matches_per_head` (rows below the
  cutoff), group sizes 1, 2, 4, 7. Red.
- [ ] **Step 2:** Implement. Green.
- [ ] **Step 3:** Logits proof `check` and `test:reference` on the M1,
  both adapters.
- [ ] **Step 4:** Tune the cutoff and range sizes on `decode` and
  `decode_long` (ledger table); `mise run bench:gate` on the M1: no row
  may regress, the short `decode` row included.
- [ ] **Step 5: Commit** `perf(transformer): split decode attention across the pool`.

### Task 6: M1 checkpoint (stop)

- [x] **Step 1:** `mise run bench:gate` on the M1, quiet and on AC; then
  `llama-bench -m <model> -p 1024 -n 64` and `-d 1024 -n 64` for
  TinyLlama and Qwen2.5, and the nearest bitnet.cpp run for BitNet.
  Record all in the ledger.
- [ ] **Step 2:** Report to the owner: the gate table, the pass bar
  (`prefill_long` and `decode_long` both better than the 0.05 tolerance,
  nothing else regressed) as met or not on the M1, and the llama.cpp
  numbers. Stop. A miss on the M1 goes to the owner now (approach B,
  explicit NEON bodies, or close); the x86 half waits for Task 7.

### Task 6a: register tiling (owner's ruling, 2026-12-04)

The M1 checkpoint missed the bar on `qwen2.5/prefill_long` (+4.4%) and
`tinyllama/decode_long` (+3.3%); attention is compute-bound there. The
owner chose register tiling inside the grouped kernels, bits unchanged.

**Files:**

- Modify: `crates/rusticide-simd/src/float_group.rs` (+ tests); the AVX2
  twin recompiles the same bodies.

**Interfaces:** `score_group` and `mix_group` keep their signatures.

- `score_group` scores a pair of rows against one query, loading each
  query block once into two row accumulators (an odd row runs alone);
  both rows are fed in the order `float::dot` uses and share
  `float::finish` for the tail and final sum.
- Query tiles were measured 20-50% slower on the M1: LLVM packed across
  queries with shuffles.
- `mix_group` keeps a 64-column tile (`COLUMN_TILE`) of each output across
  rows, adding rows in ascending order with the same fused product per
  slot.
- [x] **Step 1:** Tests: the tiled bodies equal `float::dot_rows` and
  `float::mix_rows` bit for bit for query counts 1 to 9, widths that are
  and are not multiples of `LANES` and of the tile, and missing slots.
  Red where a tile shape is new.
- [x] **Step 2:** Implement. Green; Miri on `rusticide-simd`.
- [x] **Step 3:** Logits proof `check` (neon and portable) and
  `test:reference` on the M1.
- [ ] **Step 4:** `mise run bench:gate` on the M1; report the pass-bar
  rows to the owner and stop again (Task 6, Step 2).
- [x] **Step 5: Commit** `perf(simd): tile the grouped attention kernels`.

## Part 4: the iMac Pro, after the owner returns

### Task 7: x86 before and after

Deferred by the owner's ruling (2026-12-05), not done: grouped attention
ships for arm64 first, and this task is the next step.

- [ ] **Step 1:** Confirm with the owner that the iMac is reachable;
  wait for load under 4. Sync the worktree at Task 1's commit
  (`rsync -a --delete --exclude target --exclude .git --exclude
  mise.local.toml ./ elio@192.168.18.146:~/rusticide-wt/`; build there,
  `zsh -lc`). Never commit or push from the iMac.
- [ ] **Step 2:** At Task 1's commit: `mise run bench:baseline` (the x86
  "before" with the long rows) and the logits proof `record`, `avx2` and
  `portable`, twice each, equal.
- [ ] **Step 3:** At the branch head: proof `check` for both adapters,
  `mise run test:reference` (3/3), `mise run bench:gate` against the new
  baseline, `llama-bench` as in Task 6.
- [ ] **Step 4:** Copy the x86 baseline back; report both machines'
  numbers against the pass bar to the owner and stop for the decision.
- [ ] **Step 5: Commit** (if the owner integrates)
  `perf(bench): re-record the iMac Pro baseline with the long rows`.

### Task 8: results, docs, release prep

- [x] **Step 1:** Write the Results section of the design (both
  languages): both machines' gate tables (the M1's; x86 deferred with
  Task 7), the tuned `BLOCK_TOKENS`,
  cutoff and ranges, the llama.cpp context numbers, and any decision the
  owner took at the checkpoints. Mark the design done.
- [x] **Step 2:** Update `AGENTS.md` (Project identity: last plan, next
  step as the owner names it) and the runtime-adapters design's
  Milestone B status (both languages). `mise run markdownlint`.
- [x] **Step 3:** `mise run ci:quick` on main-equivalent state; ask the
  owner before `mise run release:prepare` (approved, 2026-12-05).
- [x] **Step 4: Commit** `docs: record the grouped attention results`.
