// SPDX-FileCopyrightText: 2026 Elio Severo Junior and contributors
//
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Prefill attention grouped by (block of tokens, key-value head), so each
//! cached row is read once per block instead of once per query head.

use rayon::prelude::*;
use rusticide_kernels::{Window, dot_rows, mix_group, mix_rows, score_group, softmax};

use crate::attention::Heads;

/// The tokens of one prefill unit.
pub(crate) const BLOCK_TOKENS: usize = 8;

/// Per-worker scratch: a unit's gathered queries and its score rows.
#[derive(Default)]
struct Scratch {
    queries: Vec<f32>,
    scores: Vec<f32>,
}

/// One prefill batch: token `t` of `query` sits at position `start + t`
/// and sees the cache rows up to and including its own.
#[derive(Clone, Copy)]
struct Prefill<'a> {
    heads: Heads,
    keys: &'a [f32],
    values: &'a [f32],
    query: &'a [f32],
    start: usize,
    block: usize,
}

/// Writes into `mixed` every query head of every token of `query` attending
/// over the `cache` rows it sees, the same bits as [`Heads::mix`] per
/// (token, head). Units of up to `block` tokens and one key-value head run
/// on the pool into a unit-major buffer, scattered into `mixed` after.
pub(crate) fn attend_prefill(
    heads: Heads,
    cache: (&[f32], &[f32]),
    start: usize,
    block: usize,
    query: &[f32],
    mixed: &mut [f32],
) {
    let (keys, values) = cache;
    let block = block.max(1);
    let prefill = Prefill {
        heads,
        keys,
        values,
        query,
        start,
        block,
    };
    let (width, span) = (heads.kv_dim * heads.group, heads.group * heads.head_dim);
    let mut staged = vec![0.0; query.len()];
    let units = staged
        .par_chunks_mut(block * width)
        .enumerate()
        .flat_map(|(index, region)| {
            let unit = span * (region.len() / width);
            let outputs = region.par_chunks_exact_mut(unit).enumerate();
            outputs.map(move |(kv_head, out)| (index * block, kv_head, out))
        });
    units.for_each_init(Scratch::default, |scratch, (first, kv_head, out)| {
        prefill.unit(first, kv_head, out, scratch);
    });
    scatter(&staged, block, (width, span), mixed);
}

/// Copies each unit's outputs from the unit-major `staged` into the
/// token-major `mixed`, one block of `block` tokens at a time.
fn scatter(staged: &[f32], block: usize, (width, span): (usize, usize), mixed: &mut [f32]) {
    let region = block * width;
    let blocks = mixed.par_chunks_mut(region).zip(staged.par_chunks(region));
    blocks.for_each(|(target, source)| {
        let unit = span * (target.len() / width);
        for (token, row) in target.chunks_exact_mut(width).enumerate() {
            let heads = row.chunks_exact_mut(span).zip(source.chunks_exact(unit));
            for (head, outputs) in heads {
                head.copy_from_slice(&outputs[token * span..][..span]);
            }
        }
    });
}

impl Prefill<'_> {
    /// Mixes the `group` query heads of `kv_head` for the tokens of `out`
    /// from `first` on. Every token sees the first `shared` rows; token
    /// `first + k` also sees the `k` rows after them, scored and mixed
    /// after the shared ones, so every slot sums its rows in ascending
    /// order as [`Heads::mix`] does.
    fn unit(self, first: usize, kv_head: usize, out: &mut [f32], scratch: &mut Scratch) {
        let Heads {
            head_dim,
            group,
            kv_dim,
            ..
        } = self.heads;
        let tokens = out.len() / (group * head_dim);
        let shared = self.start + first + 1;
        let rows = (shared, shared - 1 + self.block);
        let window = Window {
            rows: &[],
            row_stride: kv_dim,
            offset: kv_head * head_dim,
            width: head_dim,
        };
        self.gather(first, kv_head, tokens, &mut scratch.queries);
        scratch.scores.resize(tokens * group * rows.1, 0.0);
        self.score(window, rows, &scratch.queries, &mut scratch.scores);
        self.mix(window, rows, &scratch.scores, out);
    }

    /// Writes each query's softmaxed scores, a `stride`-wide row each.
    fn score(
        self,
        window: Window<'_>,
        (shared, stride): (usize, usize),
        queries: &[f32],
        scores: &mut [f32],
    ) {
        let (group, scale) = (self.heads.group, self.heads.scale);
        let (shared_keys, inner_keys) = split_rows(self.keys, shared, window.row_stride);
        let shared_window = Window {
            rows: shared_keys,
            ..window
        };
        score_group(queries, shared_window, scale, scores, stride);
        let rows = queries
            .chunks_exact(window.width)
            .zip(scores.chunks_exact_mut(stride));
        for (index, (query, row)) in rows.enumerate() {
            let seen = shared + index / group;
            let inner = &mut row[shared..seen];
            dot_rows(
                query,
                inner_keys,
                window.row_stride,
                window.offset,
                scale,
                inner,
            );
            softmax(&mut row[..seen]);
        }
    }

    /// Adds each query's weighted value rows into its output in `out`.
    fn mix(
        self,
        window: Window<'_>,
        (shared, stride): (usize, usize),
        scores: &[f32],
        out: &mut [f32],
    ) {
        let (shared_values, inner_values) = split_rows(self.values, shared, window.row_stride);
        let shared_window = Window {
            rows: shared_values,
            ..window
        };
        mix_group(scores, stride, shared_window, out);
        let outputs = scores
            .chunks_exact(stride)
            .zip(out.chunks_exact_mut(window.width));
        for (index, (row, output)) in outputs.enumerate() {
            let inner = &row[shared..shared + index / self.heads.group];
            mix_rows(
                inner,
                inner_values,
                window.row_stride,
                window.offset,
                output,
            );
        }
    }

    /// Packs into `queries` the `group` query heads of `kv_head` for
    /// `tokens` tokens from `first` on, token after token.
    fn gather(self, first: usize, kv_head: usize, tokens: usize, queries: &mut Vec<f32>) {
        let span = self.heads.group * self.heads.head_dim;
        let width = self.heads.kv_dim * self.heads.group;
        queries.clear();
        for row in self.query.chunks_exact(width).skip(first).take(tokens) {
            queries.extend_from_slice(row.chunks_exact(span).nth(kv_head).unwrap_or_default());
        }
    }
}

/// Splits `rows` after its first `shared` rows of `row_stride` each.
fn split_rows(rows: &[f32], shared: usize, row_stride: usize) -> (&[f32], &[f32]) {
    rows.split_at_checked(shared * row_stride)
        .unwrap_or_default()
}

#[cfg(test)]
#[path = "grouped_tests.rs"]
mod tests;
