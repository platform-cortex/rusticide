// SPDX-FileCopyrightText: 2026 Elio Severo Junior and contributors
//
// SPDX-License-Identifier: MIT OR Apache-2.0

//! The grouped `f32` attention kernels of the portable adapter: several
//! queries against the same window of each row, tiled so that loaded
//! values are reused from registers.
//!
//! Every value is the expression [`crate::float::dot_rows`] or
//! [`crate::float::mix_rows`] computes, in the same order; only the loop
//! nesting and tiling differ, so the results are the same bits. Always
//! inlined, like [`crate::float`], so that `crate::avx2::float_group`
//! compiles the same code with `fma` enabled.
#![expect(
    clippy::inline_always,
    reason = "a caller with `fma` enabled must compile these bodies itself"
)]

use std::array;

use crate::float::{self, LANES};

/// The same `width`-wide window of every `row_stride`-wide row of `rows`:
/// row `i`'s window is `rows_i[offset..offset + width]`. A zero stride or
/// width is treated as one.
#[derive(Clone, Copy, Debug)]
pub struct Window<'a> {
    pub rows: &'a [f32],
    pub row_stride: usize,
    pub offset: usize,
    pub width: usize,
}

impl<'a> Window<'a> {
    #[inline(always)]
    fn width(self) -> usize {
        self.width.max(1)
    }

    #[inline(always)]
    fn rows(self) -> std::slice::ChunksExact<'a, f32> {
        self.rows.chunks_exact(self.row_stride.max(1))
    }

    /// The window of `row`; empty when it reaches past the row.
    #[inline(always)]
    fn of(self, row: &'a [f32]) -> &'a [f32] {
        let end = self.offset.checked_add(self.width());
        end.and_then(|end| row.get(self.offset..end))
            .unwrap_or_default()
    }
}

/// The output columns [`mix_group`] keeps in registers across the rows.
const COLUMN_TILE: usize = 64;

/// Scores every query against every row, the row fetched once.
///
/// Query `j` is `queries[j * width..][..width]`, and
/// `out[j * out_stride + i]` is `dot(query_j, window_i) / scale`. Rows stop
/// at `out_stride`; a slot past `out` or a missing query is skipped, a
/// window past the row scores zero, and a zero `out_stride` is one. Rows
/// are scored in pairs, each query block loaded once for both.
#[inline(always)]
pub fn score_group(
    queries: &[f32],
    window: Window<'_>,
    scale: f32,
    out: &mut [f32],
    out_stride: usize,
) {
    let out_stride = out_stride.max(1);
    let width = window.width();
    let mut rows = window.rows().take(out_stride).map(|row| window.of(row));
    let mut index = 0;
    while let Some(first) = rows.next() {
        let scores = out.chunks_mut(out_stride);
        if let Some(second) = rows.next() {
            score_rows(queries, width, [first, second], scale, scores, index);
        } else {
            score_rows(queries, width, [first], scale, scores, index);
        }
        index += 2;
    }
}

/// Writes each query's scores against the `R` windows `entries`, rows
/// `index..index + R`, into its row of `scores`.
#[inline(always)]
fn score_rows<const R: usize>(
    queries: &[f32],
    width: usize,
    entries: [&[f32]; R],
    scale: f32,
    scores: std::slice::ChunksMut<'_, f32>,
    index: usize,
) {
    for (scores, query) in scores.zip(queries.chunks_exact(width)) {
        let dots = dot_tile(query, entries);
        for (offset, dot) in dots.into_iter().enumerate() {
            if let Some(slot) = scores.get_mut(index + offset) {
                *slot = dot / scale;
            }
        }
    }
}

/// [`float::dot`] of `query` with each of `entries`: the same lanes, fed in
/// the same order, and the same tail. The windows of one [`Window`] share
/// a length, so the shortest slice bounds every dot as it bounds each.
#[inline(always)]
fn dot_tile<const R: usize>(query: &[f32], entries: [&[f32]; R]) -> [f32; R] {
    let bound = entries
        .iter()
        .fold(query.len(), |bound, row| bound.min(row.len()));
    let (query_blocks, query_tail) = query.split_at(bound).0.as_chunks::<LANES>();
    let entries = entries.map(|row| row.split_at(bound).0);
    let blocks = entries.map(|row| row.as_chunks::<LANES>().0);
    let mut lanes = [[0.0_f32; LANES]; R];
    for (number, left) in query_blocks.iter().enumerate() {
        for (row_lanes, right) in lanes.iter_mut().zip(blocks) {
            for ((lane, &a), &b) in row_lanes.iter_mut().zip(left).zip(&right[number]) {
                *lane = a.mul_add(b, *lane);
            }
        }
    }
    array::from_fn(|row| {
        float::finish(&lanes[row], query_tail, entries[row].as_chunks::<LANES>().1)
    })
}

/// Mixes every row into every output.
///
/// Output `j` is `out[j * width..][..width]`; for every row `i` in
/// ascending order it adds `weights[j * weight_stride + i] x window_i`,
/// each product fused into its slot. Rows stop at `weight_stride`; a
/// missing weight or a window past the row adds nothing, and a zero
/// `weight_stride` is one. Each output is mixed `COLUMN_TILE` columns at a
/// time, the columns held across every row.
#[inline(always)]
pub fn mix_group(weights: &[f32], weight_stride: usize, window: Window<'_>, out: &mut [f32]) {
    let width = window.width();
    let outputs = out
        .chunks_exact_mut(width)
        .zip(weights.chunks(weight_stride.max(1)));
    for (output, row_weights) in outputs {
        let (tiles, tail) = output.as_chunks_mut::<COLUMN_TILE>();
        for (number, tile) in tiles.iter_mut().enumerate() {
            let mut slots = *tile;
            mix_columns(&mut slots, number * COLUMN_TILE, row_weights, window);
            *tile = slots;
        }
        mix_columns(tail, width - tail.len(), row_weights, window);
    }
}

/// Adds `row_weights[i] x window_i[start..][..slots.len()]` into `slots`
/// for every row `i` in ascending order.
#[inline(always)]
fn mix_columns(slots: &mut [f32], start: usize, row_weights: &[f32], window: Window<'_>) {
    let end = start + slots.len();
    for (&weight, row) in row_weights.iter().zip(window.rows()) {
        if let Some(entries) = window.of(row).get(start..end) {
            for (slot, &entry) in slots.iter_mut().zip(entries) {
                *slot = entry.mul_add(weight, *slot);
            }
        }
    }
}

#[cfg(test)]
#[path = "float_group_tests.rs"]
mod tests;
