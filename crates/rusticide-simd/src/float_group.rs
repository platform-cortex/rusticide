// SPDX-FileCopyrightText: 2026 Elio Severo Junior and contributors
//
// SPDX-License-Identifier: MIT OR Apache-2.0

//! The grouped `f32` attention kernels of the portable adapter: several
//! queries against the same window of each row, each row fetched once.
//!
//! Every value is the expression [`crate::float::dot_rows`] or
//! [`crate::float::mix_rows`] computes, in the same order; only the loop
//! nesting differs, so the results are the same bits. Always inlined, like
//! [`crate::float`], so that `crate::avx2::float_group` compiles the same
//! code with `fma` enabled.
#![expect(
    clippy::inline_always,
    reason = "a caller with `fma` enabled must compile these bodies itself"
)]

use crate::float;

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

/// Scores every query against every row, the row fetched once.
///
/// Query `j` is `queries[j * width..][..width]`, and
/// `out[j * out_stride + i]` is `dot(query_j, window_i) / scale`. Rows stop
/// at `out_stride`; a slot past `out` or a missing query is skipped, a
/// window past the row scores zero, and a zero `out_stride` is one.
#[inline(always)]
pub fn score_group(
    queries: &[f32],
    window: Window<'_>,
    scale: f32,
    out: &mut [f32],
    out_stride: usize,
) {
    let out_stride = out_stride.max(1);
    for (index, row) in window.rows().take(out_stride).enumerate() {
        let entries = window.of(row);
        for (scores, query) in out
            .chunks_mut(out_stride)
            .zip(queries.chunks_exact(window.width()))
        {
            if let Some(slot) = scores.get_mut(index) {
                *slot = float::dot(query, entries) / scale;
            }
        }
    }
}

/// Mixes every row into every output, the row fetched once.
///
/// Output `j` is `out[j * width..][..width]`; for every row `i` in
/// ascending order it adds `weights[j * weight_stride + i] x window_i`,
/// each product fused into its slot. Rows stop at `weight_stride`; a
/// missing weight or a window past the row adds nothing, and a zero
/// `weight_stride` is one.
#[inline(always)]
pub fn mix_group(weights: &[f32], weight_stride: usize, window: Window<'_>, out: &mut [f32]) {
    let weight_stride = weight_stride.max(1);
    for (index, row) in window.rows().take(weight_stride).enumerate() {
        let entries = window.of(row);
        for (output, row_weights) in out
            .chunks_exact_mut(window.width())
            .zip(weights.chunks(weight_stride))
        {
            if let Some(&weight) = row_weights.get(index) {
                for (slot, &entry) in output.iter_mut().zip(entries) {
                    *slot = entry.mul_add(weight, *slot);
                }
            }
        }
    }
}

#[cfg(test)]
#[path = "float_group_tests.rs"]
mod tests;
