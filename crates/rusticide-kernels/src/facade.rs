// SPDX-FileCopyrightText: 2026 Elio Severo Junior and contributors
//
// SPDX-License-Identifier: MIT OR Apache-2.0

use rusticide_simd::float_group::Window;

use crate::adapter::{Adapter, active};

fn route_dot(adapter: &Adapter, lhs: &[f32], rhs: &[f32]) -> f32 {
    (adapter.f32.dot)(lhs, rhs)
}

/// Dot product. The shorter slice bounds the work.
#[must_use]
pub fn dot(lhs: &[f32], rhs: &[f32]) -> f32 {
    route_dot(active(), lhs, rhs)
}

/// Scores every `row_stride`-wide row of `rows`: `out[i]` is
/// `dot(query, rows_i[offset..]) / scale`. The shortest of `out`, the rows and
/// `query` bounds the work; a zero stride is treated as one.
pub fn dot_rows(
    query: &[f32],
    rows: &[f32],
    row_stride: usize,
    offset: usize,
    scale: f32,
    out: &mut [f32],
) {
    (active().f32.dot_rows)(query, rows, row_stride, offset, scale, out);
}

/// Adds `weights[i] x rows_i[offset..offset + out.len()]` into `out`.
///
/// `rows_i` is the `i`-th `row_stride`-wide row of `rows`. The shorter of
/// `weights` and the rows bounds the work; a row too short for the window
/// adds nothing, and a zero stride is treated as one.
pub fn mix_rows(weights: &[f32], rows: &[f32], row_stride: usize, offset: usize, out: &mut [f32]) {
    (active().f32.mix_rows)(weights, rows, row_stride, offset, out);
}

/// Scores every query against every row of `window`, the row fetched
/// once.
///
/// Query `j` is `queries[j * width..][..width]`, and
/// `out[j * out_stride + i]` is `dot(query_j, window_i) / scale`, the bits
/// [`dot_rows`] gives. Rows stop at `out_stride`; a slot past `out` or a
/// missing query is skipped, a window past the row scores zero, and a zero
/// `out_stride` is one.
pub fn score_group(
    queries: &[f32],
    window: Window<'_>,
    scale: f32,
    out: &mut [f32],
    out_stride: usize,
) {
    (active().f32.score_group)(queries, window, scale, out, out_stride);
}

/// Mixes every row of `window` into every output, the row fetched once.
///
/// Output `j` is `out[j * width..][..width]`; for every row `i` in
/// ascending order it adds `weights[j * weight_stride + i] x window_i`,
/// the bits [`mix_rows`] gives. Rows stop at `weight_stride`; a missing
/// weight or a window past the row adds nothing, and a zero
/// `weight_stride` is one.
pub fn mix_group(weights: &[f32], weight_stride: usize, window: Window<'_>, out: &mut [f32]) {
    (active().f32.mix_group)(weights, weight_stride, window, out);
}

/// Element-wise `target += addend`; the shorter slice bounds the work.
pub fn add_assign(target: &mut [f32], addend: &[f32]) {
    (active().f32.add_assign)(target, addend);
}

/// Element-wise `target *= factor`; the shorter slice bounds the work.
pub fn mul_assign(target: &mut [f32], factor: &[f32]) {
    (active().f32.mul_assign)(target, factor);
}

/// In-place sigmoid linear unit: `value / (1 + exp(-value))` per element.
pub fn silu_assign(values: &mut [f32]) {
    (active().f32.silu_assign)(values);
}

/// In-place squared `ReLU`: `max(value, 0)^2` per element.
pub fn relu_squared_assign(values: &mut [f32]) {
    (active().f32.relu_squared_assign)(values);
}

/// Divides the row by `sqrt(mean(x^2) + eps)`. An empty row is a no-op.
pub fn rms_norm(row: &mut [f32], eps: f32) {
    (active().f32.rms_norm)(row, eps);
}

/// Max-subtracted softmax in place. An empty row is a no-op.
pub fn softmax(row: &mut [f32]) {
    (active().f32.softmax)(row);
}

/// Rotates adjacent pairs `(2p, 2p+1)` for `p < min(dim_pairs, row.len() / 2)`
/// by angle `position * theta^(-2p / row.len())`.
pub fn rope_adjacent(row: &mut [f32], position: usize, theta: f32, dim_pairs: usize) {
    (active().f32.rope_adjacent)(row, position, theta, dim_pairs);
}

/// Rotates the half-split pairs `(p, p + row.len() / 2)` for
/// `p < min(dim_pairs, row.len() / 2)` by angle
/// `position * theta^(-2p / row.len())`.
pub fn rope_half_split(row: &mut [f32], position: usize, theta: f32, dim_pairs: usize) {
    (active().f32.rope_half_split)(row, position, theta, dim_pairs);
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::portable;

    #[test]
    fn free_functions_route_through_the_adapter() {
        let mut kernels = portable::ADAPTER.f32;
        kernels.dot = |_, _| 42.0;
        let custom = Adapter {
            name: "custom",
            f32: kernels,
            ..portable::ADAPTER
        };
        assert_eq!(route_dot(&custom, &[1.0], &[1.0]), 42.0);
        assert_eq!(dot(&[1.0, 2.0], &[3.0, 4.0]), 11.0);
    }

    #[test]
    fn mix_rows_routes_to_the_adapter() {
        let mut out = [1.0, 1.0];
        mix_rows(&[2.0, 3.0], &[1.0, 2.0, 3.0, 4.0], 2, 0, &mut out);
        assert_eq!(out, [12.0, 17.0]);
    }

    #[test]
    fn grouped_kernels_route_to_the_adapter() {
        let window = Window {
            rows: &[1.0, 2.0, 3.0, 4.0],
            row_stride: 2,
            offset: 0,
            width: 2,
        };
        let mut scores = [0.0; 4];
        score_group(&[1.0, 0.0, 0.0, 1.0], window, 1.0, &mut scores, 2);
        assert_eq!(scores, [1.0, 3.0, 2.0, 4.0]);
        let mut mixed = [1.0; 4];
        mix_group(&[2.0, 3.0, 1.0, 0.0], 2, window, &mut mixed);
        assert_eq!(mixed, [12.0, 17.0, 2.0, 3.0]);
    }
}
