// SPDX-FileCopyrightText: 2026 Elio Severo Junior and contributors
//
// SPDX-License-Identifier: MIT OR Apache-2.0

use super::{Window, mix_group, score_group};
use crate::float;

const ROWS: usize = 5;

fn values(rng: &mut fastrand::Rng, len: usize) -> Vec<f32> {
    (0..len)
        .map(|_| rng.f32().mul_add(2.0, -1.0) * 1e3)
        .collect()
}

fn bits(values: &[f32]) -> Vec<u32> {
    values.iter().map(|value| value.to_bits()).collect()
}

/// A bit-identity case: `queries` queries of `width`, at `offset` in rows
/// of `stride`, `rows` rows, and the last query `missing` slots short.
#[derive(Debug)]
struct Shape {
    queries: usize,
    width: usize,
    offset: usize,
    stride: usize,
    rows: usize,
    missing: usize,
}

/// Every shape the bit-identity tests cover: widths on and off the lane
/// and column tile sizes, windows inside and past the row, odd and even
/// row counts, and the last query short of slots.
fn shapes() -> impl Iterator<Item = Shape> {
    (1..=9).flat_map(|queries| {
        [8, 12, 19, 64, 67, 131].into_iter().flat_map(move |width| {
            [0, width].into_iter().flat_map(move |offset| {
                [24, 2 * width + 3].into_iter().flat_map(move |stride| {
                    [(4, 0), (5, 0), (5, 2)].map(move |(rows, missing)| Shape {
                        queries,
                        width,
                        offset,
                        stride,
                        rows,
                        missing,
                    })
                })
            })
        })
    })
}

const STRIDE: usize = ROWS + 3;

/// `group` strides of `STRIDE`, the last cut to `ROWS - missing` slots.
const fn slots(group: usize, missing: usize) -> usize {
    group * STRIDE - (STRIDE - ROWS) - missing
}

#[test]
fn score_group_matches_dot_rows_per_query_bit_for_bit() {
    let mut rng = fastrand::Rng::with_seed(0x00f3_2d10);
    for shape in shapes() {
        let Shape {
            width,
            offset,
            stride: row_stride,
            ..
        } = shape;
        let queries = values(&mut rng, shape.queries * width);
        let rows = values(&mut rng, shape.rows * row_stride);
        let mut got = values(&mut rng, slots(shape.queries, shape.missing));
        let mut want = got.clone();
        let window = Window {
            rows: &rows,
            row_stride,
            offset,
            width,
        };
        score_group(&queries, window, 3.0, &mut got, STRIDE);
        for (query, scores) in queries.chunks(width).zip(want.chunks_mut(STRIDE)) {
            let end = scores.len().min(ROWS);
            float::dot_rows(query, &rows, row_stride, offset, 3.0, &mut scores[..end]);
        }
        assert_eq!(bits(&got), bits(&want), "{shape:?}");
    }
}

#[test]
fn mix_group_matches_mix_rows_per_output_bit_for_bit() {
    let mut rng = fastrand::Rng::with_seed(0x00f3_2d11);
    for shape in shapes() {
        let Shape {
            width,
            offset,
            stride: row_stride,
            ..
        } = shape;
        let weights = values(&mut rng, slots(shape.queries, shape.missing));
        let rows = values(&mut rng, shape.rows * row_stride);
        let mut got = values(&mut rng, shape.queries * width);
        let mut want = got.clone();
        let window = Window {
            rows: &rows,
            row_stride,
            offset,
            width,
        };
        mix_group(&weights, STRIDE, window, &mut got);
        for (row_weights, output) in weights.chunks(STRIDE).zip(want.chunks_mut(width)) {
            let end = row_weights.len().min(ROWS);
            float::mix_rows(&row_weights[..end], &rows, row_stride, offset, output);
        }
        assert_eq!(bits(&got), bits(&want), "{shape:?}");
    }
}

const fn window(rows: &[f32], row_stride: usize, offset: usize, width: usize) -> Window<'_> {
    Window {
        rows,
        row_stride,
        offset,
        width,
    }
}

#[test]
fn grouped_kernels_bound_the_work_like_the_row_kernels() {
    let rows = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0];

    let mut scores = [9.0; 3];
    score_group(
        &[1.0, 0.0, 0.0, 1.0, 7.0],
        window(&rows, 2, 0, 2),
        1.0,
        &mut scores,
        2,
    );
    assert_eq!(scores, [1.0, 3.0, 2.0]);

    let mut scores = [9.0; 2];
    score_group(
        &[5.0, 7.0],
        window(&[2.0, 3.0], 0, 0, 0),
        1.0,
        &mut scores,
        0,
    );
    assert_eq!(scores, [10.0, 14.0]);

    let mut scores = [9.0; 2];
    score_group(&[1.0], window(&rows, 2, 2, 1), 1.0, &mut scores, 2);
    assert_eq!(scores, [0.0, 0.0]);
    score_group(&[1.0], window(&rows, 2, usize::MAX, 1), 1.0, &mut scores, 2);
    assert_eq!(scores, [0.0, 0.0]);

    let mut mixed = [0.0; 5];
    mix_group(&[2.0, 3.0, 4.0], 2, window(&rows, 2, 0, 2), &mut mixed);
    assert_eq!(mixed, [11.0, 16.0, 4.0, 8.0, 0.0]);

    let mut mixed = [1.0; 2];
    mix_group(&[5.0, 7.0], 0, window(&[2.0, 3.0], 0, 0, 0), &mut mixed);
    assert_eq!(mixed, [11.0, 15.0]);

    let mut mixed = [1.0; 2];
    mix_group(&[1.0, 1.0], 1, window(&rows, 2, 2, 1), &mut mixed);
    mix_group(&[1.0, 1.0], 1, window(&rows, 2, usize::MAX, 1), &mut mixed);
    assert_eq!(mixed, [1.0, 1.0]);
}

#[test]
fn grouped_kernels_cut_a_row_pair_at_the_cap_bit_for_bit() {
    const CAP: usize = 7;
    let (width, row_stride) = (12, 15);
    let mut rng = fastrand::Rng::with_seed(0x00f3_2d12);
    let queries = values(&mut rng, 3 * width);
    let rows = values(&mut rng, 9 * row_stride);
    let window = window(&rows, row_stride, 2, width);

    let mut got = values(&mut rng, 3 * CAP);
    let mut want = got.clone();
    score_group(&queries, window, 3.0, &mut got, CAP);
    for (query, scores) in queries.chunks(width).zip(want.chunks_mut(CAP)) {
        float::dot_rows(query, &rows, row_stride, 2, 3.0, scores);
    }
    assert_eq!(bits(&got), bits(&want));

    let weights = values(&mut rng, 3 * CAP);
    let mut got = values(&mut rng, 3 * width);
    let mut want = got.clone();
    mix_group(&weights, CAP, window, &mut got);
    for (row_weights, output) in weights.chunks(CAP).zip(want.chunks_mut(width)) {
        float::mix_rows(row_weights, &rows, row_stride, 2, output);
    }
    assert_eq!(bits(&got), bits(&want));
}
