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

/// Every (group, width, offset, row stride) the bit-identity tests cover.
fn shapes() -> impl Iterator<Item = (usize, usize, usize, usize)> {
    [1, 2, 4, 7].into_iter().flat_map(|group| {
        [8, 12, 19].into_iter().flat_map(move |width| {
            [0, width].into_iter().flat_map(move |offset| {
                [24, 40]
                    .into_iter()
                    .map(move |stride| (group, width, offset, stride))
            })
        })
    })
}

#[test]
fn score_group_matches_dot_rows_per_query_bit_for_bit() {
    let mut rng = fastrand::Rng::with_seed(0x00f3_2d10);
    for (group, width, offset, row_stride) in shapes() {
        let queries = values(&mut rng, group * width);
        let rows = values(&mut rng, ROWS * row_stride);
        let out_stride = ROWS + 3;
        let mut got = values(&mut rng, group * out_stride);
        let mut want = got.clone();
        let window = Window {
            rows: &rows,
            row_stride,
            offset,
            width,
        };
        score_group(&queries, window, 3.0, &mut got, out_stride);
        for (query, scores) in queries.chunks(width).zip(want.chunks_mut(out_stride)) {
            float::dot_rows(query, &rows, row_stride, offset, 3.0, &mut scores[..ROWS]);
        }
        let shape = format!("{group} {width} {offset} {row_stride}");
        assert_eq!(bits(&got), bits(&want), "{shape}");
    }
}

#[test]
fn mix_group_matches_mix_rows_per_output_bit_for_bit() {
    let mut rng = fastrand::Rng::with_seed(0x00f3_2d11);
    for (group, width, offset, row_stride) in shapes() {
        let weight_stride = ROWS + 2;
        let weights = values(&mut rng, group * weight_stride);
        let rows = values(&mut rng, ROWS * row_stride);
        let mut got = values(&mut rng, group * width);
        let mut want = got.clone();
        let window = Window {
            rows: &rows,
            row_stride,
            offset,
            width,
        };
        mix_group(&weights, weight_stride, window, &mut got);
        for (row_weights, output) in weights.chunks(weight_stride).zip(want.chunks_mut(width)) {
            float::mix_rows(&row_weights[..ROWS], &rows, row_stride, offset, output);
        }
        let shape = format!("{group} {width} {offset} {row_stride}");
        assert_eq!(bits(&got), bits(&want), "{shape}");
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
