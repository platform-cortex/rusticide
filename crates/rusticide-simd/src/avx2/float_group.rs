// SPDX-FileCopyrightText: 2026 Elio Severo Junior and contributors
//
// SPDX-License-Identifier: MIT OR Apache-2.0

//! The grouped `f32` attention kernels of [`crate::float_group`], compiled
//! with `avx2,fma`; bit-identical to the portable ones for the reason
//! [`crate::avx2::float`] gives.

use crate::Avx2;
use crate::float_group::Window;

#[cfg(miri)]
use crate::float_group as body;

/// [`crate::float_group::score_group`] with `fma`.
#[inline]
#[cfg_attr(miri, allow(unused_unsafe))]
pub fn score_group(
    _token: Avx2,
    queries: &[f32],
    window: Window<'_>,
    scale: f32,
    out: &mut [f32],
    out_stride: usize,
) {
    // SAFETY: an `Avx2` exists only after `Avx2::detect` found avx2 and
    // fma on this CPU, so the CPU running this call has every feature the
    // body enables.
    unsafe { body::score_group(queries, window, scale, out, out_stride) }
}

/// [`crate::float_group::mix_group`] with `fma`.
#[inline]
#[cfg_attr(miri, allow(unused_unsafe))]
pub fn mix_group(
    _token: Avx2,
    weights: &[f32],
    weight_stride: usize,
    window: Window<'_>,
    out: &mut [f32],
) {
    // SAFETY: an `Avx2` exists only after `Avx2::detect` found avx2 and
    // fma on this CPU, so the CPU running this call has every feature the
    // body enables.
    unsafe { body::mix_group(weights, weight_stride, window, out) }
}

/// The portable bodies, inlined where `avx2,fma` is enabled.
#[cfg(not(miri))]
mod body {
    use crate::float_group::{self, Window};

    #[target_feature(enable = "avx2,fma")]
    pub(super) fn score_group(
        queries: &[f32],
        window: Window<'_>,
        scale: f32,
        out: &mut [f32],
        out_stride: usize,
    ) {
        float_group::score_group(queries, window, scale, out, out_stride);
    }

    #[target_feature(enable = "avx2,fma")]
    pub(super) fn mix_group(
        weights: &[f32],
        weight_stride: usize,
        window: Window<'_>,
        out: &mut [f32],
    ) {
        float_group::mix_group(weights, weight_stride, window, out);
    }
}

#[cfg(test)]
mod tests {
    use super::{mix_group, score_group};
    use crate::float_group::{self, Window};
    use crate::test_support::token;

    fn values(rng: &mut fastrand::Rng, len: usize) -> Vec<f32> {
        (0..len)
            .map(|_| rng.f32().mul_add(2.0, -1.0) * 1e3)
            .collect()
    }

    fn bits(values: &[f32]) -> Vec<u32> {
        values.iter().map(|value| value.to_bits()).collect()
    }

    const SHAPES: [(usize, usize, usize, usize); 4] =
        [(1, 64, 64, 256), (4, 19, 3, 40), (7, 8, 0, 8), (2, 5, 9, 4)];

    #[test]
    fn score_group_is_bit_identical_to_portable() {
        let mut rng = fastrand::Rng::with_seed(0x00f3_2d12);
        for (group, width, offset, row_stride) in SHAPES {
            let queries = values(&mut rng, group * width);
            let rows = values(&mut rng, row_stride * 6);
            let window = Window {
                rows: &rows,
                row_stride,
                offset,
                width,
            };
            let mut got = values(&mut rng, group * 9);
            let mut want = got.clone();
            score_group(token(), &queries, window, 3.0, &mut got, 9);
            float_group::score_group(&queries, window, 3.0, &mut want, 9);
            assert_eq!(
                bits(&got),
                bits(&want),
                "{group} {width} {offset} {row_stride}"
            );
        }
    }

    #[test]
    fn mix_group_is_bit_identical_to_portable() {
        let mut rng = fastrand::Rng::with_seed(0x00f3_2d13);
        for (group, width, offset, row_stride) in SHAPES {
            let weights = values(&mut rng, group * 8);
            let rows = values(&mut rng, row_stride * 6);
            let window = Window {
                rows: &rows,
                row_stride,
                offset,
                width,
            };
            let mut got = values(&mut rng, group * width);
            let mut want = got.clone();
            mix_group(token(), &weights, 8, window, &mut got);
            float_group::mix_group(&weights, 8, window, &mut want);
            assert_eq!(
                bits(&got),
                bits(&want),
                "{group} {width} {offset} {row_stride}"
            );
        }
    }
}
