// SPDX-FileCopyrightText: 2026 Elio Severo Junior and contributors
//
// SPDX-License-Identifier: MIT OR Apache-2.0

//! The per-(token, head) reference the grouped attention paths must match
//! bit for bit, and the inputs they are compared on.

use crate::attention::Heads;
use crate::test_support::config;

pub(crate) const KV_HEADS: usize = 2;
pub(crate) const GROUPS: [usize; 4] = [1, 2, 4, 7];
pub(crate) const HEAD_DIMS: [usize; 2] = [8, 12];

/// `count` values in `[-2, 2)` from a linear congruential generator.
pub(crate) fn noise(count: usize, seed: u32) -> Vec<f32> {
    let mut state = seed;
    (0..count)
        .map(|_| {
            state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            f32::from(u16::try_from(state >> 16).unwrap()) / 16_384.0 - 2.0
        })
        .collect()
}

pub(crate) fn bits(values: &[f32]) -> Vec<u32> {
    values.iter().map(|value| value.to_bits()).collect()
}

/// A shape: `tokens` new tokens at `start` over `group` query heads per
/// key-value head, each `head_dim` wide.
#[derive(Debug, Clone, Copy)]
pub(crate) struct Shape {
    pub(crate) group: usize,
    pub(crate) head_dim: usize,
    pub(crate) start: usize,
    pub(crate) tokens: usize,
}

impl Shape {
    pub(crate) fn heads(self) -> Heads {
        let heads = KV_HEADS * self.group;
        Heads::new(&config(heads * self.head_dim, heads, KV_HEADS)).unwrap()
    }

    pub(crate) const fn width(self) -> usize {
        KV_HEADS * self.group * self.head_dim
    }

    /// The cached keys and values of every token, and the new queries.
    pub(crate) fn inputs(self) -> (Vec<f32>, Vec<f32>, Vec<f32>) {
        let rows = (self.start + self.tokens) * self.heads().kv_dim;
        let query = noise(self.tokens * self.width(), 3);
        (noise(rows, 1), noise(rows, 2), query)
    }

    /// Every (token, query head) through `Heads::mix`, the cache sliced
    /// to the rows the token sees.
    pub(crate) fn per_head(self, keys: &[f32], values: &[f32], query: &[f32]) -> Vec<f32> {
        let (heads, width) = (self.heads(), self.width());
        let mut mixed = vec![0.0; query.len()];
        let mut scores = Vec::new();
        let rows = mixed.chunks_exact_mut(width).zip(query.chunks_exact(width));
        for (token, (mixed, query)) in rows.enumerate() {
            let seen = (self.start + token + 1) * heads.kv_dim;
            let cache = (&keys[..seen], &values[..seen]);
            let pairs = mixed
                .chunks_exact_mut(self.head_dim)
                .zip(query.chunks_exact(self.head_dim));
            for (head, (out, query)) in pairs.enumerate() {
                heads.mix(head, query, cache, &mut scores, out);
            }
        }
        mixed
    }
}
