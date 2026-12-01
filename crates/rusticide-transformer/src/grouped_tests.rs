// SPDX-FileCopyrightText: 2026 Elio Severo Junior and contributors
//
// SPDX-License-Identifier: MIT OR Apache-2.0

use super::{BLOCK_TOKENS, attend_prefill};
use crate::attention::Heads;
use crate::test_support::config;

const KV_HEADS: usize = 2;
const GROUPS: [usize; 4] = [1, 2, 4, 7];
const HEAD_DIMS: [usize; 2] = [8, 12];

/// `count` values in `[-2, 2)` from a linear congruential generator.
fn noise(count: usize, seed: u32) -> Vec<f32> {
    let mut state = seed;
    (0..count)
        .map(|_| {
            state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            f32::from(u16::try_from(state >> 16).unwrap()) / 16_384.0 - 2.0
        })
        .collect()
}

/// A shape: `tokens` new tokens at `start` over `group` query heads per
/// key-value head, each `head_dim` wide.
#[derive(Debug, Clone, Copy)]
struct Shape {
    group: usize,
    head_dim: usize,
    start: usize,
    tokens: usize,
}

impl Shape {
    fn heads(self) -> Heads {
        let heads = KV_HEADS * self.group;
        Heads::new(&config(heads * self.head_dim, heads, KV_HEADS)).unwrap()
    }

    fn width(self) -> usize {
        KV_HEADS * self.group * self.head_dim
    }

    /// Every (token, query head) through `Heads::mix`, the cache sliced
    /// to the rows the token sees.
    fn per_head(self, keys: &[f32], values: &[f32], query: &[f32]) -> Vec<f32> {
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

    fn assert_grouped_matches(self, block: usize) {
        let heads = self.heads();
        let rows = (self.start + self.tokens) * heads.kv_dim;
        let (keys, values) = (noise(rows, 1), noise(rows, 2));
        let query = noise(self.tokens * self.width(), 3);
        let mut mixed = vec![f32::NAN; query.len()];
        attend_prefill(
            heads,
            (&keys, &values),
            self.start,
            block,
            &query,
            &mut mixed,
        );
        let expected = self.per_head(&keys, &values, &query);
        let bits = |values: &[f32]| values.iter().map(|v| v.to_bits()).collect::<Vec<_>>();
        assert_eq!(bits(&mixed), bits(&expected), "{self:?} block {block}");
    }
}

fn for_every_layout(start: usize, tokens: impl Fn() -> Vec<usize>, blocks: &[usize]) {
    for group in GROUPS {
        for head_dim in HEAD_DIMS {
            for tokens in tokens() {
                let shape = Shape {
                    group,
                    head_dim,
                    start,
                    tokens,
                };
                for &block in blocks {
                    shape.assert_grouped_matches(block);
                }
            }
        }
    }
}

#[test]
fn grouped_prefill_matches_per_head_for_every_block_tail() {
    for_every_layout(0, || (2..=37).collect(), &[1, 4, BLOCK_TOKENS]);
}

#[test]
fn grouped_prefill_matches_per_head_after_a_cached_prefix() {
    for start in [5, 33] {
        for_every_layout(start, || vec![2, 3, 9, 16, 37], &[1, 4, BLOCK_TOKENS]);
    }
}

#[test]
fn grouped_prefill_treats_an_empty_block_as_one_token() {
    for_every_layout(3, || vec![2, 5], &[0]);
}
