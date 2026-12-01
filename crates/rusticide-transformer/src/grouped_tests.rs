// SPDX-FileCopyrightText: 2026 Elio Severo Junior and contributors
//
// SPDX-License-Identifier: MIT OR Apache-2.0

use super::{BLOCK_TOKENS, attend_prefill};
use crate::attention_reference::{GROUPS, HEAD_DIMS, Shape, bits};

fn assert_grouped_matches(shape: Shape, block: usize) {
    let (keys, values, query) = shape.inputs();
    let mut mixed = vec![f32::NAN; query.len()];
    attend_prefill(
        shape.heads(),
        (&keys, &values),
        shape.start,
        block,
        &query,
        &mut mixed,
    );
    let expected = shape.per_head(&keys, &values, &query);
    assert_eq!(bits(&mixed), bits(&expected), "{shape:?} block {block}");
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
                    assert_grouped_matches(shape, block);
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
