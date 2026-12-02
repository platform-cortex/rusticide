// SPDX-FileCopyrightText: 2026 Elio Severo Junior and contributors
//
// SPDX-License-Identifier: MIT OR Apache-2.0

use super::{DecodeUnits, attend_decode};
use crate::attention_reference::{GROUPS, HEAD_DIMS, Shape, bits};

fn assert_decode_matches(rows: usize, subgroup: usize) {
    for group in GROUPS {
        for head_dim in HEAD_DIMS {
            let shape = Shape {
                group,
                head_dim,
                start: rows - 1,
                tokens: 1,
            };
            let (keys, values, query) = shape.inputs();
            let mut mixed = vec![f32::NAN; query.len()];
            let cache = (&keys[..], &values[..]);
            attend_decode(shape.heads(), cache, subgroup, &query, &mut mixed);
            let expected = shape.per_head(&keys, &values, &query);
            let context = format!("{shape:?} subgroup {subgroup}");
            assert_eq!(bits(&mixed), bits(&expected), "{context}");
        }
    }
}

#[test]
fn decode_matches_per_head_for_every_subgroup() {
    for subgroup in 1..=8 {
        for rows in [2, 9, 37] {
            assert_decode_matches(rows, subgroup);
        }
    }
}

#[test]
fn decode_matches_per_head_over_a_single_token_cache() {
    for subgroup in [1, 3, 7] {
        assert_decode_matches(1, subgroup);
    }
}

#[test]
fn decode_treats_an_empty_subgroup_as_one_query() {
    assert_decode_matches(5, 0);
}

#[test]
fn an_empty_cache_mixes_zeros() {
    let shape = Shape {
        group: 2,
        head_dim: 8,
        start: 0,
        tokens: 1,
    };
    let (_, _, query) = shape.inputs();
    let mut mixed = vec![f32::NAN; query.len()];
    attend_decode(shape.heads(), (&[], &[]), 1, &query, &mut mixed);
    assert_eq!(mixed, vec![0.0; query.len()]);
}

const LONG: usize = 100;

const fn units(long_units: usize) -> DecodeUnits {
    DecodeUnits {
        long_rows: LONG,
        long_units,
    }
}

#[test]
fn short_caches_take_one_query_head_per_unit() {
    let sizing = units(4);
    assert_eq!(sizing.subgroup(2, 7, 1), 1);
    assert_eq!(sizing.subgroup(4, 8, LONG - 1), 1);
    assert_eq!(units(1).subgroup(5, 4, LONG - 1), 1);
}

#[test]
fn long_caches_cut_each_group_evenly_to_fill_the_units() {
    let sizing = units(8);
    assert_eq!(sizing.subgroup(4, 8, LONG), 4);
    assert_eq!(sizing.subgroup(2, 7, LONG), 2);
    assert_eq!(sizing.subgroup(8, 1, LONG), 1);
    assert_eq!(sizing.subgroup(1, 8, LONG), 1);
    assert_eq!(sizing.subgroup(16, 4, LONG), 4);
    assert_eq!(units(4).subgroup(2, 7, LONG), 4);
}

#[test]
fn few_units_take_whole_groups_and_no_heads_count_as_one() {
    assert_eq!(units(1).subgroup(2, 7, LONG), 7);
    assert_eq!(units(0).subgroup(4, 8, LONG), 8);
    assert_eq!(units(3).subgroup(0, 5, LONG), 2);
}

#[test]
fn the_long_cut_starts_exactly_at_long_rows() {
    let sizing = units(4);
    assert_eq!(sizing.subgroup(2, 7, LONG - 1), 1);
    assert_eq!(sizing.subgroup(2, 7, LONG), 4);
}
