// SPDX-FileCopyrightText: 2026 Elio Severo Junior and contributors
//
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Decode attention for one token, run on the pool in units of query heads
//! that share a key-value head. A short cache (below `long_rows`) runs one
//! query head per unit; a long cache cuts each key-value head's group into
//! subgroups, aiming for `long_units` units.

use rayon::prelude::*;
use rusticide_kernels::{Window, mix_group, score_group, softmax};

use crate::attention::Heads;

/// How finely decode attention cuts each group of query heads.
#[derive(Clone, Copy, Debug)]
pub(crate) struct DecodeUnits {
    /// The cached rows from which a cache counts as long; a shorter cache
    /// runs one unit per query head.
    pub(crate) long_rows: usize,
    /// The fewest pool units a decode step over a long cache aims for.
    pub(crate) long_units: usize,
}

/// The cut decode runs with.
pub(crate) const DECODE_UNITS: DecodeUnits = DecodeUnits {
    long_rows: 256,
    long_units: 4,
};

impl DecodeUnits {
    /// The query heads per unit over `rows` cached rows: one below
    /// `long_rows`, else each `group` cut into as few even subgroups as
    /// `kv_heads` key-value heads need to reach `long_units`.
    pub(crate) const fn subgroup(self, kv_heads: usize, group: usize, rows: usize) -> usize {
        if rows < self.long_rows {
            return 1;
        }
        let kv_heads = if kv_heads == 0 { 1 } else { kv_heads };
        let cuts = self.long_units.div_ceil(kv_heads);
        group.div_ceil(if cuts == 0 { 1 } else { cuts })
    }
}

/// Writes into `mixed` every query head of the single token `query`
/// attending over every row of `cache`, the same bits as [`Heads::mix`]
/// per head. Units of up to `subgroup` query heads of one key-value head
/// run on the pool, each scoring and mixing its rows once for all its
/// queries; an empty subgroup is one query head.
pub(crate) fn attend_decode(
    heads: Heads,
    cache: (&[f32], &[f32]),
    subgroup: usize,
    query: &[f32],
    mixed: &mut [f32],
) {
    let rows = (cache.0.len() / heads.kv_dim).max(1);
    let (head_dim, span) = (heads.head_dim, heads.group * heads.head_dim);
    let unit = subgroup.max(1) * head_dim;
    let units: Vec<_> = query
        .chunks_exact(span)
        .zip(mixed.chunks_exact_mut(span))
        .enumerate()
        .flat_map(|(kv_head, (queries, outputs))| {
            let parts = queries.chunks(unit).zip(outputs.chunks_mut(unit));
            parts.map(move |(queries, out)| (kv_head, queries, out))
        })
        .collect();
    units
        .into_par_iter()
        .for_each_init(Vec::new, |scores, unit| {
            attend_unit(heads, cache, rows, scores, unit);
        });
}

/// Scores, softmaxes and mixes the `queries` of one unit, all of key-value
/// head `kv_head`, over every one of the `rows` cached rows into `out`.
fn attend_unit(
    heads: Heads,
    (keys, values): (&[f32], &[f32]),
    rows: usize,
    scores: &mut Vec<f32>,
    (kv_head, queries, out): (usize, &[f32], &mut [f32]),
) {
    let head_dim = heads.head_dim;
    let window = Window {
        rows: keys,
        row_stride: heads.kv_dim,
        offset: kv_head * head_dim,
        width: head_dim,
    };
    scores.resize(queries.len() / head_dim * rows, 0.0);
    score_group(queries, window, heads.scale, scores, rows);
    scores.chunks_exact_mut(rows).for_each(softmax);
    out.fill(0.0);
    let window = Window {
        rows: values,
        ..window
    };
    mix_group(scores, rows, window, out);
}

#[cfg(test)]
#[path = "grouped_decode_tests.rs"]
mod tests;
