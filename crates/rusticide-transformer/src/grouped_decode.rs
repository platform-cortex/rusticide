// SPDX-FileCopyrightText: 2026 Elio Severo Junior and contributors
//
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Decode attention grouped by key-value head, each group of query heads
//! cut into subgroups so the pool has enough units for one token.

use rayon::prelude::*;
use rusticide_kernels::{Window, mix_group, score_group, softmax};

use crate::attention::Heads;

/// How finely decode attention cuts each group of query heads.
#[derive(Clone, Copy, Debug)]
pub(crate) struct DecodeUnits {
    /// The fewest pool units a decode step over a short cache aims for.
    pub(crate) units: usize,
    /// The cached rows from which a cache counts as long.
    pub(crate) long_rows: usize,
    /// The fewest pool units a decode step over a long cache aims for.
    pub(crate) long_units: usize,
}

/// The cut decode runs with.
pub(crate) const DECODE_UNITS: DecodeUnits = DecodeUnits {
    units: 8,
    long_rows: 256,
    long_units: 4,
};

impl DecodeUnits {
    /// The query heads per unit over `rows` cached rows: each `group` cut
    /// into as few even subgroups as `kv_heads` key-value heads need to
    /// reach the unit count for that cache length.
    pub(crate) const fn subgroup(self, kv_heads: usize, group: usize, rows: usize) -> usize {
        let units = if rows < self.long_rows {
            self.units
        } else {
            self.long_units
        };
        let kv_heads = if kv_heads == 0 { 1 } else { kv_heads };
        let cuts = units.div_ceil(kv_heads);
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
    let (keys, values) = cache;
    let rows = (keys.len() / heads.kv_dim).max(1);
    let (head_dim, span) = (heads.head_dim, heads.group * heads.head_dim);
    let unit = subgroup.max(1) * head_dim;
    let units = query
        .par_chunks_exact(span)
        .zip(mixed.par_chunks_exact_mut(span))
        .enumerate()
        .flat_map(|(kv_head, (queries, outputs))| {
            let parts = queries.par_chunks(unit).zip(outputs.par_chunks_mut(unit));
            parts.map(move |(queries, out)| (kv_head, queries, out))
        });
    units.for_each_init(Vec::new, |scores, (kv_head, queries, out)| {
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
    });
}

#[cfg(test)]
#[path = "grouped_decode_tests.rs"]
mod tests;
