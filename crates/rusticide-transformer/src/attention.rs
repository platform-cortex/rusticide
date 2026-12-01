// SPDX-FileCopyrightText: 2026 Elio Severo Junior and contributors
//
// SPDX-License-Identifier: MIT OR Apache-2.0

use rayon::prelude::*;
use rusticide_kernels::{add_assign, dot_rows, matmul_batch, mix_rows, softmax};
use rusticide_model::{KvCache, Result};

use crate::batch::PARALLEL_MIN_TOKENS;
use crate::config::DecoderConfig;
use crate::grouped::{BLOCK_TOKENS, attend_prefill};
use crate::layout::to_token_major;
use crate::norm::normalize_rows;
use crate::rope::RopeStyle;
use crate::weights::BlockWeights;

/// The head layout of grouped-query attention.
#[derive(Debug, Clone, Copy)]
pub(crate) struct Heads {
    pub(crate) head_dim: usize,
    pub(crate) group: usize,
    pub(crate) kv_dim: usize,
    pub(crate) scale: f32,
    rope_freq_base: f32,
    rope: RopeStyle,
}

impl Heads {
    /// The head layout of `config`, which must already be valid.
    ///
    /// # Errors
    ///
    /// `InvalidConfig` when the key-value width overflows.
    pub(crate) fn new(config: &DecoderConfig) -> Result<Self> {
        #[expect(
            clippy::cast_precision_loss,
            reason = "head dimensions are far below 2^24, where f32 is exact"
        )]
        let head_dim = config.head_dim as f32;
        Ok(Self {
            head_dim: config.head_dim,
            group: config.head_count / config.head_count_kv,
            kv_dim: config.kv_dim()?,
            scale: head_dim.sqrt(),
            rope_freq_base: config.rope_freq_base,
            rope: config.rope,
        })
    }

    /// Rotates every head of `query` and `key` to `position`.
    fn rotate(&self, query: &mut [f32], key: &mut [f32], position: usize) {
        let pairs = self.head_dim / 2;
        for head in query
            .chunks_exact_mut(self.head_dim)
            .chain(key.chunks_exact_mut(self.head_dim))
        {
            self.rope.apply(head, position, self.rope_freq_base, pairs);
        }
    }

    /// Writes into `mixed` query head `head` attending over every row of
    /// `keys` and `values`.
    pub(crate) fn mix(
        &self,
        head: usize,
        query: &[f32],
        cache: (&[f32], &[f32]),
        scores: &mut Vec<f32>,
        mixed: &mut [f32],
    ) {
        let (keys, values) = cache;
        let offset = (head / self.group) * self.head_dim;
        scores.clear();
        scores.resize(keys.len() / self.kv_dim, 0.0);
        dot_rows(query, keys, self.kv_dim, offset, self.scale, scores);
        softmax(scores);
        mixed.fill(0.0);
        mix_rows(scores, values, self.kv_dim, offset, mixed);
    }
}

/// Grouped-query self-attention for a batch of tokens, with reusable
/// scratch buffers. Rows named `*_rows` are laid out by weight row, the
/// rest token after token.
#[derive(Debug)]
pub struct Attention {
    heads: Heads,
    width: usize,
    eps: f32,
    query_rows: Vec<f32>,
    key_rows: Vec<f32>,
    value_rows: Vec<f32>,
    query: Vec<f32>,
    key: Vec<f32>,
    value: Vec<f32>,
    mixed: Vec<f32>,
}

impl Attention {
    /// # Errors
    ///
    /// `InvalidConfig` when [`DecoderConfig::validate`] rejects `config` or
    /// the key-value width overflows.
    pub fn new(config: &DecoderConfig) -> Result<Self> {
        config.validate()?;
        Ok(Self {
            heads: Heads::new(config)?,
            width: config.embedding_length,
            eps: config.rms_norm_eps,
            query_rows: Vec::new(),
            key_rows: Vec::new(),
            value_rows: Vec::new(),
            query: Vec::new(),
            key: Vec::new(),
            value: Vec::new(),
            mixed: Vec::new(),
        })
    }

    /// Writes `attn_output(sub_norm(attention(input)))` for the tokens of
    /// `input`, one row each, at positions `start..`, storing their keys and
    /// values in `cache` under `layer`. Each token attends only to the rows
    /// cached up to and including its own. The sub-norm applies to each
    /// token's mixed heads only when the block has one.
    ///
    /// # Errors
    ///
    /// Any error storing the keys and values in `cache`.
    pub fn forward(
        &mut self,
        block: &BlockWeights,
        cache: &mut KvCache,
        layer: usize,
        start: usize,
        input: &[f32],
        output: &mut [f32],
    ) -> Result<()> {
        let tokens = input.len() / self.width;
        self.project(block, input, tokens);
        let kv_dim = self.heads.kv_dim;
        self.rotate_rows(block, tokens, start);
        let rows = self
            .key
            .chunks_exact(kv_dim)
            .zip(self.value.chunks_exact(kv_dim));
        for (offset, (key, value)) in rows.enumerate() {
            cache.store(layer, start + offset, key, value)?;
        }
        self.attend(cache.keys(layer), cache.values(layer), start);
        let mixed = match &block.attn_sub_norm {
            Some(sub_norm) => {
                normalize_rows(&self.mixed, sub_norm, self.eps, tokens, &mut self.query);
                &self.query
            }
            None => &self.mixed,
        };
        let jobs = &mut [(block.attn_output.weights(), &mut self.query_rows[..])];
        matmul_batch(mixed, tokens, jobs);
        to_token_major(&self.query_rows, tokens, output);
        Ok(())
    }

    /// Adds the biases and rotates the rows of token `offset` to position
    /// `start + offset`, every token on the pool for a batch.
    fn rotate_rows(&mut self, block: &BlockWeights, tokens: usize, start: usize) {
        let (width, kv_dim, heads) = (self.width, self.heads.kv_dim, self.heads);
        let prepare = |offset: usize, query: &mut [f32], key: &mut [f32], value: &mut [f32]| {
            add_bias(query, block.attn_q_bias.as_deref());
            add_bias(key, block.attn_k_bias.as_deref());
            add_bias(value, block.attn_v_bias.as_deref());
            heads.rotate(query, key, start + offset);
        };
        if tokens >= PARALLEL_MIN_TOKENS {
            let rows = self
                .query
                .par_chunks_exact_mut(width)
                .zip(self.key.par_chunks_exact_mut(kv_dim))
                .zip(self.value.par_chunks_exact_mut(kv_dim))
                .enumerate();
            rows.for_each(|(offset, ((query, key), value))| prepare(offset, query, key, value));
        } else {
            let rows = self
                .query
                .chunks_exact_mut(width)
                .zip(self.key.chunks_exact_mut(kv_dim))
                .zip(self.value.chunks_exact_mut(kv_dim))
                .enumerate();
            for (offset, ((query, key), value)) in rows {
                prepare(offset, query, key, value);
            }
        }
    }

    /// Mixes every (token, head) of the batch, all cached first. Token `t`
    /// sees only the rows up to position `start + t`, which keeps attention
    /// causal. A batch runs grouped by key-value head; decode runs one
    /// parallel item per head, which gains more than the region costs.
    fn attend(&mut self, keys: &[f32], values: &[f32], start: usize) {
        let (heads, head_dim) = (self.heads, self.heads.head_dim);
        let head_count = self.width / head_dim;
        self.mixed.resize(self.query.len(), 0.0);
        if self.query.len() / self.width >= PARALLEL_MIN_TOKENS {
            let cache = (keys, values);
            attend_prefill(
                heads,
                cache,
                start,
                BLOCK_TOKENS,
                &self.query,
                &mut self.mixed,
            );
            return;
        }
        let items = self
            .mixed
            .par_chunks_exact_mut(head_dim)
            .zip(self.query.par_chunks_exact(head_dim));
        items
            .enumerate()
            .for_each_init(Vec::new, |scores, (index, (mixed, query))| {
                let rows = (start + index / head_count + 1) * heads.kv_dim;
                let cache = (
                    keys.get(..rows).unwrap_or(keys),
                    values.get(..rows).unwrap_or(values),
                );
                heads.mix(index % head_count, query, cache, scores, mixed);
            });
    }

    /// Projects `input` to token-major queries, keys and values.
    fn project(&mut self, block: &BlockWeights, input: &[f32], tokens: usize) {
        let kv_len = self.heads.kv_dim * tokens;
        self.query_rows.resize(input.len(), 0.0);
        self.key_rows.resize(kv_len, 0.0);
        self.value_rows.resize(kv_len, 0.0);
        matmul_batch(
            input,
            tokens,
            &mut [
                (block.attn_q.weights(), &mut self.query_rows),
                (block.attn_k.weights(), &mut self.key_rows),
                (block.attn_v.weights(), &mut self.value_rows),
            ],
        );
        self.query.resize(input.len(), 0.0);
        self.key.resize(kv_len, 0.0);
        self.value.resize(kv_len, 0.0);
        to_token_major(&self.query_rows, tokens, &mut self.query);
        to_token_major(&self.key_rows, tokens, &mut self.key);
        to_token_major(&self.value_rows, tokens, &mut self.value);
    }
}

fn add_bias(projection: &mut [f32], bias: Option<&[f32]>) {
    if let Some(bias) = bias {
        add_assign(projection, bias);
    }
}

#[cfg(test)]
#[path = "attention_tests.rs"]
mod tests;
