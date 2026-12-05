<!--
SPDX-FileCopyrightText: 2026 Elio Severo Junior and contributors

SPDX-License-Identifier: MIT OR Apache-2.0
-->

# Plano de Implementacao da Attention Agrupada

> **Para agentes:** SUB-SKILL OBRIGATORIA: use
> superpowers:subagent-driven-development (recomendado) ou
> superpowers:executing-plans para implementar este plano tarefa por
> tarefa. Os passos usam a sintaxe de checkbox (`- [ ]`) para
> acompanhamento.

**Objetivo:** prefill longo e decode em contexto longo ficam mais rapidos
em toda familia e todo adaptador, com logits identicos bit a bit aos de
hoje.

**Arquitetura:** primeiro medir e registrar a impressao digital do codigo
de hoje: duas linhas novas de bench e uma prova de logits local. Depois
dois kernels `f32` agrupados que leem cada linha do cache uma vez para
todas as heads de query que a compartilham, ligados por `F32Kernels`.
Depois `attend` passa a ter como unidade de trabalho (bloco de tokens,
head de key-value) no prefill e divide o decode por faixas de linhas
(scores) e faixas de colunas (mistura). Os passos do iMac Pro esperam a
volta do dono.

**Stack:** Rust 2024, rayon, `rusticide-simd`, `rusticide-kernels`,
`rusticide-transformer`, `rusticide-bench`, `llama-bench` do llama.cpp
para os numeros de contexto.

**Spec:** `docs/plan/2026-11-13-rusticide-attention-design.pt-BR.md`
(leia; "Arquitetura" fixa a ordem aritmetica que toda tarefa precisa
manter).

## Restricoes globais

- MSRV 1.98, pin do toolchain inalterado; nenhuma API mais nova que 1.98.
- `unsafe` so em `rusticide-simd`; todo bloco tem um comentario
  `// SAFETY:` e o Miri o cobre.
- Sem `unwrap`/`expect` em codigo de producao; 100% de cobertura;
  arquivos abaixo de 300 linhas, testes inclusos; so ASCII; cabecalhos
  SPDX; sem comentarios a menos que um invariante nao seja obvio.
- Docs bilingues; commits convencionais assinados (`git commit -S`), sem
  trailers de atribuicao. Commit so com a aprovacao do dono para o commit
  da tarefa, como em todo plano deste repo.
- Nunca `target-cpu=native` em configuracao commitada.
- `#[inline(always)]` em todo corpo `f32` generico novo em
  `rusticide-simd::float_group`, sob a mesma expectativa
  `clippy::inline_always` de `float.rs`.
- Logits identicos bit a bit para entradas sem NaN, em todo adaptador:
  toda tarefa a partir da Tarefa 4 termina conferindo a prova de logits
  (Tarefa 2) no M1, com o adaptador padrao e com
  `RUSTICIDE_KERNELS=portable`.
- `bench:gate` no M1 depois das Tarefas 4 e 5, maquina quieta, ligada na
  tomada.
- Ledger: `.superpowers/sdd/2026-11-15-rusticide-attention-plan/`
  (`progress.md`, `logits_proof.rs`, `logits-proof-<machine>-<adapter>.txt`,
  ignorados pelo git).
- O iMac Pro (`ssh elio@192.168.18.146`) so e acessivel pela rede de casa
  do dono e fica fora de alcance ate a volta dele: nenhuma tarefa antes da
  Tarefa 7 o toca, e ninguem tenta ssh de novo.

## Foco da revisao

1. Um prompt cujo tamanho nao e multiplo do bloco de tokens, incluindo o
   menor lote (2 tokens) e um bloco que termina exatamente no ultimo
   token: os mesmos bits do caminho por head. Teste da Tarefa 4
   `grouped_prefill_matches_per_head_for_every_block_tail`.
2. Um lote que comeca no meio do cache (`start > 0`, um segundo pedaco):
   as fatias causais comecam em `start + t0`, nao em `t0`. Teste da
   Tarefa 4 `grouped_prefill_matches_per_head_after_a_cached_prefix`.
3. Decode exatamente no corte da divisao e em volta dele
   (`rows` = corte - 1, corte, corte + 1) e com `head_dim` que nao e multiplo da faixa de
   colunas: os mesmos bits do caminho por head. Teste da Tarefa 5
   `split_decode_matches_per_head_around_the_cutoff`.
4. Grupo de tamanho 1 (sem compartilhamento de grouped-query) e um numero
   de heads nao divisivel pelo numero de workers: os testes das Tarefas 4
   e 5 rodam grupos de tamanho 1, 2, 4 e 7.
5. Entradas de kernel mais curtas do que os strides prometem (um `out`
   curto, um `weights` curto, uma janela alem da linha, largura ou stride
   zero): trabalho limitado, nunca um panic. Teste da Tarefa 3
   `grouped_kernels_bound_the_work_like_the_row_kernels`.

---

## Parte 1: o codigo de hoje, no M1

### Tarefa 1: as linhas longas do bench e o baseline do M1

**Arquivos:**

- Modificar: `crates/rusticide-bench/src/e2e.rs`, `e2e_tests.rs`,
  `crates/rusticide-bench/src/lib.rs` (re-export), `src/main.rs`
  (`measure_model`)
- Modificar: `crates/rusticide-bench/baselines/apple-m1-pro-8.json`

**Interfaces:**

- Produz: `pub const LONG_PROMPT_TOKENS: usize = 1024;`
  `pub fn long_prompt(tokens: &[u32], len: usize) -> Vec<u32>` (repete
  `tokens` ate exatamente `len`; `tokens` vazio da um prompt vazio);
  `e2e_metrics(name, model, decode_prompt, prefill_prompt, long_prompt, plan)`
  passa a devolver tambem `e2e/<name>/prefill_long` (prefill de
  `long_prompt`) e `e2e/<name>/decode_long` (`DECODE_TOKENS` passos
  gulosos depois dele).
- [ ] **Passo 1:** Testes: `long_prompt_cycles_the_tokens_to_the_length`
  (`long_prompt(&[1, 2, 3], 7) == [1, 2, 3, 1, 2, 3, 1]`),
  `long_prompt_of_no_tokens_is_empty`; estender
  `e2e_metrics_time_decode_and_prefill_on_a_model` para esperar as quatro
  chaves na ordem `decode`, `decode_long`, `prefill`, `prefill_long` e
  `forwards == (runs + 1) * (2 + 3 + 4 + 2 * DECODE_TOKENS + 4)` para um
  prompt longo de 4 tokens, e `resets == 4 * (runs + 1)`. Vermelho.
- [ ] **Passo 2:** Implementar; `measure_model` passa
  `long_prompt(&prefill, LONG_PROMPT_TOKENS)`. Verde; `mise run lint`.
- [ ] **Passo 3:** `mise run bench:baseline` no M1 (quieto, na tomada); o
  arquivo ganha 6 linhas e as antigas ficam dentro da tolerancia do gate
  em relacao aos valores anteriores (registrar a comparacao no ledger). O
  baseline do iMac Pro nao muda aqui: o gate dele mostra as linhas novas
  como `new`.
- [ ] **Passo 4: Commit** `perf(bench): add the long prefill and decode rows`.

### Tarefa 2: a prova de logits no codigo de hoje

**Arquivos:**

- So no ledger: `logits_proof.rs`, `logits-proof-<machine>-<adapter>.txt`

**Interfaces:**

- Produz: um teste de integracao guardado no ledger e copiado para
  `crates/rusticide/tests/` so enquanto roda (nunca commitado), montado
  como o digest do plano do BitNet: `rusticide::models::registry()`, as
  tres fixtures de `crates/rusticide/tests/fixtures/`. Por modelo ele
  calcula hashes (FNV-1a 64 sobre o `to_bits()` de cada logit, um hash
  por linha, com rotulo):
  - cada prompt de fixture: `forward_batch(prompt, 0)`, depois 8 passos
    gulosos de `forward`;
  - `long/one`: `forward_batch(long, 0)` com `long =
    long_prompt(encode(PREFILL_PROMPT), 1024)`, depois 64 passos gulosos;
  - `long/two`: `forward_batch(long[..512], 0)`,
    `forward_batch(long[512..], 512)`, depois 64 passos gulosos.
  `RUSTICIDE_PROOF=record` grava `logits-proof-<machine>-<adapter>.txt`
  no ledger, `check` compara com ele e falha nomeando a primeira linha
  diferente. `<machine>` e o id de maquina do bench.
- [ ] **Passo 1:** Escrever; rodar com `--release` e `RUSTICIDE_MODELS`
  no M1, adaptador padrao e `RUSTICIDE_KERNELS=portable`.
- [ ] **Passo 2:** Gravar duas vezes por adaptador; as duas gravacoes
  precisam ser iguais, senao parar e reportar: a prova seria nula.
- [ ] **Passo 3:** Sem commit. Anotar em `progress.md` o commit em que a
  prova foi gravada.

## Parte 2: kernels

### Tarefa 3: os kernels agrupados

**Arquivos:**

- Criar: `crates/rusticide-simd/src/float_group.rs` (+
  `float_group_tests.rs` se o limite de 300 linhas exigir)
- Criar: `crates/rusticide-simd/src/avx2/float_group.rs`
- Modificar: `crates/rusticide-simd/src/lib.rs`,
  `crates/rusticide-kernels/src/{adapter.rs, facade.rs, lib.rs,
  portable/mod.rs, avx2/float.rs}`
- Modificar: a secao Kernels do design, nos dois idiomas (assinaturas)

**Interfaces:**

- Produz em `rusticide_simd::float_group`:
  `#[derive(Clone, Copy, Debug)] pub struct Window<'a> { pub rows: &'a [f32], pub row_stride: usize, pub offset: usize, pub width: usize }`
  (a janela da linha `i` e `rows_i[offset..offset + width]`; stride ou
  largura zero vale um), e:
  - `pub fn score_group(queries: &[f32], window: Window<'_>, scale: f32, out: &mut [f32], out_stride: usize)`:
    a query `j` e `queries[j * width..][..width]`; para cada linha `i` em
    ordem crescente, e entao cada query, `out[j * out_stride + i] =
    float::dot(query_j, window_i) / scale`. As linhas param em
    `min(numero de linhas, out_stride)`; uma posicao alem de `out` ou uma
    query que falta e pulada; uma janela alem da linha pontua `0.0`.
  - `pub fn mix_group(weights: &[f32], weight_stride: usize, window: Window<'_>, out: &mut [f32])`:
    a saida `j` e `out[j * width..][..width]`; para cada linha `i` em
    ordem crescente, e entao cada saida,
    `slot = entry.mul_add(weights[j * weight_stride + i], slot)`. As
    linhas param em `min(numero de linhas, weight_stride)`; um peso que
    falta ou uma janela alem da linha nao soma nada.
  `Window` substitui os parametros soltos `rows, row_stride, offset` do
  design: com `width` somado eles passariam do limite
  `too_many_arguments` do clippy.
- Produz em `rusticide_simd::avx2::float_group`:
  `score_group(token: Avx2, ...)` e `mix_group(token: Avx2, ...)`,
  exatamente o padrao de `avx2::float`.
- Produz em `rusticide_kernels`: campos de `F32Kernels`
  `score_group: ScoreGroup`, `mix_group: MixGroup`; fachada
  `pub fn score_group(...)`, `pub fn mix_group(...)` e um re-export de
  `Window`; o portavel usa os corpos genericos, o AVX2 os wrappers
  `*_with(proof)`, o NEON herda o portavel.
- [ ] **Passo 1:** Testes em `float_group`:
  `score_group_matches_dot_rows_per_query_bit_for_bit` e
  `mix_group_matches_mix_rows_per_output_bit_for_bit` (dados aleatorios
  do `fastrand` como em `avx2/float.rs`; grupos de tamanho 1, 2, 4, 7;
  larguras 8, 12, 19; offsets 0 e uma head adiante; strides de linha 24 e
  40; comparar `to_bits` com uma chamada de `dot_rows`/`mix_rows` por
  query); `grouped_kernels_bound_the_work_like_the_row_kernels` (Foco da
  revisao 5). Vermelho.
- [ ] **Passo 2:** Implementar os corpos. Verde.
- [ ] **Passo 3:** Testes AVX2 `*_is_bit_identical_to_portable`, os
  testes de ligacao dos kernels (`the_adapter_runs_these_kernels`
  estendido, roteamento da fachada) e os corpos. Verde no M1; os testes
  x86 rodam no job `gates` do CI
  (`gh workflow run cicd.yml --ref feat/attention` quando o dono fizer o
  push do branch); localmente rodar `cargo +nightly-2026-08-03 miri test
  -p rusticide-simd` para `aarch64-apple-darwin` e `x86_64-apple-darwin`
  com `MIRIFLAGS=-Zmiri-strict-provenance`, como faz o job `miri` do CI.
- [ ] **Passo 4:** Atualizar a secao Kernels do design (dois idiomas)
  para as assinaturas com `Window`. `mise run ci:quick` verde.
- [ ] **Passo 5: Commit** `perf(kernels): add the grouped attention kernels`.

## Parte 3: attention

### Tarefa 4: prefill agrupado

**Arquivos:**

- Criar: `crates/rusticide-transformer/src/grouped.rs` (+
  `grouped_tests.rs`)
- Modificar: `crates/rusticide-transformer/src/attention.rs` (`attend`,
  `Heads` para `pub(crate)`), `lib.rs`

**Interfaces:**

- Consome: `score_group`, `mix_group`, `Window` (Tarefa 3); `dot_rows`,
  `mix_rows`, `softmax`.
- Produz: `pub(crate) const BLOCK_TOKENS: usize` (comeca em 16, ajustar
  no Passo 4) e
  `pub(crate) fn attend_prefill(heads: Heads, cache: (&[f32], &[f32]), start: usize, block: usize, query: &[f32], mixed: &mut [f32])`;
  `attend` passa `BLOCK_TOKENS`, os testes passam blocos pequenos.
  Uma unidade e (bloco de ate `BLOCK_TOKENS` tokens, head de key-value).
  Para o primeiro token `t0` do bloco as linhas compartilhadas sao
  `0..=start + t0` (`score_group`, `mix_group`); o token `t0 + k` entao
  pontua e mistura suas `k` linhas internas do bloco com
  `dot_rows`/`mix_rows`, depois das compartilhadas. Cada linha de scores
  (token, head) e contigua com stride `start + t0 + BLOCK_TOKENS`, entao
  o `softmax` roda sobre exatamente `start + t0 + 1 + k` scores. As
  queries sao reunidas em scratch por worker e as saidas espalhadas a
  partir dele; o espalhamento em `mixed` roda depois da regiao paralela.
- `attend` chama `attend_prefill` quando `tokens >= PARALLEL_MIN_TOKENS`;
  o decode fica no caminho de hoje ate a Tarefa 5. `Heads::mix` continua
  como referencia.
- [ ] **Passo 1:** Testes comparando `to_bits` com uma referencia por
  head (`Heads::mix` por (token, head), com o cache fatiado como `attend`
  faz): `grouped_prefill_matches_per_head_for_every_block_tail` (tokens
  2..=37 com blocos de 1, 4 e `BLOCK_TOKENS`),
  `grouped_prefill_matches_per_head_after_a_cached_prefix` (`start` 5 e
  33), grupos de tamanho 1, 2, 4, 7, `head_dim` 8 e 12. Vermelho.
- [ ] **Passo 2:** Implementar. Verde; os testes existentes de attention e
  do decoder continuam verdes sem mudanca.
- [ ] **Passo 3:** `check` da prova de logits no M1, nos dois
  adaptadores, e `mise run test:reference` (3/3). Qualquer diferenca para
  a tarefa.
- [ ] **Passo 4:** Ajustar `BLOCK_TOKENS` entre 8, 16, 32, 64 em
  `prefill_long` e `prefill` (registrar a tabela no ledger); depois
  `mise run bench:gate` no M1: nenhuma linha pode regredir.
- [ ] **Passo 5: Commit** `perf(transformer): group prefill attention by key-value head`.

### Tarefa 5: decode dividido

**Arquivos:**

- Modificar: `crates/rusticide-transformer/src/grouped.rs` (+ testes),
  `attention.rs`

**Interfaces:**

- Produz: `#[derive(Clone, Copy, Debug)] pub(crate) struct DecodeSplit { pub(crate) min_rows: usize, pub(crate) row_range: usize, pub(crate) column_range: usize }`,
  `pub(crate) const DECODE_SPLIT: DecodeSplit` (comeca em
  `min_rows: 256`, `row_range: 128`, `column_range: 16`; ajustar no
  Passo 4) e
  `pub(crate) fn attend_decode(heads: Heads, cache: (&[f32], &[f32]), split: DecodeSplit, query: &[f32], mixed: &mut [f32])`.
  Abaixo do corte cada head de key-value roda `score_group`, `softmax`
  por head de query e `mix_group` na thread que chamou. No corte ou acima
  dele: a pontuacao divide cada head de key-value por faixas de linhas em
  scratch por unidade (stride de saida = tamanho da faixa), as faixas sao
  copiadas numa linha de scores contigua por head de query, o `softmax`
  roda uma vez por head sobre a linha inteira, e a mistura divide cada
  head de key-value por faixas de colunas de `head_dim`
  (`Window { offset: kv_head * head_dim + c0, width: c1 - c0 }`, stride
  de peso = linhas), espalhada em `mixed` depois da regiao. Nunca dividir
  a mistura por faixas de linhas: isso reordenaria as somas.
- `attend` chama `attend_decode` para um token; o caminho de producao por
  (token, head) deixa de existir, e `Heads::mix` vira `#[cfg(test)]`, so
  a referencia.
- [ ] **Passo 1:** Testes contra a referencia por head:
  `split_decode_matches_per_head_around_the_cutoff` (Foco da revisao 3,
  com um `DecodeSplit` pequeno o bastante para dividir caches de 20
  linhas e um `column_range` que nao divide `head_dim`),
  `single_thread_decode_matches_per_head` (linhas abaixo do corte),
  grupos de tamanho 1, 2, 4, 7. Vermelho.
- [ ] **Passo 2:** Implementar. Verde.
- [ ] **Passo 3:** `check` da prova de logits e `test:reference` no M1,
  nos dois adaptadores.
- [ ] **Passo 4:** Ajustar o corte e os tamanhos de faixa em `decode` e
  `decode_long` (tabela no ledger); `mise run bench:gate` no M1: nenhuma
  linha pode regredir, a linha curta `decode` inclusa.
- [ ] **Passo 5: Commit** `perf(transformer): split decode attention across the pool`.

### Tarefa 6: ponto de verificacao no M1 (parar)

- [x] **Passo 1:** `mise run bench:gate` no M1, quieto e na tomada; depois
  `llama-bench -m <model> -p 1024 -n 64` e `-d 1024 -n 64` para TinyLlama
  e Qwen2.5, e a execucao mais proxima do bitnet.cpp para o BitNet.
  Registrar tudo no ledger.
- [ ] **Passo 2:** Reportar ao dono: a tabela do gate, o criterio de
  aprovacao (`prefill_long` e `decode_long` ambos melhores que a
  tolerancia de 0.05, nada mais regredido) atingido ou nao no M1, e os
  numeros do llama.cpp. Parar. Uma falha no M1 vai ao dono agora
  (abordagem B, corpos NEON explicitos ou encerrar); a metade x86 espera
  a Tarefa 7.

### Tarefa 6a: register tiling (decisao do dono, 2026-12-04)

O ponto de verificacao no M1 nao atingiu a meta em `qwen2.5/prefill_long`
(+4,4%) e `tinyllama/decode_long` (+3,3%); ali a atencao e limitada por
computacao. O dono escolheu register tiling dentro dos kernels agrupados,
com os mesmos bits.

**Arquivos:**

- Modificar: `crates/rusticide-simd/src/float_group.rs` (+ testes); o
  gemeo AVX2 recompila os mesmos corpos.

**Interfaces:** `score_group` e `mix_group` mantem as assinaturas.

- `score_group` pontua um par de linhas contra uma query, carregando cada
  bloco da query uma vez em dois acumuladores de linha (uma linha impar
  roda sozinha); as duas linhas sao alimentadas na ordem que `float::dot`
  usa e compartilham `float::finish` para a cauda e a soma final.
- Blocos de queries mediram 20-50% mais lentos no M1: o LLVM empacotou
  entre queries com shuffles.
- `mix_group` mantem um bloco de 64 colunas (`COLUMN_TILE`) de cada saida
  ao longo das linhas, somando as linhas em ordem crescente com o mesmo
  produto fundido por posicao.
- [x] **Passo 1:** Testes: os corpos com tiling igualam `float::dot_rows`
  e `float::mix_rows` bit a bit para 1 a 9 queries, larguras multiplas e
  nao multiplas de `LANES` e do bloco, e posicoes ausentes. Vermelho onde
  um formato de bloco for novo.
- [x] **Passo 2:** Implementar. Verde; Miri em `rusticide-simd`.
- [x] **Passo 3:** Prova de logits `check` (neon e portable) e
  `test:reference` no M1.
- [ ] **Passo 4:** `mise run bench:gate` no M1; relatar ao dono as linhas
  da meta e parar de novo (Tarefa 6, Passo 2).
- [x] **Passo 5: Commit** `perf(simd): tile the grouped attention kernels`.

## Parte 4: o iMac Pro, depois da volta do dono

### Tarefa 7: x86 antes e depois

Adiada por decisao do dono (2026-12-05), nao concluida: a attention
agrupada sai primeiro para arm64, e esta tarefa e o proximo passo.

- [ ] **Passo 1:** Confirmar com o dono que o iMac esta acessivel;
  esperar a carga ficar abaixo de 4. Sincronizar o worktree no commit da
  Tarefa 1 (`rsync -a --delete --exclude target --exclude .git --exclude
  mise.local.toml ./ elio@192.168.18.146:~/rusticide-wt/`; compilar la,
  `zsh -lc`). Nunca fazer commit ou push a partir do iMac.
- [ ] **Passo 2:** No commit da Tarefa 1: `mise run bench:baseline` (o
  "antes" x86 com as linhas longas) e o `record` da prova de logits,
  `avx2` e `portable`, duas vezes cada, iguais.
- [ ] **Passo 3:** Na ponta do branch: `check` da prova nos dois
  adaptadores, `mise run test:reference` (3/3), `mise run bench:gate`
  contra o baseline novo, `llama-bench` como na Tarefa 6.
- [ ] **Passo 4:** Copiar o baseline x86 de volta; reportar ao dono os
  numeros das duas maquinas contra o criterio e parar para a decisao.
- [ ] **Passo 5: Commit** (se o dono integrar)
  `perf(bench): re-record the iMac Pro baseline with the long rows`.

### Tarefa 8: resultados, docs, preparacao de release

- [x] **Passo 1:** Escrever a secao Resultados do design (dois idiomas):
  as tabelas do gate das duas maquinas (a do M1; x86 adiado com a
  Tarefa 7), o `BLOCK_TOKENS`, o corte e as
  faixas ajustados, os numeros de contexto do llama.cpp, e qualquer
  decisao do dono nos pontos de verificacao. Marcar o design como
  concluido.
- [x] **Passo 2:** Atualizar `AGENTS.md` (Identidade do projeto: ultimo
  plano, proximo passo como o dono nomear) e o status do marco B no
  design dos adaptadores de runtime (dois idiomas). `mise run
  markdownlint`.
- [x] **Passo 3:** `mise run ci:quick` num estado equivalente ao main;
  perguntar ao dono antes de `mise run release:prepare` (aprovado,
  2026-12-05).
- [x] **Passo 4: Commit** `docs: record the grouped attention results`.
