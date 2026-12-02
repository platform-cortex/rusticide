<!--
SPDX-FileCopyrightText: 2026 Elio Severo Junior and contributors

SPDX-License-Identifier: MIT OR Apache-2.0
-->

# Attention agrupada: marco B (Design)

Status: rascunho, 2026-11-13. Marco B do
[design dos adaptadores de runtime](2026-11-02-rusticide-runtime-adapters-design.pt-BR.md),
que apontou "attention e RoPE" como o proximo passo de desempenho. Branch
`feat/attention`.

## Intencao

Duas coisas devem ficar mais rapidas (dono, 2026-11-13): um prompt longo
deve ser respondido mais cedo, e o decode nao deve ficar mais lento a
medida que a conversa cresce. As duas passam pelo mesmo codigo, o laco de
attention em `rusticide-transformer`, entao um marco cobre ambas.

## Fatos do reconhecimento

Perfis no M1 (`sample`, build com simbolos, 2026-11-13):

- Prefill de um prompt de cerca de 1100 tokens: a attention (`mix_rows`,
  `dot_rows`, `softmax` e seu `expf`) leva cerca de 40% do trabalho no
  TinyLlama e cerca de 45% no Qwen2.5, mais ou menos o mesmo que todos os
  produtos de matrizes juntos.
- Decode com cerca de 300 tokens de contexto: a attention fica em cerca
  de 13%, e sua fatia cresce com o contexto.
- RoPE e as normas ficam abaixo de 1% em ambos.
- Cerca de metade do tempo das threads no decode e ociosidade do rayon.

Como a attention roda hoje (`crates/rusticide-transformer/src/attention.rs`):

- `attend` roda um item paralelo por (token, head de query). Cada item
  pontua toda a fatia causal do cache com `dot_rows`, aplica o `softmax`
  e mistura os values com `mix_rows`.
- Com grouped-query attention cada linha de key e de value e
  compartilhada por `group` heads de query (TinyLlama 32/4 = 8, Qwen2.5
  14/2 = 7, BitNet 20/5 = 4), mas cada head a rele da memoria. No prefill
  cada token do lote tambem rele o cache que os tokens anteriores leram.
- Os kernels `f32` vivem em `rusticide-simd::float`, sao
  `#[inline(always)]` e rodam em todo adaptador; `avx2::float` compila os
  mesmos corpos com `fma` habilitado. Em `aarch64` o FMA e base, entao os
  corpos portaveis ja fundem as operacoes ali.

## Objetivos

- Prefill mais rapido de prompts longos e decode mais rapido em contexto
  longo, para toda familia (`llama`, `qwen2`, `bitnet-b1.58`) e todo
  adaptador.
- **Logits identicos bit a bit aos de hoje**, em todo adaptador, para
  entradas sem NaN (o mesmo limite que os corpos `f32` AVX2 ja carregam).
  A paridade com o llama.cpp e o bitnet.cpp fica entao inalterada por
  construcao.
- Duas novas linhas de bench por modelo que medem exatamente esses dois
  casos (ver Medicao).

## Nao objetivos

- Um softmax diferente, um `exp` vetorizado, um softmax online
  (streaming) ou attention "flash" em blocos: cada um muda a aritmetica.
  Sao o proximo passo se os numeros daqui ficarem longe do llama.cpp
  (abordagem B abaixo).
- Tabelas de RoPE ou um RoPE mais rapido: abaixo de 1% em todo perfil. O
  design anterior agrupava RoPE com attention; o perfil diz que nao vale
  a mudanca (decisao do autor do design).
- Escalonamento dos produtos de matrizes (a outra metade da ociosidade no
  decode), o layout do KV cache, ou um contexto maior do que os modelos
  permitem hoje.
- Novos intrinsics NEON explicitos, a menos que os numeros do M1 mostrem
  que os corpos portaveis ficam aquem (ver Deixado ao implementador).

## Anti-objetivos

- Resultados diferentes em maquinas ou adaptadores diferentes.
- Qualquer linha do `bench:gate` ficar mais lenta, prompts curtos e
  decode curto inclusos, para deixar as linhas longas mais rapidas.
- `SIGILL` numa CPU para a qual o adaptador nao foi detectado.

## Abordagens

- **A. Agrupar o trabalho por head de key-value, mesma aritmetica
  (escolhida, dono 2026-11-13).** Cada linha de key e de value e lida uma
  vez para todas as heads de query que a compartilham, e no prefill para
  um bloco de tokens de uma vez. Cada score e cada acumulacao mantem a
  ordem atual, entao os logits continuam os mesmos bits. Esperado: o
  trafego de memoria da attention cai por volta do tamanho do grupo, no
  prefill e no decode.
- **B. Attention em blocos com softmax online.** O maior ganho no
  prefill, mas os logits mudam, a paridade precisa ser provada de novo em
  tres modelos e quase-empates viram um risco. Fica para depois de medir
  A.
- **C. Attention do prefill como produtos de matrizes.** Precisa de um
  kernel de produto de matrizes `f32` que nao existe, e a matriz de
  scores cresce com o quadrado do prompt. O maior trabalho; seu ganho se
  sobrepoe ao de B.

## Arquitetura

### Kernels

Dois novos kernels `f32`, genericos em `rusticide-simd::float_group` ao
lado de `dot_rows` e `mix_rows` de `float`, `#[inline(always)]` como eles.
Os dois leem o cache por uma `Window { rows, row_stride, offset, width }`
(a janela da linha `i` e `rows_i[offset..offset + width]`, com `width`
igual a `head_dim`): os kernels precisam da largura da cabeca como
parametro, e com ela os argumentos soltos `rows, row_stride, offset`
passariam do limite `too_many_arguments` do clippy. `rusticide-kernels`
reexporta `Window`.

- `score_group(queries, window, scale, out, out_stride)`:
  `queries` guarda `q` queries de `head_dim` cada, em sequencia. Para cada
  linha, na ordem das linhas, pontua todas as `q` queries contra a janela
  da linha antes de passar para a proxima, entao a linha e buscada uma
  vez. O score da query `j` para a linha `i` vai para
  `out[j * out_stride + i]`. Cada score e `dot(query_j, window) / scale`,
  a mesma expressao que `dot_rows` calcula.
- `mix_group(weights, weight_stride, window, out)`: o
  espelho. Para cada linha `i`, na ordem das linhas, soma
  `weights[j * weight_stride + i] x window` na saida `j` (a `j`-esima
  fatia de `head_dim` de `out`) para todas as `q` saidas. Cada posicao de
  saida ve suas linhas na mesma ordem crescente que `mix_rows` usa, com o
  mesmo `mul_add` fundido.

O stride de score (decisao do autor do design) deixa espaco, depois dos
scores das linhas compartilhadas de cada query, para os seus scores
dentro do bloco, entao cada linha de scores (token, head) fica contigua
para o `softmax`. Queries e saidas continuam empacotadas: uma unidade
reune suas `b x group` queries do buffer `query`, ordenado por token, em
scratch por worker, e espalha suas saidas de volta em `mixed` depois de
misturar (decisao do autor do design). A copia e de
`b x group x head_dim` floats por unidade, pequena perto das linhas de
cache que a unidade le, e mantem as assinaturas dos kernels livres de
strides de query e de saida. Como as saidas de uma unidade nao sao um
pedaco contiguo de `mixed`, as unidades escrevem seus resultados em
scratch por unidade, e o espalhamento em `mixed` roda depois da regiao
paralela (ou por qualquer outra divisao que fique em codigo seguro; o
implementador escolhe).

Os dois entram em `F32Kernels`, atras de funcoes de fachada em
`rusticide-kernels/src/facade.rs`. O adaptador portavel usa os corpos
genericos; `avx2::float` os embrulha com a prova de `fma` do jeito que
embrulha `dot_rows` hoje; NEON fica com os portaveis. As regras de limite
(`out`, linhas e queries limitam o trabalho; as linhas param em
`out_stride` ou `weight_stride`; uma janela alem da linha pontua zero ou
nao soma nada; um stride ou largura zero vale um) seguem as dos
kernels existentes.

A identidade bit a bit vale porque os kernels agrupados calculam, por
valor de saida, a mesma expressao na mesma ordem que os kernels por head;
so o aninhamento dos lacos muda. Os testes a verificam bit a bit contra
os kernels por head em todo adaptador, com offsets, caudas, varios
tamanhos de grupo e linhas alem da janela.

### Attention

`attend` muda sua unidade de trabalho paralelo de (token, head de query)
para (bloco de tokens, head de key-value):

- Uma unidade guarda as `group` heads de query de uma head de key-value
  para `b` tokens consecutivos, ou seja `b x group` queries.
- Causalidade: o token `t` ve as linhas `0..=start + t`. As linhas que
  todo token do bloco ve, `0..=start + t0` para o primeiro token `t0` do
  bloco, passam por `score_group` e `mix_group` de uma vez. As poucas
  linhas dentro do bloco (no maximo `b - 1`) sao pontuadas e misturadas
  por query, depois das linhas compartilhadas, com os `dot_rows` e
  `mix_rows` existentes, entao cada posicao ainda ve suas linhas em
  ordem crescente.
- O `softmax` continua rodando sobre cada linha de scores (token, head)
  isoladamente, sem mudanca.
- Os scores ficam em scratch por worker (`for_each_init`, como hoje):
  `b x group x rows` floats.

O decode tem um token, entao suas unidades sao so as heads de key-value:
duas no Qwen2.5, menos que os nucleos do M1. Por isso o decode divide as
heads de query de cada head de key-value em subgrupos, e uma unidade do
pool e (head de key-value, subgrupo de queries). Cada unidade pontua
suas queries contra todas as linhas do cache com `score_group`, roda o
`softmax` por query sobre a linha inteira e mistura com `mix_group`,
entao cada query mantem sua aritmetica inteira; as linhas do cache
continuam compartilhadas dentro do subgrupo. Abaixo de 256 linhas no
cache cada unidade e uma head de query, o paralelismo que o decode tinha
antes do agrupamento, entao o decode curto mantem sua velocidade: cortar
caches curtos em 4 unidades custou cerca de 5-6% no `decode` curto do
TinyLlama no M1. De 256 linhas em diante, cada grupo e cortado em
subgrupos visando 4 unidades (`DECODE_UNITS`, ajustado no M1), onde o
`decode_long` e mais rapido. Todas as unidades vao ao pool como uma
lista plana: uma divisao aninhada (heads de key-value, depois subgrupos
dentro de cada uma) as vezes derrubava o `decode` curto do Qwen2.5, e a
lista plana eliminou essas quedas.

O primeiro plano dividia a pontuacao por faixas de linhas e a mistura
por faixas de colunas de `head_dim`. Medido no M1, perdeu nas duas
pontas (decisao na implementacao, 2026-12-01): duas regioes paralelas
e uma copia dos scores por camada custam mais do que um passo de um
token ganha (`decode_long` do Qwen2.5 de 80 para 72 tokens/s), e abaixo
do corte o caminho de thread unica custou 9% no `decode` curto do
TinyLlama.
Dividir a mistura por faixas de linhas continua fora em qualquer
desenho: exigiria uma reducao que reordena as somas.

O codigo novo vai num modulo proprio em `rusticide-transformer` (por
exemplo `grouped.rs`), ja que `attention.rs` esta com 241 linhas;
`Heads::mix` e os kernels por head ficam para as linhas dentro do bloco.

### Medicao

Duas linhas por modelo em `rusticide-bench` (`e2e.rs`), ao lado de
`e2e/<model>/decode` e `e2e/<model>/prefill`:

- `e2e/<model>/prefill_long`: prefill de cerca de 1024 tokens, montado
  repetindo os tokens de `PREFILL_PROMPT` (nenhum texto de prompt novo e
  commitado). Tokens por segundo, como `prefill`.
- `e2e/<model>/decode_long`: 64 tokens gulosos decodificados depois desse
  prefill, ou seja com cerca de 1024 tokens ja no cache. Tokens por
  segundo, como `decode`.

As linhas entram primeiro, no codigo de hoje, e os baselines das duas
maquinas (M1 e iMac Pro) sao regravados com elas antes de qualquer
mudanca na attention, para que o gate compare o codigo novo com o antigo
nas linhas novas. Como toda reescrita de baseline, e uma mudanca
revisada.

Como contexto, nao como gate: `llama-bench -p 1024 -n 64` e
`-d 1024 -n 64` nas mesmas maquinas para TinyLlama e Qwen2.5, e o
equivalente mais proximo do bitnet.cpp para o BitNet.

### Prova de logits

O hash de logits local do marco do BitNet cobre so TinyLlama e Qwen2.5,
prompts curtos e o M1, entao nunca roda os caminhos novos (blocos com
linhas internas, a divisao do decode, BitNet, AVX2). Um novo e gravado no
codigo de hoje antes de qualquer mudanca na attention (decisao do autor
do design), nas duas maquinas, mantido local e nunca commitado, como o
antigo:

- os tres modelos;
- os prompts de referencia existentes como antes, mais o prefill de
  ~1024 tokens das linhas de bench, em um lote e em dois pedacos;
- 64 passos de decode depois desse prefill longo, para que o decode rode
  no seu regime de contexto longo (menos unidades, maiores).

Toda tarefa que toca a attention ou os kernels termina conferindo-o.

## Sucesso

- `mise run test:reference` passa nas duas maquinas com o adaptador
  padrao, e o novo hash de logits (ver Prova de logits) bate antes e
  depois, nas duas maquinas.
- Criterio de aprovacao (dono, 2026-11-15): `prefill_long` e
  `decode_long` melhoram ambos mais do que a tolerancia de 0.05 do gate
  nas duas maquinas, e nenhuma outra linha regride alem dela. Com a
  attention em cerca de 40-45% do prefill longo, uma attention 4-8x mais
  barata poria `prefill_long` em cerca de 1.4-1.6x o de hoje; isso e uma
  estimativa, nao o criterio.
- Ponto de verificacao: quando os numeros do gate existirem nas duas
  maquinas, o trabalho para e eles vao ao dono antes das tarefas de
  docs, Resultados e release. Um resultado abaixo do criterio nao e
  integrado; o dono entao decide entre a abordagem B, corpos NEON
  explicitos ou encerrar o marco.
- Os resultados, com os numeros de contexto do llama.cpp, sao escritos na
  secao Resultados deste documento, nos dois idiomas.

## Restricoes

- Toda regra de `AGENTS.md`: TDD estrito, 100% de cobertura, sem
  `unwrap`/`expect` em codigo de producao, arquivos abaixo de 300 linhas,
  so ASCII, cabecalhos SPDX, MSRV 1.98, `unsafe` so em `rusticide-alloc`
  e `rusticide-simd`.
- `#[inline(always)]` nos novos corpos genericos, para que o wrapper AVX2
  os compile com `fma` (ver a nota em `rusticide-simd::float`).
- Nunca `target-cpu=native` em configuracao commitada.
- `bench:gate` antes do merge, numa maquina quieta e ligada na tomada.

## Deixado ao implementador

- O tamanho de bloco de tokens `b`, e se ele se adapta ao tamanho do
  prompt ou ao numero de workers; escolher pelos numeros do M1 e do iMac
  Pro.
- Os numeros de unidades do decode e o contexto em que eles mudam (a
  linha curta `decode` nao pode regredir).
- Corpos NEON explicitos para os dois kernels, so se o M1 mostrar os
  portaveis perdendo para eles; eles entao precisam bater bit a bit com
  os portaveis, como os AVX2.
- Nomes de modulos e funcoes dentro de `rusticide-transformer`.

## Resultados

A escrever quando o marco terminar.
