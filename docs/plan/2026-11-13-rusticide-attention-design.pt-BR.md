<!--
SPDX-FileCopyrightText: 2026 Elio Severo Junior and contributors

SPDX-License-Identifier: MIT OR Apache-2.0
-->

# Attention agrupada: marco B (Design)

Status: concluido para arm64 (2026-12-05); medicao de tempo x86 adiada
(decisao do dono). Rascunho de 2026-11-13. Marco B do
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

A metade do M1 esta pronta e atinge o criterio de aprovacao. O dono
decidiu em 2026-12-05 entregar a attention agrupada primeiro para arm64;
a medicao de tempo x86 foi adiada e e o proximo passo (ver x86
(adiado)).

### M1 Pro

Apple M1 Pro, 8 nucleos, adaptador `neon`, tokens/s. Threads: o padrao
do rayon, uma por CPU logica.

#### Maquina e condicoes

- Baseline: o baseline do M1 regravado com as linhas longas no codigo
  anterior a qualquer mudanca na attention (`29602a8`, tres sessoes em
  2026-12-01, 13:59-15:10, mediana das sessoes).
- Gate final: `mise run bench:gate` em `9d59a09` em 2026-12-04,
  15:16-15:40, na tomada, maquina quieta (nenhum outro trabalho rodando),
  carga de 1, 5 e 15 min de 2.34, 2.21 e 3.41 no inicio. Saida 0, nenhuma
  linha regrediu.

#### Gate final

Toda linha `e2e`, baseline contra o gate em `9d59a09`. O criterio de
aprovacao conta as linhas `_long` do Qwen2.5 e do TinyLlama; cada uma
precisa ganhar mais do que a tolerancia de 0.05 do gate.

| Linha | Baseline | `9d59a09` | Variacao |
| --- | ---: | ---: | ---: |
| `bitnet/decode` | 8.62 | 8.60 | |
| `bitnet/decode_long` | 7.80 | 8.08 | |
| `bitnet/prefill` | 10.95 | 10.82 | |
| `bitnet/prefill_long` | 10.74 | 10.82 | |
| `qwen2.5/decode` | 144.29 | 144.35 | |
| `qwen2.5/decode_long` | 79.59 | 95.27 | +19.7% |
| `qwen2.5/prefill` | 1003.04 | 992.99 | |
| `qwen2.5/prefill_long` | 754.57 | 814.72 | +8.0% |
| `tinyllama/decode` | 108.59 | 105.69 | |
| `tinyllama/decode_long` | 66.66 | 71.76 | +7.7% |
| `tinyllama/prefill` | 452.08 | 472.90 | |
| `tinyllama/prefill_long` | 338.07 | 388.70 | +15.0% |

As quatro linhas do criterio passam de 5% e todas as outras ficam dentro
da tolerancia: o criterio de aprovacao esta atingido no M1. As linhas
longas do BitNet, fora do criterio, tambem ficam dentro da tolerancia.

#### O caminho ate aqui

- Tarefa 4, agrupamento do prefill (`2ad9665`): um ganho modesto, bem
  abaixo da estimativa de 1.4-1.6x. Seu gate (2026-12-01, carga 3.56 no
  inicio, saida 0): `prefill_long` TinyLlama 338.07 -> 368.90 (+9.1%),
  Qwen2.5 754.57 -> 784.85 (+4.0%), BitNet 10.74 -> 10.82 (+0.7%); linhas
  de decode estaveis. A revisao achou o motivo: os kernels agrupados so
  economizam buscas de linhas, com o mesmo numero de instrucoes por
  score, entao a attention em si ficou cerca de 1.15-1.3x mais rapida.
- Tarefa 5, agrupamento do decode:
  - A divisao planejada por linhas e colunas perdeu (`decode_long` do
    Qwen2.5 80 -> 72, `decode` curto do TinyLlama -9% no caminho de
    thread unica); ver Attention acima.
  - Unidades (head de key-value, subgrupo de queries) consertaram o
    `decode_long` do Qwen2.5 (79.59 -> 95.61 nas rodadas do
    implementador), mas o segundo gate mostrou o decode curto regredido:
    Qwen2.5 144.29 -> 136.27 (-5.6%), TinyLlama 108.59 -> 101.85 (-6.2%).
  - Uma unidade por head de query abaixo de 256 linhas no cache, enviadas
    ao pool como uma lista plana de unidades (`80206d9`), consertou o
    decode curto: a divisao aninhada as vezes derrubava o `decode` curto
    do Qwen2.5.
- Ponto de verificacao da Tarefa 6 (gate em `4b14227`, 2026-12-04, carga
  1.24/2.86 no inicio, saida 0): o criterio falhou em 2 de 4 linhas.
  `decode_long` do Qwen2.5 79.59 -> 94.53 (+18.8%) e `prefill_long` do
  TinyLlama 338.07 -> 374.60 (+10.8%) passaram; `prefill_long` do
  Qwen2.5 754.57 -> 788.11 (+4.4%) e `decode_long` do TinyLlama 66.66 ->
  68.84 (+3.3%) nao.
- O dono escolheu o tiling em registradores (2026-12-04), o passo
  seguinte bit a bit identico que a revisao da Tarefa 4 propos, em vez
  da abordagem B, de corpos NEON explicitos ou de encerrar o marco
  (`9d59a09`):
  - `score_group` pontua as linhas em pares: cada bloco da query e
    carregado uma vez para as duas linhas, com um acumulador por linha;
    uma ultima linha impar roda sozinha.
  - `mix_group` mantem 64 colunas de saida (`COLUMN_TILE`) num array
    local ao longo de todas as linhas, em ordem crescente de linha com o
    mesmo `mul_add`; as colunas restantes rodam o mesmo laco sobre a
    fatia.
  - Rejeitados: tiles de queries (2, 3, 4 ou 8 queries por bloco de
    linha) ficaram 20-50% mais lentos que sem tiling, porque o LLVM
    empacota entre queries com shuffles; tiles de 4 ou 8 linhas caem no
    mesmo; tiles de mistura de 16 foram mais lentos e de 32 ganharam
    menos.
  - Micro-benchmarks dos kernels (`head_dim` 64, 1024 linhas): score -7
    a -18% de tempo, mix -30 a -48%.

#### Constantes ajustadas

- `BLOCK_TOKENS = 8`: tokens por unidade de prefill
  (`crates/rusticide-transformer/src/grouped.rs`).
- `DECODE_UNITS { long_rows: 256, long_units: 4 }`: de 256 linhas no
  cache em diante, o decode visa 4 unidades; abaixo, uma unidade por head
  de query (`crates/rusticide-transformer/src/grouped_decode.rs`).
- `COLUMN_TILE = 64`: colunas de saida por tile de `mix_group`
  (`crates/rusticide-simd/src/float_group.rs`).

#### Identidade bit a bit

- A prova de logits (ver Prova de logits) gravada no M1 em `222b2df`,
  antes de qualquer mudanca na attention: CHECK PASS em `neon` e em
  `RUSTICIDE_KERNELS=portable` depois das Tarefas 4, 5 e 6a, a ultima em
  `9d59a09`. Os registros `neon` e portavel sao iguais.
- `mise run test:reference`: 3/3 em `9d59a09`.
- AVX2: a execucao de CI 46773500594 em `0b6bfb6` rodou os testes de
  identidade bit a bit AVX2 de `score_group` e `mix_group` nativamente
  em x86 (`kernels: avx2`), com todos os jobs verdes. A execucao de CI
  47543806099 em `a17192d` repetiu esses testes nos kernels com tiling,
  com o teste de corte do par de linhas, de novo nativamente em x86
  (`kernels: avx2`), com todos os jobs verdes, Miri incluso. Os
  registros da prova de logits x86 existem (iMac Pro, `avx2` e portavel
  em `222b2df`); conferir o codigo novo contra eles faz parte da medicao
  x86 adiada.

#### Contra o llama.cpp

llama.cpp `b1b770d90`, `llama-bench -ngl 0 -t 8 -r 3`, so CPU (uma
primeira rodada sem `-ngl 0` usou Metal e foi anulada), na tomada, carga
de 1, 5 e 15 min de 1.93, 3.96 e 6.95 no inicio. O build do Homebrew
traz o backend BLAS (`BLAS,MTL` na saida), entao seu prefill em CPU pode
entregar produtos de matrizes ao BLAS. Os numeros do rusticide sao os do
gate final.

- Prefill do Qwen2.5: pp1024 380.69 +- 31.62; `prefill_long` do
  rusticide 814.72, 814.72 / 380.69 = 214%.
- Decode do Qwen2.5 em contexto longo: tg64 @ d1024 58.40 +- 3.25;
  `decode_long` do rusticide 95.27, 95.27 / 58.40 = 163%. tg64 curto:
  122.25 +- 2.28.
- Prefill do TinyLlama: pp1024 215.39 +- 6.36; `prefill_long` do
  rusticide 388.70, 388.70 / 215.39 = 180%.
- Decode do TinyLlama em contexto longo: tg64 @ d1024 33.83 +- 0.61;
  `decode_long` do rusticide 71.76, 71.76 / 33.83 = 212%. tg64 curto:
  77.23 +- 4.07.
- O prompt longo do bench tem cerca de 1024 tokens, nao exatamente 1024,
  e a carga subiu para 9.97 ao fim da rodada do llama.cpp, entao estes
  numeros sao contexto, nao um gate.
- Nenhum numero do bitnet.cpp no M1, pelo mesmo motivo do marco do
  BitNet: o arquivo publicado esta no layout `i2_s` de x86 e os caminhos
  ARM do bitnet.cpp nao o rodam.

### x86 (adiado)

Adiado por decisao do dono (2026-12-05): a attention agrupada sai
primeiro para arm64, e a medicao de tempo x86 (Tarefa 7 do plano) e o
proximo passo, no iMac Pro quando o resfriamento for consertado ou em
outra maquina x86 sem throttling. A identidade bit a bit AVX2 ja esta
provada: a execucao de CI 47543806099 rodou nativamente os testes de
identidade bit a bit AVX2 dos kernels com tiling (ver Identidade bit a
bit). O que segue aberto e a medicao de tempo e a conferencia de logits
x86:

- O iMac Pro (Xeon W-2150B, `avx2`) sofre throttling sob carga
  sustentada (2026-12-01): seu limite de velocidade de CPU caiu para 62%
  depois de 6 min e para 26% depois de 9 min de uma rodada em todos os
  nucleos. Seu baseline "antes" com as linhas longas foi descartado e
  toda a sua medicao de tempo esta parada ate o resfriamento ser
  consertado.
- O MacBook Pro 2019 (i9-9980HK, AVX2) tambem nao ficou estavel: seu
  limite de velocidade de CPU ficou em 20% ocioso com o carregador a
  esquerda, e em 60-74% sob carga leve de fundo com ele a direita.
- Nenhuma das duas maquinas esta acessivel agora.
- Por isso ainda nao ha baseline x86 com as linhas longas, nem gate x86,
  nem conferencia da prova de logits x86 com o codigo novo.
