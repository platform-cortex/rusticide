<!--
SPDX-FileCopyrightText: 2026 Elio Severo Junior and contributors

SPDX-License-Identifier: MIT OR Apache-2.0
-->

# OpenSSF Best Practices: respostas do nivel passing

Respostas para registrar o rusticide em <https://www.bestpractices.dev>
(nivel "passing"). Preparado em 2026-12-09 a partir do branch `main`
(v0.10.1 preparada, v0.10.0 a ultima release publicada) e do repositorio
no GitHub. Versao em ingles:
[openssf-best-practices.md](openssf-best-practices.md).

Os IDs e o texto dos criterios seguem
<https://www.bestpractices.dev/en/criteria/0>.

## Como ler este documento

- O status e um destes: **Met**, **Unmet**, **N/A** ou **Dono confirma**.
  "Dono confirma" traz uma resposta proposta, mas depende de fatos que so
  o dono conhece (caixa de e-mail, formacao pessoal).
- Os caminhos sao relativos a
  <https://github.com/platform-cortex/rusticide/blob/main/>; prefixe-os
  quando o formulario pedir uma URL.
- `REPO` abaixo significa <https://github.com/platform-cortex/rusticide>.
- As justificativas vao em ingles no formulario; a versao em ingles deste
  documento traz o texto pronto para colar.

## Resumo

- Criterios: 67.
- Met: 53.
- Unmet: 0.
- N/A: 9 (todos os `crypto_*`: o software nao usa criptografia).
- Dono confirma: 5.
- As lacunas encontradas ao preparar estas respostas foram corrigidas;
  veja [Correcoes aplicadas](#correcoes-aplicadas).

## Campos do formulario do projeto

- Nome: rusticide.
- Descricao: framework de deep learning em Rust puro, modelado no design
  do PyTorch (nucleo de tensores, schemas de operadores no estilo do
  torchgen, tabela de dispatch); executa modelos GGUF (TinyLlama, Qwen2.5,
  BitNet b1.58) na CPU.
- URL da pagina e do repositorio: `REPO`.
- Licenca: `MIT OR Apache-2.0`.
- Linguagem de implementacao: Rust.

## Basics

- `description_good` -- **Met**. O README abre dizendo o que o software
  faz e que problema resolve. Evidencia: `README.md`.
- `interact` -- **Met**. "Getting started" no `README.md` mostra como
  obter o codigo, e a secao "Feedback and security" dele tem links para o
  issue tracker (`REPO/issues`), o `SECURITY.md`, as releases
  (`REPO/releases`) e o `CONTRIBUTING.md`.
- `contribution` -- **Met**. Evidencia: `CONTRIBUTING.md` (pull requests,
  branches, mensagens de commit, revisao).
- `contribution_requirements` -- **Met**. O `CONTRIBUTING.md` lista
  conventional commits, sign-off do DCO, TDD, o gate de qualidade
  (`mise run ci:quick`) e a exigencia de 100% de cobertura.
- `floss_license` -- **Met**. Licenca dupla MIT OR Apache-2.0. Evidencia:
  `LICENSE`, `LICENSE-APACHE`, campo `license` do `Cargo.toml`.
- `floss_license_osi` -- **Met**. MIT e Apache-2.0 sao aprovadas pela
  OSI.
- `license_location` -- **Met**. `LICENSE` e `LICENSE-APACHE` na raiz,
  textos completos em `LICENSES/`, cabecalhos SPDX nos arquivos
  (`REUSE.toml`, verificado por `mise run comply` no CI).
- `documentation_basics` -- **Met**. `README.md`,
  `docs/ARCHITECTURE.md`, specs de design em `docs/plan/`,
  `docs/UNSAFE.md`.
- `documentation_interface` -- **Met**. A interface da CLI (`schema`,
  `version`, `run`) esta documentada no `README.md`; a API da biblioteca
  esta documentada com rustdoc (`cargo doc`, `rustdocflags = -D warnings`
  em `.cargo/config.toml`). A URL `documentation` do `Cargo.toml` aponta
  para a documentacao do repositorio (`REPO/tree/main/docs`).
- `sites_https` -- **Met**. Todos os sites do projeto estao no
  github.com, servidos somente por HTTPS.
- `discussion` -- **Met**. Issues e pull requests do GitHub em
  `REPO/issues`: pesquisaveis, enderecaveis por URL, abertos a qualquer
  conta gratuita, sem cliente proprietario. (GitHub Discussions esta
  desativado.)
- `english` -- **Met**. Toda a documentacao, comentarios de codigo e
  templates estao em ingles; issues sao aceitas em ingles.
- `maintained` -- **Met**. 110 commits desde 2026-11-01, ultimo commit em
  2026-12-09; releases v0.7.0 a v0.10.0 em novembro de 2026.

## Change control

- `repo_public` -- **Met**. Repositorio Git publico em `REPO`.
- `repo_track` -- **Met**. O Git registra autor, data e mudanca de cada
  commit; os commits sao assinados com GPG (`AGENTS.md`,
  `CONTRIBUTING.md`).
- `repo_interim` -- **Met**. Todo commit entre releases esta no `main`
  (351 commits, historico linear).
- `repo_distributed` -- **Met**. Git.
- `version_unique` -- **Met**. Cada release tem uma versao unica calculada
  pelo GitVersion (`GitVersion.yml`) e declarada no `Cargo.toml`.
- `version_semver` -- **Met**. Semantic Versioning (`0.10.0`, `0.10.1`).
- `version_tags` -- **Met**. Cada release e uma tag `v<versao>` criada
  pelo CI (job `tag` de `.github/workflows/cicd.yml`); veja `REPO/tags`.
- `release_notes` -- **Met**. `CHANGELOG.md` (git-cliff, `cliff.toml`) e
  as notas de cada release do GitHub em `REPO/releases`.
- `release_notes_vulns` -- **Met**. As correcoes de seguranca aparecem nas
  notas, por exemplo `CHANGELOG.md` 0.10.1: "bump serde_json for
  RUSTSEC-2026-0650".

## Reporting

- `report_process` -- **Met**. Bugs vao para `REPO/issues`, com template
  em `.github/ISSUE_TEMPLATE/bug_report.md`; linkado do
  `CONTRIBUTING.md`.
- `report_tracker` -- **Met**. Issues do GitHub.
- `report_responses` -- **Dono confirma**. Proposta: Met, "no bug reports
  have been filed yet (0 issues as of 2026-12-09); reports are
  acknowledged when they arrive". Confirme que nenhum chegou por outro
  canal.
- `enhancement_responses` -- **Dono confirma**. Proposta: Met, mesma
  justificativa (nenhum pedido de melhoria aberto ate agora).
- `report_archive` -- **Met**. Issues e pull requests do GitHub sao
  publicos e pesquisaveis em `REPO/issues` e `REPO/pulls`.
- `vulnerability_report_process` -- **Met**. `SECURITY.md`, exibido
  tambem em `REPO/security/policy` e linkado da secao "Feedback and
  security" do `README.md` e do `CONTRIBUTING.md`.
- `vulnerability_report_private` -- **Met**. O `SECURITY.md` indica como
  canal preferido o private vulnerability reporting do GitHub, ativado no
  repositorio desde 2026-12-09 (`REPO/security/advisories/new`), com
  contatos de e-mail privados como alternativa.
- `vulnerability_report_response` -- **Dono confirma**. Proposta: N/A,
  "no vulnerability reports received in the last 6 months". O
  `SECURITY.md` se compromete com uma primeira resposta em ate 14 dias. O
  private reporting do GitHub so esta ativado desde 2026-12-09, entao as
  caixas de e-mail do dono sao o registro dos meses anteriores.

## Quality

- `build` -- **Met**. `cargo build` / `mise run build`; o Cargo recompila
  a partir do fonte. Evidencia: "Getting started" no `README.md`.
- `build_common_tools` -- **Met**. Cargo, a ferramenta de build padrao do
  Rust; o `mise` so fixa versoes de ferramentas.
- `build_floss_tools` -- **Met**. rustc, Cargo, clippy, rustfmt, mise,
  cargo-tarpaulin: todos FLOSS.
- `test` -- **Met**. Testes unitarios, de integracao e doctests em todos
  os crates, executados com `cargo test` ou `mise run test`,
  documentados no `README.md` e em "Testing" do `CONTRIBUTING.md`.
- `test_invocation` -- **Met**. `cargo test` funciona sem configuracao
  extra (os testes de referencia com modelos se pulam quando
  `RUSTICIDE_MODELS` nao esta definida).
- `test_most` -- **Met**. `mise run test` exige 100% de cobertura de
  linhas com cargo-tarpaulin (`--fail-under 100`, task `test` do
  `mise.toml`).
- `test_continuous_integration` -- **Met**. `.github/workflows/cicd.yml`
  roda `mise run ci:quick` em x86_64 e arm64 em todo pull request e push
  para o `main`.
- `test_policy` -- **Met**. TDD estrito e o gate de 100% de cobertura sao
  politica: "Testing" do `CONTRIBUTING.md`, "Code rules" do `AGENTS.md`.
- `tests_are_added` -- **Met**. O gate de cobertura reprova o CI quando
  codigo novo nao tem testes; funcionalidades recentes chegam com testes,
  por exemplo o BitNet na v0.10.0 com
  `crates/rusticide-bitnet/src/forward_tests.rs`.
- `tests_documented_added` -- **Met**. "Testing" do `CONTRIBUTING.md` e a
  secao "Testing" de `.github/PULL_REQUEST_TEMPLATE.md`.
- `warnings` -- **Met**. rustc e clippy (grupos pedantic, nursery e
  cargo) em `[workspace.lints]` do `Cargo.toml`.
- `warnings_fixed` -- **Met**. `-D warnings` em `.cargo/config.toml` e
  `warnings = "deny"` tornam todo warning um erro de build, local e no CI.
- `warnings_strict` -- **Met**. Grupos pedantic + nursery + cargo do
  clippy, `unsafe_code = "deny"` no workspace inteiro,
  `undocumented_unsafe_blocks = "deny"` em
  `crates/rusticide-simd/Cargo.toml`.

## Security

- `know_secure_design` -- **Dono confirma**. Proposta: Met. Evidencias de
  apoio: `docs/UNSAFE.md` (unsafe restrito a dois crates, API publica
  segura), alocacao falivel para tamanhos vindos de entrada nao confiavel
  ("Design decisions" do `README.md`), permissoes minimas nos workflows.
  O dono precisa declarar o proprio conhecimento de design seguro.
- `know_common_errors` -- **Dono confirma**. Proposta: Met. Evidencias de
  apoio: seguranca de memoria do Rust, nenhum `unwrap()`/`expect()` em
  codigo de producao, fuzzing dos parsers GGUF
  (`crates/rusticide-fuzz/fuzz_targets/`), Miri, CodeQL.
- `crypto_published` -- **N/A**. O rusticide nao implementa nem chama
  criptografia. O `fastrand` e usado so na amostragem de tokens, nunca
  para chaves ou nonces. A assinatura das releases e feita pelo cosign do
  Sigstore no CI, nao pelo software.
- `crypto_call` -- **N/A**. Mesma justificativa.
- `crypto_floss` -- **N/A**. Mesma justificativa.
- `crypto_keylength` -- **N/A**. Mesma justificativa.
- `crypto_working` -- **N/A**. Mesma justificativa.
- `crypto_weaknesses` -- **N/A**. Mesma justificativa.
- `crypto_pfs` -- **N/A**. Mesma justificativa.
- `crypto_password_storage` -- **N/A**. O software nao armazena senhas.
- `crypto_random` -- **N/A**. O software nao gera chaves nem nonces.
- `delivery_mitm` -- **Met**. Fonte e binarios sao entregues somente por
  HTTPS a partir do github.com; os arquivos de release sao assinados sem
  chave com cosign e atestados com `actions/attest`
  (`.github/workflows/publish.yml`).
- `delivery_unsigned` -- **Met**. O `SHA256SUMS` e publicado com o proprio
  bundle Sigstore (`SHA256SUMS.sigstore.json`) em cada release, por
  exemplo `REPO/releases/tag/v0.10.0`; hashes nunca sao baixados por HTTP.
- `vulnerabilities_fixed_60_days` -- **Met**. 0 alertas abertos do
  Dependabot em 2026-12-09; `mise run security` (cargo audit + cargo deny)
  roda no job `supply-chain` do CI; RUSTSEC-2026-0650 corrigido na
  0.10.1.
- `vulnerabilities_critical_fixed` -- **Met**. Mesma evidencia; advisories
  reprovam o CI ate serem corrigidos.
- `no_leaked_credentials` -- **Met**. O gitleaks varre todo o historico em
  cada execucao do CI (job `secrets` do `cicd.yml`, config
  `.gitleaks.toml`), e o secret scanning do GitHub com push protection
  esta ativado.

## Analysis

- `static_analysis` -- **Met**. CodeQL (`.github/workflows/codeql.yml`,
  chamado pelo job `sast` do `cicd.yml`), clippy no nivel pedantic,
  cargo audit e cargo deny (`deny.toml`), OpenSSF Scorecard
  (`.github/workflows/scorecards.yml`).
- `static_analysis_common_vulnerabilities` -- **Met**. As queries de
  seguranca do CodeQL e a base de advisories do RustSec.
- `static_analysis_fixed` -- **Met**. Nenhum achado aberto de severidade
  media ou maior; o unico alerta de code scanning aberto e o
  `CIIBestPracticesID` do Scorecard, de severidade baixa, que este
  registro resolve.
- `static_analysis_often` -- **Met**. CodeQL e clippy rodam em todo pull
  request e push para o `main`; o CodeQL tambem semanalmente.
- `dynamic_analysis` -- **Met**. O Miri roda o `rusticide-simd` (o unico
  crate com blocos `unsafe`) para aarch64 e x86_64 em todo pull request e
  push para o `main` (job `miri` do `cicd.yml`). O workflow noturno
  (`.github/workflows/nightly.yml`) tambem faz fuzzing dos parsers GGUF
  com o cargo-fuzz e roda o Miri no workspace inteiro.
- `dynamic_analysis_unsafe` -- **Met**. Rust e seguro em memoria fora de
  `unsafe`; o `rusticide-simd` e verificado pelo Miri com strict
  provenance. O `rusticide-alloc` pode usar `unsafe`, mas hoje nao tem
  nenhum bloco `unsafe`.
- `dynamic_analysis_enable_assertions` -- **Met**. Testes, cobertura e
  Miri rodam builds de debug, entao `debug_assert!` e checagens de overflow
  ficam ligados; os builds de release os desligam.
- `dynamic_analysis_fixed` -- **Met**. Nenhum achado aberto do Miri ou do
  fuzzing.

## Lacunas (Unmet)

Nenhuma. Todo criterio do nivel passing esta Met, N/A ou aguardando a
confirmacao do dono.

## Correcoes aplicadas

As lacunas encontradas ao preparar estas respostas, e como cada uma foi
fechada:

1. **O private vulnerability reporting do GitHub** esta ativado no
   repositorio (2026-12-09). O `SECURITY.md` o indica como canal
   preferido, com e-mail como alternativa, e se compromete com uma
   primeira resposta em ate 14 dias. Afeta `vulnerability_report_private`
   e `vulnerability_report_response`.
2. **O workflow "Nightly Fuzz & Bench"** (`.github/workflows/nightly.yml`)
   foi consertado. O job `fuzz` falhava no link: o cargo-fuzz compila com
   o perfil release, que herdava o LTO fat do `.cargo/config.toml` da
   raiz, e o LTO descartava os globais de sanitizer coverage
   (`undefined reference to __sancov_gen_`). O
   `crates/rusticide-fuzz/.cargo/config.toml` agora desliga o LTO so no
   build de fuzzing. O job `miri` pedia o componente `miri` no canal
   stable, que nao o distribui. Os dois jobs agora usam o nightly datado
   `nightly-2026-08-03` via `./.github/actions/setup-rust-env`, como o job
   `miri` do `cicd.yml`, e o cargo-fuzz vem do `mise.lock`.
3. **O `CII_BEST_PRACTICES.md` da raiz foi apagado.** Ele era anterior a
   este documento e trazia afirmacoes que nao batiam com o repositorio;
   este documento o substitui.
4. **A URL `documentation` do `Cargo.toml`** apontava para
   `https://docs.rs/rusticide`, um crate placeholder `0.0.0`. Agora aponta
   para `REPO/tree/main/docs`.
5. **O `README.md` tem uma secao "Feedback and security"** com links para
   `REPO/issues`, `SECURITY.md`, `REPO/releases` e `CONTRIBUTING.md`.
6. **Configuracoes do repositorio.** A descricao do repositorio no GitHub
   esta preenchida, e o secret scanning e o push protection estao ativados
   (2026-12-09), alem da varredura do gitleaks no CI.

## Badge

Quando o bestpractices.dev atribuir o ID do projeto, adicione esta linha
ao lado do badge do OpenSSF Scorecard no topo do `README.md`, trocando
`<ID>`:

```markdown
[![OpenSSF Best Practices](https://www.bestpractices.dev/projects/<ID>/badge)](https://www.bestpractices.dev/projects/<ID>)
```

O check `CII-Best-Practices` do Scorecard, e o alerta aberto
`CIIBestPracticesID`, somem na proxima execucao do Scorecard depois que o
badge chegar a "passing".
