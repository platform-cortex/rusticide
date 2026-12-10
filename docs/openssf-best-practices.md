<!--
SPDX-FileCopyrightText: 2026 Elio Severo Junior and contributors

SPDX-License-Identifier: MIT OR Apache-2.0
-->

# OpenSSF Best Practices: passing-level answers

Answers for registering rusticide at <https://www.bestpractices.dev>
("passing" level). Prepared 2026-12-09 from the `main` branch (v0.10.1
prepared, v0.10.0 the latest published release) and the live GitHub
repository. Portuguese version:
[openssf-best-practices.pt-BR.md](openssf-best-practices.pt-BR.md).

Criterion IDs and wording follow
<https://www.bestpractices.dev/en/criteria/0>.

## How to read this document

- Status is one of **Met**, **Unmet**, **N/A**, or **Owner to confirm**.
  "Owner to confirm" carries a proposed answer, but it depends on facts
  only the owner knows (mail inbox, personal training).
- Repo paths are relative to
  <https://github.com/platform-cortex/rusticide/blob/main/>; prepend that
  prefix when the form asks for a URL.
- `REPO` below stands for <https://github.com/platform-cortex/rusticide>.

## Summary

- Criteria: 67.
- Met: 53.
- Unmet: 0.
- N/A: 9 (all `crypto_*`: the software uses no cryptography).
- Owner to confirm: 5.
- The gaps found while preparing these answers are fixed; see
  [Fixes applied](#fixes-applied).

## Project form fields

- Name: rusticide.
- Description: pure-Rust deep learning framework modelled on PyTorch's
  design (tensor core, torchgen-style operator schemas, dispatch table);
  runs GGUF models (TinyLlama, Qwen2.5, BitNet b1.58) on CPU.
- Home page URL and repository URL: `REPO`.
- License: `MIT OR Apache-2.0`.
- Implementation language: Rust.

## Basics

- `description_good` -- **Met**. The README opens with what the software
  does and which problem it addresses. Evidence: `README.md`.
- `interact` -- **Met**. `README.md` "Getting started" shows how to get
  the source, and its "Feedback and security" section links the issue
  tracker (`REPO/issues`), `SECURITY.md`, the releases (`REPO/releases`)
  and `CONTRIBUTING.md`.
- `contribution` -- **Met**. Evidence: `CONTRIBUTING.md` (pull requests,
  branching, commit messages, review).
- `contribution_requirements` -- **Met**. `CONTRIBUTING.md` lists
  conventional commits, DCO sign-off, TDD, the quality gate
  (`mise run ci:quick`) and the 100% coverage requirement.
- `floss_license` -- **Met**. Dual-licensed MIT OR Apache-2.0. Evidence:
  `LICENSE`, `LICENSE-APACHE`, `Cargo.toml` `license`.
- `floss_license_osi` -- **Met**. MIT and Apache-2.0 are OSI-approved.
- `license_location` -- **Met**. `LICENSE` and `LICENSE-APACHE` in the
  repository root, full texts in `LICENSES/`, SPDX headers on files
  (`REUSE.toml`, checked by `mise run comply` in CI).
- `documentation_basics` -- **Met**. `README.md`, `docs/ARCHITECTURE.md`,
  design specs in `docs/plan/`, `docs/UNSAFE.md`.
- `documentation_interface` -- **Met**. The CLI interface (`schema`,
  `version`, `run`) is documented in `README.md`; the library API is
  documented with rustdoc (`cargo doc`, `rustdocflags = -D warnings` in
  `.cargo/config.toml`). The `documentation` URL in `Cargo.toml` points
  to the repository docs (`REPO/tree/main/docs`).
- `sites_https` -- **Met**. All project sites are on github.com, served
  over HTTPS only.
- `discussion` -- **Met**. GitHub issues and pull requests at
  `REPO/issues`: searchable, URL-addressable, joinable with a free
  account, no proprietary client. (GitHub Discussions is disabled.)
- `english` -- **Met**. All documentation, code comments and templates
  are in English; issues are accepted in English.
- `maintained` -- **Met**. 110 commits since 2026-11-01, last commit
  2026-12-09; releases v0.7.0 to v0.10.0 in November 2026.

## Change control

- `repo_public` -- **Met**. Public Git repository at `REPO`.
- `repo_track` -- **Met**. Git records author, date and change for every
  commit; commits are GPG-signed (`AGENTS.md`, `CONTRIBUTING.md`).
- `repo_interim` -- **Met**. Every commit between releases is on `main`
  (351 commits, linear history).
- `repo_distributed` -- **Met**. Git.
- `version_unique` -- **Met**. Each release has a unique version computed
  by GitVersion (`GitVersion.yml`) and declared in `Cargo.toml`.
- `version_semver` -- **Met**. Semantic Versioning (`0.10.0`, `0.10.1`).
- `version_tags` -- **Met**. Every release is a `v<version>` tag created
  by CI (`.github/workflows/cicd.yml` job `tag`); see `REPO/tags`.
- `release_notes` -- **Met**. `CHANGELOG.md` (git-cliff, `cliff.toml`)
  and the notes on each GitHub release at `REPO/releases`.
- `release_notes_vulns` -- **Met**. Security fixes are named in the notes,
  e.g. `CHANGELOG.md` 0.10.1: "bump serde_json for RUSTSEC-2026-0650".

## Reporting

- `report_process` -- **Met**. Bugs go to `REPO/issues`, with templates in
  `.github/ISSUE_TEMPLATE/bug_report.md`; linked from `CONTRIBUTING.md`.
- `report_tracker` -- **Met**. GitHub issues.
- `report_responses` -- **Owner to confirm**. Proposed: Met, "no bug
  reports have been filed yet (0 issues as of 2026-12-09); reports are
  acknowledged when they arrive". Confirm none arrived by other channels.
- `enhancement_responses` -- **Owner to confirm**. Proposed: Met, same
  justification as above (no enhancement requests filed yet).
- `report_archive` -- **Met**. GitHub issues and pull requests are public
  and searchable at `REPO/issues` and `REPO/pulls`.
- `vulnerability_report_process` -- **Met**. `SECURITY.md`, also shown on
  `REPO/security/policy`, linked from `README.md` "Feedback and security"
  and from `CONTRIBUTING.md`.
- `vulnerability_report_private` -- **Met**. `SECURITY.md` names GitHub
  private vulnerability reporting, enabled on the repository since
  2026-12-09, as the preferred channel (`REPO/security/advisories/new`),
  with private e-mail contacts as the fallback.
- `vulnerability_report_response` -- **Owner to confirm**. Proposed: N/A,
  "no vulnerability reports received in the last 6 months". `SECURITY.md`
  commits to a first response within 14 days. GitHub private reporting
  has been enabled only since 2026-12-09, so the owner's inboxes are the
  record for the earlier months.

## Quality

- `build` -- **Met**. `cargo build` / `mise run build`; Cargo rebuilds
  from source. Evidence: `README.md` "Getting started".
- `build_common_tools` -- **Met**. Cargo, the standard Rust build tool;
  `mise` only pins tool versions.
- `build_floss_tools` -- **Met**. rustc, Cargo, clippy, rustfmt, mise,
  cargo-tarpaulin: all FLOSS.
- `test` -- **Met**. Unit, integration and doctests in every crate, run
  with `cargo test` or `mise run test`, documented in `README.md` and
  `CONTRIBUTING.md` "Testing".
- `test_invocation` -- **Met**. `cargo test` works with no extra setup
  (model-backed reference tests skip themselves when `RUSTICIDE_MODELS`
  is unset).
- `test_most` -- **Met**. `mise run test` enforces 100% line coverage
  with cargo-tarpaulin (`--fail-under 100`, `mise.toml` task `test`).
- `test_continuous_integration` -- **Met**. `.github/workflows/cicd.yml`
  runs `mise run ci:quick` on x86_64 and arm64 for every pull request and
  push to `main`.
- `test_policy` -- **Met**. Strict TDD and the 100% coverage gate are
  policy: `CONTRIBUTING.md` "Testing", `AGENTS.md` "Code rules".
- `tests_are_added` -- **Met**. The coverage gate fails CI when new code
  lacks tests; recent features ship with tests, e.g. BitNet in v0.10.0
  with `crates/rusticide-bitnet/src/forward_tests.rs`.
- `tests_documented_added` -- **Met**. `CONTRIBUTING.md` "Testing" and
  the "Testing" section of `.github/PULL_REQUEST_TEMPLATE.md`.
- `warnings` -- **Met**. rustc and clippy (pedantic, nursery, cargo
  groups) in `[workspace.lints]` of `Cargo.toml`.
- `warnings_fixed` -- **Met**. `-D warnings` in `.cargo/config.toml` and
  `warnings = "deny"` make every warning a build error, locally and in CI.
- `warnings_strict` -- **Met**. clippy pedantic + nursery + cargo groups,
  `unsafe_code = "deny"` workspace-wide, `undocumented_unsafe_blocks =
  "deny"` in `crates/rusticide-simd/Cargo.toml`.

## Security

- `know_secure_design` -- **Owner to confirm**. Proposed: Met. Supporting
  evidence: `docs/UNSAFE.md` (unsafe confined to two crates, safe public
  API), fallible allocation for sizes from untrusted input (`README.md`
  "Design decisions"), least-privilege workflow permissions. The owner
  must state their own secure-design knowledge.
- `know_common_errors` -- **Owner to confirm**. Proposed: Met. Supporting
  evidence: memory safety via Rust, no `unwrap()`/`expect()` in
  production code, fuzzing of the GGUF parsers
  (`crates/rusticide-fuzz/fuzz_targets/`), Miri, CodeQL.
- `crypto_published` -- **N/A**. rusticide implements and calls no
  cryptography. `fastrand` is used only for token sampling, never for
  keys or nonces. Release signing is done by Sigstore cosign in CI, not
  by the software.
- `crypto_call` -- **N/A**. Same justification.
- `crypto_floss` -- **N/A**. Same justification.
- `crypto_keylength` -- **N/A**. Same justification.
- `crypto_working` -- **N/A**. Same justification.
- `crypto_weaknesses` -- **N/A**. Same justification.
- `crypto_pfs` -- **N/A**. Same justification.
- `crypto_password_storage` -- **N/A**. The software stores no passwords.
- `crypto_random` -- **N/A**. The software generates no keys or nonces.
- `delivery_mitm` -- **Met**. Source and binaries are delivered only over
  HTTPS from github.com; release files are signed keyless with cosign and
  attested with `actions/attest` (`.github/workflows/publish.yml`).
- `delivery_unsigned` -- **Met**. `SHA256SUMS` is published with its own
  Sigstore bundle (`SHA256SUMS.sigstore.json`) on each release, e.g.
  `REPO/releases/tag/v0.10.0`; hashes are never fetched over HTTP.
- `vulnerabilities_fixed_60_days` -- **Met**. 0 open Dependabot alerts on
  2026-12-09; `mise run security` (cargo audit + cargo deny) runs in the
  CI `supply-chain` job; RUSTSEC-2026-0650 fixed in 0.10.1.
- `vulnerabilities_critical_fixed` -- **Met**. Same evidence; advisories
  fail CI until fixed.
- `no_leaked_credentials` -- **Met**. gitleaks scans the full history on
  every CI run (`cicd.yml` job `secrets`, config `.gitleaks.toml`), and
  GitHub secret scanning with push protection is enabled.

## Analysis

- `static_analysis` -- **Met**. CodeQL (`.github/workflows/codeql.yml`,
  called from `cicd.yml` job `sast`), clippy at pedantic level,
  cargo audit and cargo deny (`deny.toml`), OpenSSF Scorecard
  (`.github/workflows/scorecards.yml`).
- `static_analysis_common_vulnerabilities` -- **Met**. CodeQL's security
  queries and the RustSec advisory database.
- `static_analysis_fixed` -- **Met**. No open medium-or-higher findings;
  the only open code-scanning alert is the low-severity Scorecard
  `CIIBestPracticesID`, which this registration resolves.
- `static_analysis_often` -- **Met**. CodeQL and clippy run on every
  pull request and push to `main`; CodeQL also weekly.
- `dynamic_analysis` -- **Met**. Miri runs `rusticide-simd` (the only
  crate with `unsafe` blocks) for aarch64 and x86_64 on every pull request
  and push to `main` (`cicd.yml` job `miri`). The nightly workflow
  (`.github/workflows/nightly.yml`) also fuzzes the GGUF parsers with
  cargo-fuzz and runs Miri on the whole workspace.
- `dynamic_analysis_unsafe` -- **Met**. Rust is memory-safe outside
  `unsafe`; `rusticide-simd` is checked by Miri with strict provenance.
  `rusticide-alloc` may use `unsafe` but holds no `unsafe` block today.
- `dynamic_analysis_enable_assertions` -- **Met**. Tests, coverage and
  Miri run debug builds, so `debug_assert!` and overflow checks are on;
  release builds turn them off.
- `dynamic_analysis_fixed` -- **Met**. No open findings from Miri or
  fuzzing.

## Gaps (Unmet)

None. Every passing-level criterion is Met, N/A, or awaiting the owner's
confirmation.

## Fixes applied

The gaps found while preparing these answers, and how each was closed:

1. **GitHub private vulnerability reporting** is enabled on the
   repository (2026-12-09). `SECURITY.md` names it as the preferred
   channel, with e-mail as the fallback, and commits to a first response
   within 14 days. Affects `vulnerability_report_private` and
   `vulnerability_report_response`.
2. **The "Nightly Fuzz & Bench" workflow** (`.github/workflows/nightly.yml`)
   is repaired. The `fuzz` job failed to link: cargo-fuzz builds with the
   release profile, which inherited fat LTO from the root
   `.cargo/config.toml`, and LTO dropped the sanitizer-coverage globals
   (`undefined reference to __sancov_gen_`).
   `crates/rusticide-fuzz/.cargo/config.toml` now turns LTO off for the
   fuzz build only. The `miri` job asked for the `miri` component on the
   stable channel, which does not ship it. Both jobs now use the dated
   `nightly-2026-08-03` through `./.github/actions/setup-rust-env`, like
   the `miri` job in `cicd.yml`, and cargo-fuzz comes from `mise.lock`.
3. **The root `CII_BEST_PRACTICES.md` is deleted.** It predated this
   document and made claims that did not match the repository; this
   document replaces it.
4. **The `documentation` URL in `Cargo.toml`** pointed to
   `https://docs.rs/rusticide`, a `0.0.0` placeholder crate. It now points
   to `REPO/tree/main/docs`.
5. **`README.md` has a "Feedback and security" section** linking
   `REPO/issues`, `SECURITY.md`, `REPO/releases` and `CONTRIBUTING.md`.
6. **Repository settings.** The GitHub repository description is set, and
   secret scanning and push protection are enabled (2026-12-09), on top
   of the gitleaks scan in CI.

## Badge

Once bestpractices.dev assigns the project ID, add this line next to the
OpenSSF Scorecard badge at the top of `README.md`, replacing `<ID>`:

```markdown
[![OpenSSF Best Practices](https://www.bestpractices.dev/projects/<ID>/badge)](https://www.bestpractices.dev/projects/<ID>)
```

Scorecard's `CII-Best-Practices` check, and its open
`CIIBestPracticesID` alert, clear on the next Scorecard run after the
badge reaches "passing".
