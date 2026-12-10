# Changelog

All notable changes to this project will be documented in this file.

## [0.10.1] - 2026-12-10

### Bug Fixes

- **deps:** bump serde_json for RUSTSEC-2026-0650

### Refactor

- **transformer:** split decode unit work
- **simd:** tidy the tiled attention kernels

### Documentation

- **plan:** add the grouped attention design
- **plan:** add the grouped attention plan
- **plan:** describe grouped decode units
- **plan:** describe short decode units
- **plan:** add the register tiling task
- **plan:** record the row-pair tiling
- **plan:** record the M1 attention results
- **plan:** record the tiled AVX2 CI proof
- record the grouped attention results

### Performance

- **bench:** add the long prefill and decode rows
- **bench:** re-record the M1 baseline
- **kernels:** add the grouped attention kernels
- **transformer:** group prefill attention
- **transformer:** group decode attention
- **transformer:** keep short decode on the pool
- **simd:** tile the grouped attention kernels

### Miscellaneous Tasks

- **version:** migrate to GitVersion 7
- **lint:** allow loose list continuation
## [0.10.0] - 2026-11-13

### Features

- **kernels:** quantize activations per row
- **quantize:** read the i2_s format
- **kernels:** run i2_s products portably
- **transformer:** add squared ReLU and sub-norms
- **bitnet:** add the bitnet-b1.58 family
- **bench:** measure BitNet prefill and decode

### Bug Fixes

- **transformer:** reject zero decoder sizes
- **model:** scale only the ternary row it writes

### Refactor

- **transformer:** host the decoder helpers
- **transformer:** host attention and the feed-forward
- **transformer:** host the decoder model

### Documentation

- state when the CICD workflow runs
- draft the BitNet design
- plan the BitNet milestone
- name the bitnet.cpp commit the fixtures come from
- **plan:** record the shared family loader
- record the BitNet results
- state how the iMac baseline was picked
- document I8_S rounding, rewrap long lines
- **readme:** describe milestone 3 and BitNet
- complete the iMac Pro BitNet results
- list only the open BitNet follow-ups
- update the iMac Pro BitNet results

### Performance

- **bench:** re-record the M1 baseline
- **bench:** re-record the iMac Pro baseline
- **bench:** re-record the iMac Pro baseline

### Testing

- **bitnet:** capture the bitnet.cpp fixtures
- run the reference parity from the facade
- **fuzz:** fuzz the bitnet-b1.58 loader
- **bitnet:** check greedy parity with bitnet.cpp
- **reference:** name the reference in failures
- **bitnet:** load i2_s projections in a model

### Miscellaneous Tasks

- pick the publish check runner by variable
## [0.9.0] - 2026-11-13

### Features

- **simd:** gate NEON on a detected token
- **kernels:** select the adapter at run time
- **kernels:** add the avx2 adapter shell
- **simd:** run Q4_K on AVX2
- **simd:** run Q6_K on AVX2
- **simd:** run Q5_0 and Q8_0 on AVX2

### Bug Fixes

- **kernels:** expect avx2 under Miri, check it in CI

### Refactor

- **simd:** share the group views
- **kernels:** share the per-format dot wrappers
- **simd:** host the portable f32 dot kernels
- **kernels:** one shape for the f32 wrappers
- **kernels:** name the float module at its uses

### Documentation

- draft the runtime adapters design
- plan the runtime adapters milestone
- point AGENTS.md at the runtime adapters plan
- **kernels:** state the group_kernel! contract
- **unsafe:** rewrap the AVX2 kernel paragraph
- **simd:** explain the Q5_0 unpack closure
- **simd:** bound the f32 FMA claim to non-NaN
- record the runtime adapters results
- correct the runtime adapters results
- record the quiet M1 baseline

### Performance

- **kernels:** scan activations once per product
- **bench:** re-record the M1 baseline
- **kernels:** hand kernels views in place
- **bench:** re-record the M1 baseline
- **bench:** record the iMac Pro baseline
- **simd:** fuse the f32 dots with AVX2 FMA
- **build:** align x86_64 loops to 32 bytes
- **bench:** re-record the M1 baseline
- **bench:** re-record the iMac Pro baseline
- **bench:** re-record the M1 baseline quietly
## [0.8.0] - 2026-11-02

### Features

- **simd:** add the NEON kernel crate
- **kernels:** select a neon adapter at build
- **kernels:** add the row-group layout port
- **simd:** run Q4_K on NEON
- **simd:** run Q6_K on NEON
- **simd:** run Q5_0 and Q8_0 on NEON

### Bug Fixes

- **kernels:** guard zero-byte rows in dot_matrix

### Refactor

- **kernels:** make a row-group layout whole
- **simd:** share the NEON group helpers
- **simd:** share the group kernel checks
- **simd:** generalize the group activation view

### Documentation

- draft the NEON adapter design
- plan the NEON adapter milestone
- record the NEON adapter results
- correct the llama.cpp comparison

### Performance

- **kernels:** quantize batch tokens in parallel
- **llama:** run per-token batch work on the pool
- **llama:** rotate batch tokens in parallel
- **bench:** re-record the M1 baseline
- **sampling:** filter only the top-k survivors
- **model:** sample logits without a copy
- **bench:** re-record the M1 baseline
- **bench:** re-record the M1 baseline

### Testing

- **llama:** rename the tiny tensor salt to offset
- **sampling:** prove survivor bit-identity

### Miscellaneous Tasks

- raise the MSRV to 1.98
- gate Miri and arm64
- apply final review findings
- fix the arm64 and portable coverage gates
## [0.7.1] - 2026-11-02

### Bug Fixes

- **io:** reject tensors that share bytes
- **io:** cap metadata array elements
- **io:** load only regular files
- **cli:** free the model file before generating

### Testing

- **io:** drop the unreachable overlap helper arm
## [0.7.0] - 2026-11-01

### Features

- **bench:** compare results with a baseline
- **bench:** measure kernels and tokens/s
- **bench:** gate tokens/s on a baseline

### Bug Fixes

- **bench:** reject non-finite throughputs
- **bench:** gate on the fastest run
- **bench:** baseline from three sessions
- **bench:** fail CI on crashes, fix task refs
- **kernels:** bound dot to the shorter slice
- **kernels:** bound scheduler and dot sizes
- **bench:** check sizes, drop dead error
- **bench:** read lscpu without a SIGPIPE race

### Refactor

- **kernels:** route f32 kernels via adapter
- **kernels:** own the quantized kernels
- **kernels:** schedule matrix products
- **kernels:** add the mix_rows port

### Documentation

- design the kernel facade and perf gate
- plan the kernel facade milestone
- record 0.6.0 decisions in the specs
- **kernels:** document Weights invariants
- close the kernel facade milestone
- correct the facade results
- record the SHA-pinned actions policy
## [0.6.0] - 2026-11-01

### Features

- **model:** keep block-quantized weights quantized
- **model:** batch matmul and forward over tokens

### Documentation

- record the inference performance milestone

### Performance

- **quantize:** multiply weights in integer arithmetic
- **quantize:** monomorphize the integer row kernels
- **model:** share one parallel region per input
- run the forward pass on the thread pool
- **quantize:** unpack Q4_K scales a word at a time
- **llama:** run the prompt as one batched pass
- **quantize:** unpack Q5_0 once per token batch
- **quantize:** batch the Q4_K and Q6_K dots
- **llama:** run attention heads in parallel

### Testing

- **quantize:** vary every quant bit in the kernel checks
- **model:** cover raw block access on every source
## [0.5.0] - 2026-10-31

### Features

- **tokenizer:** load tiktoken vocabularies

### Bug Fixes

- **tokenizer:** treat eog texts as special tokens

### Documentation

- record the tokenizer performance findings
- record the same-vocabulary tiktoken results
- record the eight-workload tiktoken results

### Performance

- **tokenizer:** compile each pattern set once
- **tokenizer:** reuse ids of repeated pieces
- **tokenizer:** pre-tokenize on a dfa engine
- **tokenizer:** merge short words linearly
- **tokenizer:** hash merge pairs without siphash
- **tokenizer:** queue rank and position only
- **tokenizer:** split with anchored searches
- **tokenizer:** merge words up to 64 bytes in place
- **tokenizer:** store merge ranks as u32
- **tokenizer:** index long words with u32
- **tokenizer:** derive the tiktoken merge list

### Testing

- **tokenizer:** cover words past the short path
- **tokenizer:** compile reference patterns once

### Miscellaneous Tasks

- **coverage:** raise tarpaulin's test timeout
## [0.4.1] - 2026-10-31

### Bug Fixes

- **deny:** check all features, trim licenses
## [0.4.0] - 2026-10-31

### Features

- **quantize:** add Q8_0 and Q5_0
- **io:** reject unsupported tensor types lazily
- **tokenizer:** pre-tokenize with regex patterns
- **tokenizer:** stop on every end-of-generation token
- **llama:** add qwen2 variant and rope style
- **llama:** run qwen2 models

### Bug Fixes

- **hooks:** pass the message file to commit-lint
- **build:** keep -D warnings and make native opt-in
- **tokenizer:** map gpt2 bytes to unicode
- **llama:** pin the qwen2 rope key, share rotate
- **tokenizer:** parse special tokens in prompts

### Refactor

- **quantize:** look block formats up in one table
- seal BlockFormat, mark enums non_exhaustive

### Documentation

- **agents:** keep worktrees under .worktrees/
- record both dev machines and the Qwen2.5 file
- plan milestone 2 (qwen2)
- state the 1.96 MSRV in the remaining docs
- tie the MSRV to the rust-skills guide
- document qwen2 support
- mark milestone 2 and refresh quantize metadata
- list qwen2 among the tested families

### Performance

- **tokenizer:** merge bpe pairs with a heap

### Testing

- **llama:** pin qwen2 bias before rope
- **llama:** pin greedy parity on Qwen2.5
- **llama:** require three reference cases

### Miscellaneous Tasks

- bump mise-action, setup-uv and install-action
- add a build:release mise task
- raise the MSRV to 1.96
- **hooks:** use the hk 2.10.0 config schema
- **release:** refresh the v0.4.0 changelog
## [0.3.0] - 2026-10-23

### Features

- **kernels:** add shared f32 kernels and route ggml through them
- **model:** add model sources, f32 weights and the KV cache
- **model:** add the Model contract and architecture registry
- **model:** add the streaming generation loop
- **llama:** read llama configuration and weights
- **llama:** run the llama forward pass with a KV cache
- **rusticide:** add the run subcommand

### Bug Fixes

- **tokenizer:** decode SentencePiece pieces to text like llama.cpp
- **tokenizer:** encode SentencePiece text with llama.cpp's merge order
- **rusticide:** flush streamed text as it is generated

### Documentation

- **plan:** design end-to-end text generation with rusticide run
- **plan:** plan milestone 1 of rusticide run (TinyLlama)
- document rusticide run and the reordered roadmap
- fix the crate graph and wrap long lines
- correct the crate graph and fuzz coverage

### Testing

- **llama:** pin greedy parity with llama.cpp on TinyLlama
- **llama:** pin the embedding overflow checks
## [0.2.0] - 2026-10-23

### Features

- **schema:** add FunctionSchema and corpus round-trip
- **dispatch:** add IValue and Stack
- **dispatch:** add KernelFunction, aliasing guard
- **dispatch:** add Dispatcher and OperatorEntry
- **core:** add element-access error variants and Element
- **core:** build tensors from slices and read/write elements
- **core:** add deep_copy and the EagerOps reshape/contiguous
- **core:** add eager broadcasting add and 2-D matmul
- **io:** add the GGUF value layer
- **io:** parse GGUF headers, metadata and tensor infos
- **io:** materialize GGUF tensors, dequantizing quantized types
- **ggml:** port the math operators onto rusticide-core
- **rusticide:** add the facade crate with an embedded CLI
- **dispatch:** let kernels return errors
- **core:** expose ordered paired storage reads

### Bug Fixes

- **mise:** build cargo tools without cargo-binstall
- **schema:** reject ")" before "(" in annotations
- **core:** saturate Shape::numel on overflow
- **core:** saturate contiguous strides
- **core:** type-enforce storage length and fallible eager copies
- **quantize:** allocate dequantized output fallibly
- **core:** acquire paired read locks in a global order
- **sampling:** reject non-finite logits in sample_with_temp
- **ggml:** recompute the graph on every forward
- **tokenizer:** reject non-finite scores from GGUF metadata
- **ci:** run the nightly fuzz job through mise
- **sampling:** order logits with total_cmp and map NaN to -inf
- **tokenizer:** build the piece lookup once and bound token length
- **tokenizer:** walk a compact arena trie in linear time
- **ggml:** size GetRows rows with saturating shape math
- **io:** reject duplicate metadata keys
- **tokenizer:** drop the unused Trie Default impl
- **tokenizer:** binary-search sorted trie edges
- **mise:** resolve the lockfile online in release:prepare
- **sampling:** reject non-finite logits in greedy sampling
- **changelog:** give git-cliff a body template and a [git] table

### Refactor

- **quantize:** rebind to rusticide-core and split by format
- **sampling:** rebind to rusticide-core and split by concern
- **ggml:** rebind the compute graph to rusticide-core and split
- **tokenizer:** read GGUF metadata from rusticide-io, drop Model
- **fuzz:** retarget the GGUF targets at rusticide-io

### Documentation

- **plan:** amend tasks 19-21 for the shipped release
- record the Tasks 17-18 re-plan outcome
- retarget the repository at rusticide
- correct the EagerOps seam and purge stale references
- fix intra-doc links and document trusted-API and locking caveats

### Testing

- **dispatch:** prove slot indexing and entry reuse
- **core:** pin matmul and broadcast index order
## [0.1.0] - 2026-10-22

### Features

- **core:** add DType with promotion rules
- **core:** add Device, Layout and Error types
- **core:** add Shape with broadcasting and Strides
- **alloc:** add Buffer and establish the unsafe policy
- **core:** add Storage with shared mutable buffers
- **core:** add DispatchKey and BackendComponent
- **core:** add DispatchKeySet
- **core:** add Tensor, TensorImpl and VersionCounter
- **schema:** add Type with round-trip-asserted parsing
- **schema:** add Annotation with the exclusivity rule
- **schema:** add Argument, Arguments, Return and OperatorName
- **cli:** add the rusticide binary

### Bug Fixes

- **core:** make DType promotion commutative
- **alloc:** restore the full workspace lint set in rusticide-alloc
- **core:** stop AllocationFailed lying about overflowed sizes
- **core:** replace loose backend-count assertion with exact compile-time check
- **core:** close DispatchKeySet's dispatch-safety gaps
- **core:** drop speculative Tensor::storage_offset getter
- **schema:** DRY BaseTy's string table, cover every variant in tests
- **schema:** make BaseTy table-completeness a compile-time guarantee
- **mise:** drop glaucus feature from coverage run
- **mise:** skip string deps in version:sync
- **ci:** publish only the tagged commit
- **ci:** narrow codeql.yml to what cicd.yml grants
- **ci:** run the gitleaks CLI instead of the action
- **mise:** install every tool from prebuilt binaries
- **mise:** checksum every prebuilt tool binary

### Refactor

- **schema:** split BaseTy into its own module
- rename xllm imports to rusticide
- **schema:** drop redundant empty alias check
- **schema:** share the round-trip check

### Documentation

- import licensing and community documentation
- add the rusticide framework design and foundation plan
- repair planning documents after the global rename
- stop the plan's SPDX example from tripping comply
- correct the SPDX header the plan tells every task to write
- point plan links at the framework design
- **plan:** use rusticide crate names
- make AGENTS.md the single source of truth
- describe the CI/CD pipeline and release flow

### Styling

- apply rustfmt to rusticide-core

### Testing

- **schema:** give BaseTy::parse direct test coverage
- **schema:** cover the before/after multi-letter alias exclusivity
- **alloc:** cover Buffer::is_empty
- **core:** cover the remaining getters and paths
- **schema:** cover rejection and guard paths

### Miscellaneous Tasks

- import the engineering scaffold
- complete the scaffold import
- import the five surviving crates from xllm
- repair workspace after reset
- restore correct exclude path for rusticide-fuzz
- **license:** add SPDX headers across the repo
- lower MSRV to 1.88 and track Cargo.lock
- move build.rs into crates/rusticide
- **mise:** import the task suite and hk hooks
- bump toolchain to 1.99 and dirs to 7
- **mise:** remove glaucus-only tasks
- **claude:** track settings and project skills
- **license:** add SPDX headers to the Claude files
- bump action pins and run the pin checker via uv
- **rust-env:** adopt glaucus's setup-rust-env composite
- centralise cargo profiles in .cargo/config.toml
- regenerate .gitignore; taplo skips build output
- **mise:** add release tasks with cosign and syft
- replace ci.yml with a glaucus-style CICD pipeline
- publish signed, attested multi-platform releases
- **taplo:** skip the machine-local mise.local.toml

<!-- generated by git-cliff -->
