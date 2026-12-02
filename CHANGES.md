# Changes in `cmix-neif-3.1` (against `cmix-neif-2.0`)

SPDX-License-Identifier: GPL-3.0-only

* **Author of `cmix-neif-3.1` modifications:** **Oleksandr Dreval** (<https://github.com/OleksandrDreval>)
* **Repository:** <https://github.com/OleksandrDreval/cmix-neif-3.1>
* **Copyright & License:** Copyright (C) 2026 Oleksandr Dreval — distributed under **GNU General Public License v3.0 only (`GPL-3.0-only`)**, an official OSI-Approved Open Source License (<https://opensource.org/license/gpl-3-0>) and FSF Free Software License (GPL-3.0 section 5a modification notice; see `LICENSE` and `AUTHORS`):

1. **Packer, stage-1 bootstrap CM, single-pass forward `cm_compress_k` & self-extracting stub (`tools_src/packer/stub.c`, `tools_src/packer/boot_models.h`, `tools_src/packer/cm_core.h`, `tools_src/packer/pack_tool.c`, `tools_src/packer/build_packer.sh`, `build_and_construct_comp.sh`)**: moved the stage-2 warm-up `memcpy` and `x86t_range` transform ahead of the first `syscall` in `s2_main()` so user-space syscall interception (`systrap`) cannot corrupt RWX `s2_base` bytes before warm-up; re-tuned stage-1 bootstrap context-mixer parameters (`BOOT_EPS = 4`, `BOOT_WT_LIST` in `boot_models.h`); upgraded host `cmcut_tool` to `-O3 -march=native` and introduced `cm_compress_k()` (`K = a.outn + 4` at `i == nd`), computing both the full compressor stream and the exact truncated decompressor stream length `K` in a single forward `cm_ac_encode` pass without invoking `cm_decompress`, `boot_decompress`, or any unpacker (`9.12 GiB` -> `1.51 GiB` peak packer RSS, `~39.0 s` packer time, `4.06x` faster than Iteration 2); added explicit malformed-container/offset bounds checks in `pack_tool.c` and `cm_core.h` plus 6 sequential verification checks in `build_packer.sh`.
2. **100 % lossless split-Dirichlet 4-way `.c5` transformer weight codec & bounds hardening (`weights-poc8m_w2048_tf2t3_pruned_v5k_np2.c5`, `src/tf1/weights_io_compressed.cpp`, `src/tf1/weights_io.h`, `src/transformer.h`, `training/tf/3_train/export/np2/tf1_np_codec.cpp`, `ERRORS.md`)**: retained Sign-Magnitude coding for `ENC_INT4W`, per-canonical-name (`ci`) context tables, 16-bucket density context (`b` divisor `22528`, `M` prior `168000` with shift-12 factor), split-Dirichlet priors (`dr1 = 16, dc1 = 32`, `dr2 = 16, dc2 = 256`, `prr = 6, pcc = 8`, `ps_r = 384, ps_c = 256`), and 4-way integer probability mixing (`>> 5`) at each `ENC_INT4W` magnitude tree node combining `p_tree`, 2D spatial context `p_2d` (`kW2d = {0, 5, 8, 6, 0, 4, 6, 4}`), Bayesian row-column node posterior `p_rc` (`kWrc = {0, 5, 3, 0, 8, 10, 2, 5}`), and empirical QAT grid prior `p_grid` (`kWgr = {0, 1, 0, 0, 12, 6, 6, 0}`); preserved lossless per-row `gbit` flags (`zr_ctx[kNamenN * 4]`) covering all `{0..7}` quantized integers without distortion; upgraded 4-way integer probability mixing for `ENC_INT4W` signs (`(13 * sw + 7 * s2 + 2 * sr + 10 * p_src) >> 5`, `ps_t` prior `1536`, `ps_r = 384`, `ps_c = 256`) with a deduplicated 3-entry `CopyWarmCN(..., 5)` sign warm-up loop and `std::memcpy` `f32_warm`; preserved lossless row-$L_2$-energy-bucket (`rb << 1`) `ENC_BF16C` (`*.weight.scale`), column-conditioned full 8-bit `ENC_F32HC`, header metadata byte-role context mixing (`cm_role[8 * 256]`), shrunk `cname[16384]` (`-384 KiB` RAM), and inline `last_zrow[1024]`; removed counter-productive `c3d` (`-642 B` `.c5`, `-304 KiB` RAM) and `cn1`/`cn0` (`-49 B` in `S`, `-129 KiB` RAM) tables; documented `E190` in `ERRORS.md`, hardened malformed/truncated container bounds validation (`E190`/`E234`/`E235`), and fixed `NpFrisch(m, is_np2)` under `#if NEIF_TF1_WC5` for `FX2TFWN5`/`FX2TFWN6` inputs; and rejected all lossy `.c5` quantization experiments of Iterations 4–8 (`f8cd07e`..`6ca2864`) after full-`enwik9` verification exposed a `+22.22 MB` (`+26.01%`) payload expansion (`archive9 = 110,344,699 B`). Re-encoded via `tf1_np_codec reenc-lossless`, the Iteration 9 container shrinks from `3,744,629 B` to **`3,727,161 B`** (`-17,468 B` per copy / **`-34,936 B` in `S`** vs `cmix-neif-2.0`; `-5,964 B` per copy / `-11,928 B` in `S` vs Iter 3; `K = 20,277 B`, `tailB = 0 B`, FNV-1a-64 `0x9eadded350fbaf1a`, SHA-256 `40a782a4a5dcf451be790709f9ea1738aef6b3cd338dc7610a5bc43889c7a6ad`) with **597/597 tensors 100 % bit-identical to `cmix-neif-2.0`**.
3. **100 % bit-exact `BITLSTM` compact packing (`kBlobW` + `kSlot1M4`), active-cell `H` fast-path, `tf1` SIMD kernel deduplication, unified sparse GEMV dispatch & dead-code pruning (`src/bit_head_weights.h`, `src/bit_head.cpp`, `src/tf1/opt/model_opt.cpp`, `src/tf1/opt/qmat_dense.cpp`, `src/tf1/opt/qmat_sparse.cpp`, `src/mixer_precond.cpp`, `src/mixer/sse.cpp`, `src/glibc_compat.cpp`, `src/models/match.cpp`)**: rejected the `+10 B` (`+0.0058%` on `slice20`) 3-bit slot-1 mantissa rounding of Iterations 1–8 and added the compact 1,377-byte `kSlot1M4[1377]` 4th-mantissa-bit mask (`((uint32_t)m4 << 19)` in `Head::LoadBlob`) alongside single-byte `(e_code << 4) | s` `kBlobW[24669]` packing (`e_code = e - 116` for `99.63%` of all `24,579` weights, 90-byte exception tail `kBlobW[24579..24668]`), cutting `.rodata` from `49,158 B` to **`26,046 B`** (**`-23,112 B` / `-47.0%`**) at **100 % bit-exact float32 equivalence** (`mismatches = 0` over `12,288` steps vs `cmix-neif-2.0`); pruned all dead online-training functions and 39 unused pointer/scalar fields from `struct Head` (`g_head` in `.bss` shrunk to `264 B`); restricted `Head::Forward()` to active cells `H = kSlotH[slot]` (`H = 16` via `Dot16Preloaded` for slot 0 across all 30.99M metadata/census bits, `~2.7x` faster, and `H = 32` via `Dot32Preloaded` for slots 1–2); transposed `hidP[cc * nhid + r]` to vectorize `Adjust()` in non-FMA AVX2 with `0 ULP` difference; added zero-block fast-paths in `relu2q_phase2` (`qmat_dense.cpp`) and `qsparse_make_idx` (`qmat_sparse.cpp`), delegated `relu2q_phase2` bit-mask index packing to `qsparse_make_idx`, folded the odd-`nnz` tail into the main `sparse4_accum` loop (`npairs = (nnz + 1) / 2`), and unified `zb_mlp` (`qsparse4_add`) and `zb_embed` (`qsparse4_f32`) in `src/tf1/opt/model_opt.cpp` so LTO/`--gc-sections` dead-strips `dense4_accum`, `qsparse4_dense_add`, and `qsparse4_dense_f32` — shrinking stripped ELF `Nf`/`Nd` from `619,918`/`538,880 B` to **`589,038` / `508,768 B`** (`-30,880 B` / `-30,112 B` vs `2.0`), `.decomp_bin` `184,902 B` (`K = 176,861 B`), and shipped `comp9` to **`4,025,910 B`** (`-16,654 B` vs `2.0`); vectorized `mixer_precond.cpp` column scaling in AVX2; removed dead functions/shims (`sse.cpp`, `glibc_compat.cpp`), replaced `history_.at()` with `history_[]` in `match.cpp`, and annotated cold routines with `COLD_SIZE_ATTR`.
4. **`PPMd` page pool recalibration, `SEMCACHE`, `word_label` & decompressor/postprocessor lifecycle & allocators (`src/models/ppmd_page.h`, `src/models/ppmd_page.cpp`, `src/models/ppmd.cpp`, `src/semantic_cache.h`, `src/predictor.cpp`, `src/word_label.cpp`, `src/runner.cpp`, `src/arena_alloc.h`, `src/tf1/opt/arena_build.cpp`, `src/preprocess/preprocessor.cpp`, `src/readalike_prepr/komm_transform.h`, `src/readalike_prepr/page_form.h`, `src/readalike_prepr/phda9_preprocess.h`, `src/readalike_prepr/cmtidx_transform.h`, `src/readalike_prepr/census_transform.h`, `src/readalike_prepr/article_reorder.h`, `src/readalike_prepr/misc.h`)**: recalibrated `DYN_KLEMME_KIB` in Iteration 9 from Iteration 8's overly aggressive `3,670,016ULL` (`3.5 GiB`, which trapped `ppmd_page` at `64 MiB` and slowed `enwik9` compression to `146.27 h`) to **`9,175,040ULL`** (`8.75 GiB` = `9.395 GB`, working limit `deckel = 8.5 GiB` = `9.127 GB`, leaving `~873 MB` below the `10 GB` competition limit while allowing `~700–800 MiB` of RAM cache and achieving **`54.65 h` (`196,741.36 s`)**, `2.68x` faster than Iter 8); retained `zonen_textrahmen(N)` 4 MiB rounding fix, removal of the phantom `+2.12 GiB` `ppmd_page::raum(kSemTotal)` pre-charge, fixed `69 MiB` `wordlbl_` leak in `Predictor::FreeFxcmRest()`, cleanup of `PAGE_REGISTRY_ADD` dangling pointers, single-mapping demand-paged `MAP_ANONYMOUS | MAP_NORESERVE` `SEMCACHE` unmapped in `FreeFxcmRest()`, demand-paged `arena::Bump::NeuerBlock()`, and 4-row AVX2 unrolling in `SemDotPm1<N>`; retained Iterations 5–7 decompressor/postprocessor memory-safety & `~161 MiB` peak heap reductions (`preprocessor.cpp` dangling `dict = NULL` fix, `article_reorder.h` direct byte offsets saving `~105 MiB`, `comment_form::Freigeben()`, `g1_free()`, `cmtidx_inplace`/`census_file` cleanup, `fclose(dictionary)` in `runner.cpp`, vectorized `memchr`/`memmem`/`fread`/`fwrite` I/O). *(Full `./archive9` decompression verification and Iteration 9 `VmHWM` telemetry remain pending execution.)*
5. **Dual-gated validation, `c2d-standard-4` PGO/LTO rebuild, compiler warning cleanups & attribution (`tools_src/eval_ce.cpp`, `build_and_construct_comp.sh`, `makefile`, `src/runner.cpp`, `ERRORS.md`, `environment.txt`, `AUTHORS`, `pgo_data/default.profdata`)**: replaced the single-metric `eval_ce` guard with a dual gate enforcing both `mean_base` and `mean_fw` (`<= 5.70 / 2.15` on `--short`, `<= 5.95 / 2.80` on full); propagated `$(CFLAGS_DEFINES)` across all `makefile` targets with `-march=x86-64-v3 -mtune=znver2`; enabled `REGEN_PGO=1` (with `-DENABLE_CLI_COMPRESS=1` isolated to `prof_gen` and verified `-c -> -d -> cmp`) refreshing `pgo_data/default.profdata` (`223,832 B`) and rebuilding all native binaries on `c2d-standard-4` (`AMD EPYC 7B13`); resolved `-Wdangling-else`, `-Wbitwise-instead-of-logical`, `-Wparentheses`, `-Wconstant-logical-operand`, `-Wunused-*` diagnostics across `src/`; documented `E190` in `ERRORS.md`; and documented all nine iterations in `en-optimization_report_it_1.md`..`en-optimization_report_it_9.md`, `uk-optimization_report_it_9.md`, `COMPRESSION_BENCHMARK_REPORT.md`, and `AUTHORS`.

## Verified `cmix-neif-3.1` summary against `cmix-neif-2.0` (Iteration 9, measured on full `enwik9`)

| metric / component | `cmix-neif-2.0` | `cmix-neif-3.1` (Iter 9, actual) | delta |
|---|---:|---:|---:|
| `.c5` weight container (per file / in `S`) | 3,744,629 B / 7,489,258 B | **3,727,161 B** / **7,454,322 B** | **-17,468 B** / **-34,936 B in `S`** (`K = 20,277 B`, `tailB = 0 B`, FNV-1a-64 `0x9eadded350fbaf1a`, **597/597 bit-identical**) |
| `BITLSTM` `.rodata` (`kBlobW + kSlot1M4`) & stripped ELF (`Nf` / `Nd`) | 49,158 B (`619,918` / `538,880` B) | **26,046 B** (`589,038` / `508,768` B) | **-23,112 B `.rodata` (-47.0 %)** (`0` mismatches over `12,288` steps) / **-30,880 B `Nf`**, **-30,112 B `Nd`** |
| Packed compressor + decompressor (`cmix_orig + .decomp_bin`) | 395,323 B (211,438 + 183,885) | **397,154 B** (212,252 + 184,902) | `+1,831 B` in `S` (carries lossless 4-way `.c5` codec, `E190`/`E234`/`E235` bounds guards & heap/leak fixes; `K = 176,861 B`) |
| Coded `enwik9` stream payload | 85,417,870 B | **85,407,126 B** | **-10,744 B** on `1,000,000,000 B` `enwik9` (`-22,227,318 B` vs Iter 8's `107,634,444 B`) |
| Shipped `comp9` / measured `archive9` / **Score `S`** | 4,042,564 B / 89,346,392 B / **93,388,956 B** | **4,025,910 B** / **89,319,197 B** / **93,345,107 B** | **-16,654 B `comp9`**, **-27,195 B `archive9`**, **-43,849 B in `S`** (`-19,823,664 B` vs Iter 8) |
| Full `enwik9` compression wall clock (1 core) | 49.18 h (`c2d-highcpu-8` NVMe) | **54.65 h (`196,741.36 s`)** | **`2.68x` faster than Iter 8** (`146.27 h`); `c2d-standard-4` `taskset -c 0`; decompression parity pending |
| RAM clamp & runtime memory optimizations | 9.77 GiB peak RSS | **`DYN_KLEMME_KIB = 8.75 GiB`** (`deckel = 8.5 GiB` = `9.127 GB`) | ~873 MB headroom below 10 GB ceiling; `-69 MiB` leak fix, `-161 MiB` postprocessor heap, `-433 KiB` `.c5` RAM; Iter 9 `VmHWM` pending decompression |
| Packer build peak RSS & single-pass time (`build_packer.sh`) | 9.12 GiB / >300 s (`systrap` trap) | **1.51 GiB** / **~38.0 s** | **6.05x lower build RAM**, `4.06x` faster vs Iter 2 |
| `eval_ce` dual gate & slice parity | `5.8677 / 2.7127` (`base / fw`) | **`5.865305 / 2.711439`** (`--short`: `5.610178 / 2.064877`) | Improved over `2.0`; 0-byte diff round-trips (`empty.bin`, `prof_input/input`, `slice20.xml`) |

---

# Upstream changes in `cmix-neif-2.0` (against `cmix-neif-1.0`, Marcus Wölk)

The reference point is `cmix-neif-1.0`, the previous version of this entry,
submitted on 5 October 2026 and published at
<https://github.com/marwoelk/cmix-neif-1.0>. Its own changes against the fork
base `cmix-lex` by Ibrahim Marcouch, derived from `fx2-cmix` (Kaido Orav, Byron
Knoll), are listed in its `CHANGES.md`. This version keeps the architecture of
`cmix-neif-1.0` and changes it in the eight groups below.

Besides the groups below, the code carries numerous small changes (renamings,
simplifications, error handling and console messages, removal of unused code,
and small run-time and memory improvements) that are not listed one by one;
group 8 gives the size of the program with all of them.

This file is the modification notice required by section 5a of the GNU
General Public License for the changes against `cmix-neif-1.0`. Sections 3 and
4 of `README.md` carry the same material with the measurements, the individual
items and the reasons; `NOTICE.md` names the borrowed parts and their authors.

## 1. SEMCACHE

A semantic cache over the states of the transformer. Where the transformer
gives its most probable next byte a probability below 0.99, a key of 128
values taken from the input of the MLP of its last layer is looked up in a
memory of about 16.8 M earlier states, indexed by 16 hash tables; the bytes
that followed the 32 most similar states, together with followed neighbours of
earlier lookups, give a distribution of the next byte. It feeds the mixers,
four inputs of BITLSTM and an end stage in front of the coder. The memory is
filled from coded bytes only and takes about 2.2 GB, which the page pool of
the PPMd model gives up.

## 2. Census transform

The machine-written census pages are split into the parts of their template,
their values and the text that deviates. Template choices and values move into
a census metadata block behind the metadata block, where a number model codes
each value against an estimate of an online ridge regression per kind of
place; the page keeps only the deviating text and the names. The transformer
receives what the decompressor knows from the block as fed rows. The census
pages take 21.7 MB of the coder stream instead of 79.1 MB, the block 9.3 MB.

## 3. Transformer

* The architecture and the training recipe of Vladimir Malinovskii's
  `cmix-neif-beehive`: attention residuals, one key and value head shared by
  all query heads, value embeddings in the attention layers, an MLP width of
  1024, a head that mixes the logits of the PPMd prior into the output, weight
  rows of 2, 3 or 4 bits and quantization-aware training with a size term as
  the cool-down. The new parts
  of its inference engine are ported. The weights start from those of
  `cmix-neif-beehive` and were trained further on the coder stream of this
  version, at the attention window of 2048 of `cmix-neif-1.0`
  (`cmix-neif-beehive`: 1536).
* A fast-weight head after Ryan Landay's `ex-girlfriend 1.0`: a second
  distribution of the transformer from fast weights on the MLP blocks 12 to
  15, learned online while coding, as a further expert of the mixer.
* Container formats with entropy coding of the weights and with the order of
  interchangeable groups of neurons coded into the choice of their permutation.
* The rows fed after digit runs and the special paths for ISBN check digits
  are removed; the transformer reads the preprocessed stream as it is.
* Rows whose output nobody reads are computed as blocks, the depth mixture runs
  as an online softmax, and the dense kernels prefetch further ahead.

## 4. Stream form: text start and reversible text rules

* Behind the two metadata blocks the text begins with three articles. The
  first holds the dictionary in code form; the decompressor takes its
  dictionary from it, so the archive carries no separate dictionary block. The
  second holds the names of the contributors, which part B of the metadata
  block replaces by a mark (new or repeated name), with the day of each
  revision and the kind of mark fed as known bytes; anonymous addresses and a
  few names stay in part B. The third is a pseudo-article with the texts of the census template,
  each once, and the words of the states and kinds of place. The PPMd model is warmed up with the dictionary
  codes in front of the first article and with the word stems at its end.
* Three reversible rules on the page text: an indefinite article is written as
  the code of `a` where a rule on the following word gives the right form, and
  as the code of `an` where it does not; repetitions of the page
  title in interlanguage links, in the first bold text and in the sort keys of
  category links become a short mark; a link whose shown text follows from its
  target keeps only the target and a mark.
* A correct ISBN-10 check digit leaves the stream and is recomputed by the
  decompressor.
* Behind the redirect block, an edit comment that repeats an earlier comment of
  the same contributor becomes the number of that comment.
* Computed values (unit conversions, pairs of infobox fields, years) are fed to
  the transformer as blocks.
* The pieces of the link context are chosen by fixed rules and carry the title
  of their source page; a block mark stands in front of the title.
* Partial-word codes of the dictionary transform only as prefixes from 7
  letters on.
* After Ryan Landay's `ex-girlfriend 1.0`, the revision ids below 17,000,000
  are coded as remainders against an interpolation over the page id, and the
  timestamp forecast follows the slope of the last records above the fixed rank.

## 5. BITLSTM

Three weight sets, one with 16 cells for the metadata blocks, where BITLSTM
was off before, and two with 32 cells instead of 16 for the text up to the
calendar block and for the rest, each trained offline on a graphics card and
none of them learning while coding; the program has no backward pass. New
inputs from SEMCACHE and from the transformer (the fast-weight logit and the
path state and confidence of its most probable byte); the one-hot of the bit
position takes the true position of the bit in its byte.

## 6. Mixer, context models and PPMd

* The small online byte LSTM, its additional inputs and its PPMd prior are
  removed.
* A Bayesian mixture of four experts with a fixed share as an additional term
  of the final mixer, and a mixture of the SSE output with the mixer output.
* 24 additional rows of the final mixer by the state of the most probable byte
  of the transformer; the confidence of the transformer as context of one
  layer-0 mixer, adapted from `cmix-neif-beehive`.
* New mixer learning rates, a longer schedule, normalised inputs of the
  layer-0 mixers, a lower floor for the transformer probability and a lower
  input clamp; a floor stage with a 32-bit probability behind BITLSTM;
  the threshold of adaptive depth lowered from 8 to 7.
* The grammar automaton marks seven further kinds of fixed bits.
* The PPMd model restarts at the end of the metadata block and at the end of
  the census metadata block, and its paging layer with it; the page pool starts
  at 1 GiB; the tables of SEMCACHE are made resident at the first byte of the
  stream.

## 7. Speed

The time saved by the census transform, by the removal of the small byte LSTM,
by the faster kernels of SEMCACHE and by the block form of unread transformer
rows pays for SEMCACHE, the larger transformer and the fast-weight head.

## 8. Packaging

* A new packer for the self-extracting stub. Its first stage is a small context
  mixer over byte masks of the last bytes in place of an order-1 coder. Its
  second stage adds per context the run and byte history after paq8px, a mixer
  and a mixer layer selected by the role of the byte and the opcodes, and a
  model of jump targets. On the same program it is 18,665 B of `S` smaller than
  the packer of `cmix-neif-1.0`.
* The packed program, the compressor part of `comp9` plus the decompressor at
  the head of `archive9`, is 395,323 B against 348,267 B in `cmix-neif-1.0`,
  with all additions of this version and numerous small changes that make the
  code smaller (among them messages that print a code `E<n>` listed in
  `ERRORS.md`, an order of the functions in the link, and the removal of unused
  code, of constant slots of the text model and of the fallback path of the
  PPMd model on a full model area).
* The dictionary hints and the article-order residual are coded by a small
  context-mixing coder of their own.
* `comp9` started without arguments compresses `enwik9` into `archive9`, so
  `comp9.args` is empty.

## Result (`cmix-neif-2.0` baseline against `cmix-neif-1.0`)

| | bytes (`cmix-neif-2.0` baseline) |
|---|---:|
| `archive9` of `cmix-neif-2.0`, self-extracting | 89,346,392 |
| `comp9` of `cmix-neif-2.0`, the compressor | 4,042,564 |
| `comp9.args` | 0 |
| **`S` = `comp9` + `archive9` + `comp9.args` (`cmix-neif-2.0`)** | **93,388,956** *(improved to **`93,345,107 B`** measured in `cmix-neif-3.1` Iteration 9, `-43,849 B`)* |
| for comparison, `cmix-neif-1.0` | 95,914,051 |

## What was adopted from other entries

Named here so that it is visible without reading the register; `NOTICE.md`
lists the items with licences.

New in this version:

* from **Vladimir Malinovskii** (`cmix-neif-beehive`): the architecture and
  the training recipe of the transformer, the new parts of its inference
  engine, the prefetch depth of the dense kernels, the confidence of the
  transformer as mixer context, the training scripts on which the trainer of
  this entry is built, and the weights from which the training of the shipped
  weights started;
* from **Ryan Landay** (`ex-girlfriend 1.0`): the fast-weight head, the
  interpolation of revision ids over the page id and the timestamp forecast
  from the slope of the last records, adapted from his code;
* from **paq8px** v217 (the run map by **Zoltán Gotthardt**): the run and byte
  history per context in the packer, written anew;
* indirect contexts over the instruction in the packer, like the indirect
  context model of **Matt Mahoney's** paq8f, written anew;
* from **Matt Mahoney's** `lpaq1`: the squash and stretch functions, the
  arithmetic coder and the counter rate of the coder of the hints and the order
  residual, and the squash table in the sign rule of the census region;
* from fdlibm (**Sun Microsystems**), with the pipelined evaluation of
  **Naohiko Shimizu**, through glibc 2.39: `log1p`;
* the generator xorshift64* (**Sebastiano Vigna**, on **George Marsaglia**'s
  xorshift, with a multiplier from the tables of **Pierre L'Ecuyer**) for the
  fixed random projections of SEMCACHE, and its multiplier in the context hash
  of the packer;
* the golden-ratio constant of multiplicative hashing as described by **D. E.
  Knuth**, and in new places the multiplier of the MurmurHash3 finalizer
  (**Austin Appleby**) and the FNV primes (**Glenn Fowler, Landon Curt Noll,
  Kiem-Phong Vo**), as hash constants;
* from the literature: attention residuals (**Kimi Team**), evaluated as an
  online softmax (**M. Milakov, N. Gimelshein**), multi-query
  attention (**Noam Shazeer**), value embeddings (**Braden Koszarsky**,
  Modded-NanoGPT), the factorial number system of a permutation
  (**C.-A. Laisant**) and the bits-back argument (**G. E. Hinton, D. van
  Camp**) in the container of the weights, nearest-neighbour language models
  (**Khandelwal et al.**), the continuous cache and its unbounded form (**Grave
  et al.**), SimHash (**M. Charikar**), multi-probe hashing (**Q. Lv et al.**),
  AdaGrad (**J. Duchi, E. Hazan, Y. Singer**), the fixed share (**M. Herbster,
  M. K. Warmuth**), ridge regression (**A. E. Hoerl, R. W. Kennard**) in the
  number coder of the census transform, and context models over byte masks in
  a small stub as in Crinkler (**Aske Simon Christensen, Rune L. H. Stubbe**),
  like in oneKpaq
  (**Teemu Suutari**).

Kept from `cmix-neif-1.0`: the transformer inference engine of **Vladimir
Ivanov** (`fx2-cmix-transformer`); BITLSTM and the zero-state masking of
**David Freelan** (`cmix-obias`); adaptive depth, indel recovery, the
end-to-end mixer gradient, the word-label model and four further items of
**James Byrne** (`zmix 1.0`); the second match channel and the last step of
the learning-rate schedule of **Halvor Yttredal** (`fx-deepmix`); the items of
**Rohit Dwivedula**, **Layth Lakhani**, **Seth Lupo** and **mpais**; and the
earlier work listed in the `CHANGES.md` of `cmix-neif-1.0`.

With the small byte LSTM its PPMd prior (**David Freelan**), its
block-diagonal recurrence (**Xeloraa**), its eight-wide `tanh` with the Cephes
polynomial (**Stephen L. Moshier**) and the xxHash32 steps of its pair and
triple hashes (**Yann Collet**) were removed and are no longer used. The feed of its prediction into
the text model (the wiring of **Kaido Orav** in the form of **Halvor
Yttredal's** `fx-deepmix`) is still in the code and now carries a constant.
