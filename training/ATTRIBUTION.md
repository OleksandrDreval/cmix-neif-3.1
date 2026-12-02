# Attribution and licences — `cmix-neif-3.1` (`training/`)

SPDX-License-Identifier: GPL-3.0-only

This `training/` directory is distributed under the same terms as the rest of
`cmix-neif-3.1`, **GPL-3.0-only** (an OSI-approved Open Source and FSF Free
Software licence, without the option of a later version; see `../AUTHORS` and
section 9 of `../README.md`). The full verbatim licence text is in `../LICENSE`
at the top level of the package. Exceptions are the third-party files in
`tf/tree_upstream/src/ds/`, the altered `avx_mathfun.h` routines in
`tf/tree_upstream/cpp_infer/` (`../third_party/README.md`) and the Wikipedia
excerpts in `tf/tree_upstream/prof_input/` (section 5).

The training-side Python in this directory imports and subclasses upstream
code directly, so `training/` is itself a **derivative work** of
fx2-cmix-transformer and, for the transformer of this version, of
cmix-neif-beehive. Where a file in this directory is a fork of a file of
another project, a provenance header or docstring says so.

The descent of the compressor itself, and the authors of its components, are
listed in `NOTICE.md` of the entry and in `training/ATTRIBUTION.md` of
cmix-neif-1.0 (`https://github.com/marwoelk/cmix-neif-1.0`).

---

## 1. The lineage of the training code

| component | author | licence | origin | where in this directory |
|---|---|---|---|---|
| **fx2-cmix-transformer**, the transformer, its trainer, data loader, optimizer, quantization, weight export, container formats v1 and v2 | **Vladimir Ivanov** (GitHub `astOwOlfo`) | GPL-3 | the 2026-07-24 release; public as `github.com/astOwOlfo/fx2-cmix-transformer-v1` (GPL-3.0); details in `training/ATTRIBUTION.md` of cmix-neif-1.0 | `tf/tree_upstream/`, verbatim, 189 files, `LICENSE` and every copyright header untouched |
| **cmix-neif-1.0**, the overlay of the trainer (training form, dump reader and loaders, geometry registry, runner), the coder-side dump, the package build and checks, the export tools and container formats v3 and v4 | Marcus Wölk | GPL-3 | `https://github.com/marwoelk/cmix-neif-1.0`, commit `1c9ea5ed` | `tf/tree_overlay/`, `tf/1_dump/`, `tf/2_package/`, and the base of `tf/3_train/export/export4/` |
| **cmix-neif-beehive**, the architecture of the transformer of this version, its training scripts and recipe, the changes to the export tools for the new tensors and the row encoding `ENC_INT5M`, and the trained weights the training of this version started from | **Vladimir Malinovskii** | GPL-3 | `https://github.com/galqiwi/cmix-neif-beehive`, commit `92c07c0b` (22 October 2026), a derivative of cmix-neif-1.0 | `tf/3_train/tree/` (13 files), `tf/3_train/export/export_v3_ar.py`, `tf/3_train/export/export4/` (`export.sh`, `wpack2_bf16.py`, `weights_compress_v3.py`, `prune_dead_neurons.py`, `convert_container_v4.py`); each file names its source file and its sha256 |

## 2. What is new in this directory, and its sources

| component | author | licence | where | origin and changes |
|---|---|---|---|---|
| the training scripts of the transformer | Vladimir Malinovskii; changes Marcus Wölk | GPL-3 | `tf/3_train/tree/` | from cmix-neif-beehive (section 1). The changes of this version are marked `# 2.0`. Every rank loads the optimizer state, and the ranks compare their parameters at fixed updates; a failure of the data loader is raised (`safe_prefetch.py`, new), and the steps of an epoch are counted against the plan; the sublayers are checkpointed in the quantization-aware and fp32 stages; `os._exit(0)` ends the process |
| the export of the new tensors and the row encoding `ENC_INT5M` | Vladimir Malinovskii; base Marcus Wölk | GPL-3 | `tf/3_train/export/` | from cmix-neif-beehive, which extended the export tools of cmix-neif-1.0; `export.sh` passes the container on when no neuron is dead (marked `# 2.0`) |
| container format v5 | Marcus Wölk | GPL-3 | `tf/3_train/export/export4/convert_container_v5.py`, `weights_compress_v3.py` | new in cmix-neif after 1.0; the range coder and the bit trees are Ivanov's (`pysrc/weights_compress.py`), whose range coder follows the form of the LZMA range coder of Igor Pavlov (Public Domain) |
| container formats NP and NP2 (and `cmix-neif-3.1` **100 % lossless** `.c5` entropy-coding upgrades) | Marcus Wölk (`cmix-neif-2.0`); **Oleksandr Dreval** (`cmix-neif-3.1`, <https://github.com/OleksandrDreval>) | GPL-3.0-only | `tf/3_train/export/np2/tf1_np_codec.cpp`, `np2_container.py` | base encoder in `tf1_np_codec.cpp` transcribed from Ivanov's `pysrc/weights_compress.py`, `np2_container.py` in Python on top of `weights_compress_v3.py`, using the Lehmer code (C.-A. Laisant, 1888) and bits-back argument (G. E. Hinton and D. van Camp, 1993); extended in `cmix-neif-3.1` (Iteration 9) by **Oleksandr Dreval** (`reenc-lossless`) with Sign-Magnitude `ENC_INT4W`, per-`ci` tables, 16-bucket density context (`b` divisor `22528`, `M` prior `168000` with shift-12 factor), split-Dirichlet priors (`dr1=16, dc1=32`, `dr2=16, dc2=256`, `prr=6, pcc=8`, `ps_r=384, ps_c=256`), 4-way lossless `ENC_INT4W` magnitude mixing (`p_tree`, 2D spatial `p_2d` with `kW2d = {0,5,8,6,0,4,6,4}`, Bayesian row-column posterior `p_rc` with `kWrc = {0,5,3,0,8,10,2,5}`, and empirical QAT grid prior `p_grid` with `kWgr = {0,1,0,0,12,6,6,0}`) preserving lossless per-row `gbit` flags (`zr_ctx[kNamenN * 4]`), 4-way `ENC_INT4W` sign mixing `(13*sw + 7*s2 + 2*sr + 10*p_src) >> 5` + deduplicated 3-entry `CopyWarmCN(..., 5)` and `std::memcpy` `f32_warm`, row-$L_2$-energy-bucket (`rb << 1`) `ENC_BF16C` and column-conditioned full 8-bit `ENC_F32HC`, header byte-role `cm_role[8 * 256]`, shrunk `cname[16384]` (`-384 KiB` RAM), inline `last_zrow[1024]`, omission of counter-productive `c3d` (`-304 KiB` RAM) and `cn1`/`cn0` (`-129 KiB` RAM) tables, and bounds hardening `E190`/`E234`/`E235`, shrinking the container to **`3,727,161 B`** (**597/597 tensors 100 % bit-identical** to `2.0`; Iter 4–8 lossy quantization rejected) |
| the run modes on the source of the entry | Marcus Wölk | GPL-3 | `tf/1_dump/trainmodes.patch`, `build_dump_tools.sh` | generated from the development tree of the compressor (the code of cmix-neif and the code it inherits from cmix, fx-cmix and cmix-lex, with their authors as in `../NOTICE.md`) by the generator of the source package |
| conversion of a container back into a training state, lifting of zero rows, the chain driver | Marcus Wölk | GPL-3 | `tf/3_train/container_to_tch.py`, `mlp_lift.py`, `reproduce.sh` | new; `container_to_tch.py` is the inverse of the export of cmix-neif-beehive |
| the prior check | Marcus Wölk | GPL-3 | `tf/2_package/prior0_check.py` | new |
| the GPU trainer of BITLSTM and its tools | Marcus Wölk; the model form after David Freelan (section 3) | GPL-3 | `bitl/tools/` | new: a PyTorch replica of the BITLSTM of the compressor and of its Adam step, stores of the trace, trainers, fine-tuning on rounded weights, rounding, widening, evaluation, the header writer |

### 2.1 Methods the training of this version uses

Cited as the sources of ideas; no code of these publications is copied.

* **Attention residuals** (each sublayer reads a learned softmax mixture of
  earlier outputs in place of the residual sum) after Kimi Team, *Attention
  Residuals*, arXiv 2603.15031 (2026), as implemented by Vladimir Malinovskii in
  cmix-neif-beehive; the fused kernel `fla.ops.attnres` of
  `flash-linear-attention` (MIT).
* **One key and value head, value embeddings, a prior head on the logits, MLP
  width**: options of the model of fx2-cmix-transformer
  (`pysrc/model.py`: `n_key_value_heads`, `value_embedding_pattern`,
  `prior_logit_mixing`, `d_mlp`), whose `writeup.md` names Modded-NanoGPT
  (Keller Jordan and others) as the inspiration of the implementation. One
  key and value head for all query heads is the multi-query attention of Noam
  Shazeer (2019). Value embeddings were introduced by Braden Koszarsky in the
  NanoGPT speedrun of Modded-NanoGPT (record of 4 December 2024), inspired by the
  value residual learning of Zhanchao Zhou et al. (2024).
* **Allocation of the bit width per weight row by Fisher information and a
  term for the coded size in quantization-aware training**: the implementation
  and the levels of 2, 3 and 4 bits of cmix-neif-beehive.
* The Muon optimizer (Keller Jordan and co-authors, 2024) for the weight
  matrices and AdamW for the other parameters, as in cmix-neif-1.0.

## 3. Harvested from a sibling GPL-3 fork

| component | author | licence | origin | where | kind |
|---|---|---|---|---|---|
| **BITLSTM, the LSTM correction model behind the mixer** (name and design from his `bitlstm32`): the model form (in-projection, SiLU, LSTM cell, linear output correcting in logit space) and the approach of training it offline on a trace of a compression run and shipping frozen weights | **David Freelan** | GPL-3 | `https://huggingface.co/dfreelan/cmix-obias`, revision `51488a0c1228dbeab7c1be837fc90ceaed351728` | the model of `bitl/tools/bg_kern.py` (a replica of the C++ model of the compressor) | **idea and form**; the trainers, the stores, the input row of this entry and the recipe are new |

## 4. Runtime dependencies of the trainer

These are **installed, not redistributed**; naming them is sufficient.

| library | version | used for | licence |
|---|---|---|---|
| `torch` | 2.12.1 (CUDA 13.0 build) | model, autograd, distributed training | BSD-3-Clause |
| `numpy` | 2.4.6 | container I/O, stores | BSD-3-Clause |
| `flash-linear-attention` (`fla`) | 0.5.1 | KDA kernels, the fused attention-residual kernel, fused gated RMS norm, causal convolution | MIT |
| `triton` | 3.7.1 | kernels of `fla` | MIT |
| `flash-attn` | 2.8.3 | optional attention path (guarded import) | BSD-3-Clause |
| `pytorch-optimizer`, `jaxtyping`, `tqdm`, `python-dotenv`, `wandb`, `einops`, `safetensors`, `transformers`, `huggingface-hub` | as pinned by the upstream lock file | as in cmix-neif-1.0 | as stated in their package metadata |

**No pre-trained third-party model and no third-party tokenizer is used in
the transformer chain.** The vocabulary is byte-based (208 values derived from
the preprocessing of cmix-neif); nothing is loaded from a model hub. The start
weights of section 5 are the weights of cmix-neif-beehive.

## 5. Data artefacts

| artefact | author | licence | note |
|---|---|---|---|
| the start weights, `weights-poc8m_w2048_p15f_v3bf16_gestrichen_v4.c4` of cmix-neif-beehive (not shipped here, sha256 `141ee13c…`) | Vladimir Malinovskii | GPL-3 | trained from a random initialisation on the training package of cmix-neif-1.0, which was built from `enwik9` alone |
| the transformer weights of `cmix-neif-3.1` (`weights-poc8m_w2048_tf2t3_pruned_v5k_np2.c5`, 3,727,161 B, sha256 `40a782a4…`) | trained by Marcus Wölk (`cmix-neif-2.0`, 3,744,629 B) from the start weights above; losslessly re-encoded (`reenc-lossless`) with 4-way split-Dirichlet probability mixing (`p_tree`, `p_2d`, `p_rc`, `p_grid`), lossless per-row `gbit`, 4-way sign mixing, `rb << 1` `ENC_BF16C`, column-conditioned `ENC_F32HC`, and header byte-role mixing in `cmix-neif-3.1` (Iteration 9) by **Oleksandr Dreval** (<https://github.com/OleksandrDreval>) | GPL-3.0-only | produced from `enwik9` and re-encoded losslessly (`-17,468 B` per copy, `-34,936 B` in `S`, 100 % preserved `npkey` Lehmer prefixes `K = 20,277 B`, `597/597` tensors bit-identical to `cmix-neif-2.0`) |
| the BITLSTM weights (`bitl/record/`, compiled into `src/bit_head_weights.h`) | trained by Marcus Wölk (`cmix-neif-2.0`); packed **100 % bit-exactly** into `kBlobW[24669]` (`(e_code << 4) | s` with 90 exception exponents) + 1,377-byte 4th-mantissa-bit table `kSlot1M4[1377]` (`26,046 B` total `.rodata`, `-23,112 B` / `-47.0 %`, `0` mismatches vs `2.0`) in `src/bit_head_weights.h` by **Oleksandr Dreval** (`cmix-neif-3.1`) | GPL-3.0-only | produced by the pipeline documented here from a trace of a compression run of `enwik9` |
| `tf/tree_upstream/prof_input/`, the PGO training text of upstream | **Wikipedia contributors** | **GFDL / CC-BY-SA, not GPL** | an excerpt of `enwik9`, inherited from upstream. The modification notice of `cmix-neif-3.1` does not extend to it |

## 6. Obligations under GPL-3, and how this package meets them

1. **One copyleft chain (`GPL-3.0-only`, OSI-approved & Free Software).**
   fx2-cmix-transformer, cmix-neif-1.0, cmix-neif-beehive, cmix-neif-2.0 and
   **`cmix-neif-3.1`** are GPL-3, and so is every file of this directory outside
   the exceptions named at the top.
2. **All upstream copyright and licence notices are left unchanged.** The
   upstream training tree is redistributed in `tf/tree_upstream/`, verbatim,
   with its own `LICENSE`; not one of its 189 files was edited. The files of
   cmix-neif sit beside it in `tf/tree_overlay/`, never merged into it.
3. **Modification notice** (GPL-3 section 5a): the files taken from
   cmix-neif-beehive name their source file and mark the `2.0` changes with
   `# 2.0`; `README.md` section 10 lists the changes against the training of
   cmix-neif-1.0, and `tf/3_train/export/np2/tf1_np_codec.cpp`, `../CHANGES.md`,
   and `../AUTHORS` document the November 2026 `cmix-neif-3.1` modifications by
   **Oleksandr Dreval**.
4. **No copyright claim is made over inherited code.** Copyright (C) 2026
   **Oleksandr Dreval** (<https://github.com/OleksandrDreval>) covers the
   November 2026 `cmix-neif-3.1` modifications only; Copyright (C) 2026 Marcus
   Wölk (Marcus Woelk) covers the October 2026 `cmix-neif-1.0` / `cmix-neif-2.0`
   modifications.

## 7. Open points

1. **The files of fx2-cmix-transformer name no author.** The attribution to
   Vladimir Ivanov rests on the Hutter Prize page, the LTCB entry and the GitHub
   account `astOwOlfo` that publishes the source (`training/ATTRIBUTION.md` of
   cmix-neif-1.0, section 7).
2. **The new files of cmix-neif-beehive carry no copyright header of their
   own.** Its repository, release tag and submission name Vladimir Malinovskii
   as the author; the provenance headers here name him.
3. **The Python packages the training uses are not shipped;** their licences
   are as stated in their package metadata.
