# Pretrained Ettin 17M phase-change intervention: all-global attention, 50/20/30 field-span + whole-Pokémon masking with flat weighting, and Warmup–Stable–Decay (WSD) learning rate

Pre-registered 2026-12-03, before training starts. Run type: **exploratory phase-change intervention** (single seed `0` — directional evidence; if a phase change passes Gate A, follow-up single-factor ablations and larger scales carry the winning recipe into `#505`).

Wayfinder map: [Pretrained Ettin text encoder as a masked diffusion model](https://github.com/Rami-Ismael/Battle-Factory-of-Porygon-Pi/issues/499). Experiment ticket: [Can all-global attention, field-span masking with flat loss weighting, and constant learning rate induce a phase change on pretrained Ettin 17M?](https://github.com/Rami-Ismael/Battle-Factory-of-Porygon-Pi/issues/559). Builds on `#504` (`code/docs/ettin-encoder-diffusion.md`) and `#547` (learning-rate sweep at `5e-4` and `1e-3`).

## Research question

Can removing **three bottlenecks simultaneously** on **Pretrained Ettin 17M** — (1) full global attention on all 7 layers, (2) a `50% / 20% / 30%` semantic-field + whole-Pokémon + token masking mix with flat loss weighting `w(t) = 2.0`, and (3) a Warmup–Stable–Decay (WSD) constant-plateau + branchable `1 − √progress` cooldown learning rate schedule — induce a **developmental phase change** (a joint drop in training and validation loss accompanied by a jump in blank-canvas unconstrained legality past `#504`'s `26.2%` ceiling toward Gate A `≥ 50.0%`)?

## Motivation from `#504` and `#547`

1. **Local knowledge is already solved on 17M; only blank-canvas global coordination fails.** In `#504` Stage 3 Mask Lab (with 5 teammates visible and sorted moves), Pretrained Ettin 17M scored `100.0%` on items, abilities, Stat Alignments, and Stat Points (`≤ 66`), `97.5%` on moves, and `95.4%` infilling 1 whole Pokémon (`0.0%` duplicate anchor item). From a 100% blank canvas (Stage 2, `n = 256`), unconstrained legality plateaued at `22%–26%` from epoch `16` through epoch `80` (`Stat Points over 66`: `41.0%`, `item used more than once`: `33.2%`, `a name Showdown does not know`: `30.5%`).
2. **Cosine decay throttled late progress without overfitting.** From epoch `30` to `80` on `#504`, validation loss drop per unit of integrated learning rate stayed nearly flat (`0.006–0.009` per 10 peak-LR-equivalent epochs) while cosine decay shrank LR from `64%` to `11%` of peak. Raising peak LR on the same cosine schedule (`#547`) gave only a ~2-epoch shift through epoch `16`, not a phase change.
3. **Low-noise `1/t` weighting starved blank-canvas training.** Between epochs `20` and `80` on `#504`, easy low-noise token repair (`t = 0.0625`) dropped `−21.8%` (`0.0785 → 0.0614`), whereas near-blank-canvas prediction (`t = 0.9375`) barely moved `−3.1%` (`1.7033 → 1.6509`).

## External model primary-source and tokenizer audit (`AGENTS.md`)

Inspected live in `~/.local/share/vgc-pilot-runtime/venv-dlm/bin/python` (`Python 3.11.14`, `PyTorch 2.15.0`, `transformers 4.57.3`):

1. **Primary sources and pinned checkpoint.**
   - Checkpoint: `jhu-clsp/ettin-encoder-17m` @ `987607455c61e7a5bbc85f7758e0512ea6d0ae4c` (`16,913,600` total parameters, `3,969,024` non-vocabulary parameters, `L = 7`, `d = 256`, `4` heads, intermediate `384`).
   - Attention & Rotary Position Embedding (RoPE) geometry verified live on `AutoConfig.from_pretrained`: `num_hidden_layers = 7`, default `global_attn_every_n_layers = 3` (`±64` sliding window on layers `[1, 2, 4, 5]`, full global on `[0, 3, 6]`), `local_attention = 128`, **`local_rope_theta = 160000.0 == global_rope_theta = 160000.0`**. Because local and global RoPE base frequencies are identical, overriding `config.global_attn_every_n_layers = 1` and setting `config.layer_types = ['full_attention'] * 7` removes local window masking across all 7 layers without distorting RoPE geometry (verified in `ModernBertAttention.__init__`, where every layer receives `self.local_attention = (-1, -1)` and `rope_theta = 160000.0`).
   - Optimizer and schedule primary sources: ModernBERT (Warner et al., ACL 2025) and Ettin (Weller et al., ICLR 2026) both pretrained with trapezoidal Warmup–Stable–Decay (WSD) using `1 − √progress` decay to `0` (AdamW `beta2 = 0.98` during the stable plateau, `beta2 = 0.99` during cooldown; Hägele et al., NeurIPS 2024; Wen et al., ICLR 2025; Bergsma et al., ICLR 2025).
   - Masking & loss-weighting primary sources: SpanBERT (Joshi et al., TACL 2020), MDLM (Sahoo et al., NeurIPS 2024), GIDD (von Rütte et al., ICML 2025), BD3-LM (Arriola et al., ICLR 2025).
2. **Tokenizer, chat template, and thinking mode.**
   - Base masked language model encoder (`vocab_size = 50,280`, padded embedding rows `50,368`, `[CLS] = 50281`, `[SEP] = 50282`, `[PAD] = 50283`, `[MASK] = 50284`). **No chat template** and **no `<think>` reasoning blocks**.
   - `right_shift = False`, `reference_compile = False`, `attn_implementation = "sdpa"`, explicit 2D `(B, L)` `attention_mask`, `tok_embeddings.padding_idx = None`.
   - Verified token tables on the real Ettin tokenizer: `statPoints` slot width is exactly `1` token (`33` unique single-token IDs for values `0..32` across all 6 stats), and `item` slot width is `6` tokens (`149` unique 6-token rows across all Regulation M-B items).
3. **Small-sample smoke decode verification (local M4 Pro MPS `float32` completed 2026-12-03; Colab CUDA L4 `amp_bf16` runs in supervisor before training launch).**
   - Local MPS `phase-bundle-smoke` (`~/vgc-data/ettin_17m_phase_change/preflight/phase_bundle_smoke_17m.json`, `passed = true`): verified dataset SHA-256 (`91908441...`), `0` held-out overlap (`214,055` train / `3,344` clean val after excluding `1,024` `nats_check` rows), all-global `layer_types = ['full_attention'] * 7` and `attn.local_attention == (-1, -1)` round-tripped cleanly through `load_ettin_ema_checkpoint()`, 2-epoch smoke trunk (`val_unweighted_ce 10.722 → 2.754`, `val_loss 2.577`, `high_t_item_value_ce 9.560 → 6.717`, `high_t_statPoints_value_ce 3.186 → 2.556`, single-pass 64-team constraint-mass probe `0.63s` on MPS `float32`), and branched `wsd_sqrt` cooldown (`adam_beta2 = 0.99`, decaying to `0`).
   - Eye-read audit of 3 raw decoded sequences (`asks = 0.33, 0.53, 0.67`, `guidance = 2.0`, `temperature = 1.0`, `128` passes): intact `644`-token JSON scaffolding, `slot_special = {'cls': 0, 'sep': 0, 'pad': 192, 'mask': 0}` (zero unexpected `[CLS]`/`[SEP]`/`[MASK]` emissions), clean right-aligned `[PAD]` and valid stat integers (`0`) after 16 smoke steps.
   - Note from cooldown smoke: when branching a `wsd_sqrt` cooldown from an EMA checkpoint with fresh AdamW moments (`--init-from-checkpoint`), use a brief `warmup_steps = 100` (~`0.6%` of a 10-epoch cooldown) so AdamW's second moment stabilizes before full `3e-4` updates.

## Arms

Named following `.claude/skills/name-experiments/SKILL.md` (difference first; shared settings in caption).

**Shared by all arms:** Pretrained `jhu-clsp/ettin-encoder-17m@98760745`, seed `0`, `lossdata84_foul_play_ridge_214k.npz` (`sha256: 91908441...`, `214,055` train / `3,344` clean validation rows after excluding all `1,024` shared `nats_check` held-out rows), `644`-token `[PAD]`-padded JSON infill canvas (`324` maskable Byte-Pair Encoding (BPE) slot tokens, fixed-width `n/a` null ask), Pokémon-slot shuffling every training batch, `±1/48` uniform label noise, `15%` ask dropout, global batch `128` (`1,673` steps/epoch), AdamW `wd = 0.01`, `grad_clip = 1.0`, `EMA = 0.999`, `[PAD]` loss weight `1.0`, and table-free confidence-order decoding with Classifier-Free Guidance (CFG, Showdown validator rejection only).

| Reader name | Code ID | Attention | Masking & weighting | Learning-rate schedule | Move shuffling | Purpose |
| --- | --- | --- | --- | --- | --- | --- |
| **Cosine 3e-4 → 3e-5, alternating attention, sorted moves** | `enc_mdlm_full_17m` | `3` global + `4` local `±64` (`n = 3`) | `100%` token, `w(t) = 1 / (t + 1e-6)` | GIDD cosine `3e-4 → 3e-5` (`80` ep, `1,000`-step warmup) | Sorted (pre-`#556`) | Completed `#504` control (`26.2%` Stage 2 legal, `0.2891` best val at ep `79`) |
| **Constant WSD 3e-4, all-global 50/20/30 flat, shuffled moves** | `enc_mdlm_full_17m_phase_bundle` | All `7` global (`n = 1`, `layer_types = ['full_attention']*7`) | `50%` 54-group semantic fields + `20%` 6-group whole Pokémon + `30%` token, `w(t) = 2.0` | WSD constant `3e-4` (`beta2 = 0.98`, `patience = 0`, `80`-ep trunk, `1,000`-step warmup, extensible) | Shuffled (`#556`) | Primary trunk arm testing all 3 bottlenecks simultaneously |
| **Cooled ep50 WSD (1 − √p), all-global 50/20/30 flat, shuffled moves** | `enc_mdlm_full_17m_phase_bundle_cd50` | All `7` global (`n = 1`, `layer_types = ['full_attention']*7`) | `50%` 54-group semantic fields + `20%` 6-group whole Pokémon + `30%` token, `w(t) = 2.0` | WSD `1 − √p` decay `3e-4 → 0` (`10` ep from ep `50`, `100`-step warmup, `beta2 = 0.99`, `patience = 0`) | Shuffled (`#556`) | Branched cooldown from ep `50` trunk checkpoint |
| *(Optional, unrun)* **All-global only, token 1/t, constant WSD 3e-4** | `enc_mdlm_full_17m_allglobal` | All `7` global (`n = 1`) | `100%` token, `w(t) = 1 / (t + 1e-6)` | WSD constant `3e-4` (`beta2 = 0.98`, `patience = 0`) | Shuffled (`#556`) | Optional 1-factor isolation of sliding-window attention (not run after primary arm was refuted) |

*Note on move-slot shuffling confound vs. `#504`:* `#504` trained before move-slot shuffling was added to `EttinFastBatcher._shuffle_rows_84` (Deviation 5 in `code/docs/ettin-encoder-diffusion.md` and `#556`). The `#559` arms train with both Pokémon-slot and move-slot shuffling active (`assert_no_ordering_bias`), which introduces a fourth difference relative to `#504` and directly affects `128`-pass parallel-commit move collisions and unguided BPE move splicing.

## Contract and implementation guardrails

| Guardrail / Component | Locked specification |
| --- | --- |
| **1. All-global attention & eval plumbing** | `apply_attention_config()` sets both `config.global_attn_every_n_layers = 1` and `config.layer_types = ['full_attention'] * config.num_hidden_layers`, asserting `local_rope_theta == global_rope_theta == 160000.0` and verifying every built layer has `attn.local_attention == (-1, -1)`. Checkpoints save `global_attn_every_n_layers` and `layer_types`; `load_ettin_ema_checkpoint()` restores them so Stage 2/3/4/5 evaluation never silently falls back to `±64` local windows. |
| **2. WSD schedules, stopping & checkpoint selection** | `code/src/lr_schedule84.py` adds `wsd_constant` (linear warmup → constant `peak_lr`) and `wsd_sqrt` (`1 − √progress` decay to `min_lr`, defaulting to `0.0`). `ettin_mdlm_train.py` lifts the hardcoded `MAX_EPOCHS = 80` cap, allows `--patience 0` (disabled during the WSD stable trunk), supports `--adam-beta2` (`0.98` trunk, `0.99` cooldown) and `--init-from-checkpoint` for branching cooldowns from any saved trunk checkpoint, keeps `#504`-comparable `val_loss` logged verbatim, and selects best checkpoints via `--best-metric val_unweighted_ce` (matching `w(t) = 1` across the 8 fixed validation strata). Matched-epoch EMA checkpoints save at `(1, 5, 10, 20, 30, 33, 40, 50, 60, 70, 80)` (and every 10 epochs past 80 if extended) so `1 − √progress` cooldowns can branch cleanly at any plateau point. |
| **3. Exact 54-group + 6-group + token 50/20/30 masking mix & flat weighting** | `EttinFastBatcher` precomputes `semantic_group_ids` (`54` groups: `species`, `item`, `ability`, `nature`, `moves[0..3]`, and all 6 `statPoints.*` grouped as 1 block per Pokémon) and `mon_group_ids` (`6` whole-Pokémon groups). Per training row with antithetic `t ~ U(1e-3, 1.0)`: with probability `0.50` sample 54 independent group uniforms `< t`, with probability `0.20` sample 6 independent Pokémon uniforms `< t`, and with probability `0.30` sample 324 independent token uniforms `< t`. Marginal masking rate per token is exactly `t` in all three modes; expected `100%`-blank exposure in whole-Pokémon mode is `1/7 = 14.3%` (`46×` token mode's `1/325 = 0.31%`). Loss weighting uses uniform `w(t) = 2.0` divided by `eligible_count` (`75%` gradient mass on `t ≥ 0.5`). |
| **4. Per-epoch `rule_shares` + two cheap hidden-progress probes (`< 0.5 s/epoch`)** | Every epoch logs all 17 `inplace_prompt_grid.RULES` on `64` fixed-seed blank-canvas teams (`ask = 0.53`, `guidance = 2.0`, `128` passes), `[PAD]` commit-rank diagnostics, and two cheap hidden-progress probes into both the authoritative run JSON and Weights & Biases (`rule_shares/<rule>`, `probe/*`): (a) **Zero-cost `(t_band, field_type)` value-token CE split** from the deterministic 8-stratum validation pass, explicitly tracking `high_t_item_value_ce` and `high_t_statPoints_value_ce` (`t ≥ 0.8125`); (b) **Single-pass constraint-mass probe (`64` fixed deterministically slot-shuffled validation teams):** (i) exact continuous `P(sum ≤ 66)` over all 6 Pokémon per team (`384` Pokémon) with 3 Stat Points visible (`HP, Atk, Def`) and 3 masked (`SpA, SpD, Spe`), computed via 1D discrete convolution over full-vocab softmax probabilities for integers `0..32`; (ii) exact forbidden duplicate-item probability mass and share of valid-item mass on `team[3..5].item` when `team[0..2]` are visible and `team[3..5]` are completely masked. |

## Predictions written before training

1. **Hidden-progress probes move before blank-canvas legality jumps:** Under `50/20/30` span-mix + flat `w(t) = 2.0` + all-global attention + constant `3e-4` WSD, `high_t_item_value_ce` and `high_t_statPoints_value_ce` (`t ≥ 0.8125`) will fall substantially faster than `#504`'s flat `−3.1%` high-`t` drift, and `probe_stat_points_legal_mass` / `probe_dup_item_forbidden_valid_share` will show continuous movement several epochs before whole-team blank-canvas legality moves.
2. **BPE item splicing and `unknown name` drop early:** Whole-field semantic masking (`50%` of training rows) forces multi-token item and move names to be predicted jointly rather than repaired from partial subwords, sharply reducing `a name Showdown does not know` (which stayed `~30.5%` on `#504`).
3. **WSD stable trunk vs. branched cooldown:** During the constant `3e-4` WSD plateau, raw `val_loss` may sit slightly above a cosine curve (the "river valley" effect), while EMA (`0.999`) tracks genuine basin progress and a branched `10`-epoch `1 − √progress` cooldown (`beta2 = 0.99`) from the trunk delivers a sharp final drop in both `val_unweighted_ce` and `illegal_share`.

## Pass / Fail decision rule

- **Pass (phase change induced):** Blank-canvas unconstrained first-try legality breaks clearly above `#504`'s `26.2%` ceiling (`≥ 50.0%` Gate A, or a sharp `≥ +20 pp` jump alongside a joint train + validation loss drop and clear reduction in `Stat Points over 66`, `a name Showdown does not know`, and `item used more than once`). **Next action:** ablate the 3 levers one-by-one and carry the winning recipe into `#505` (`68M` / `150M`).
- **Refuted:** Blank-canvas legality stays flat in the `~20%–35%` band through the stable trunk and branched `1 − √progress` cooldown. **Next action:** `3.97M` non-vocabulary parameters (or the fixed-width `[PAD]` canvas) is the binding ceiling on 17M — proceed directly to `#505` (`68M` / `150M`) and decoding/representation changes.

---

## Results (completed 2026-12-05)

### Verdict: **Refuted** (no developmental phase change on Pretrained Ettin 17M)

Removing all three bottlenecks simultaneously — all-global attention (`7/7` layers), `50/20/30` semantic-field + whole-Pokémon + token masking with flat `w(t) = 2.0`, and constant `3e-4` WSD + branched `10`-epoch `1 − √progress` cooldown — **did not induce a developmental phase transition** on **Pretrained Ettin 17M** (`3.97M` non-vocabulary parameters):

- **Loss and hidden-progress probes crawled smoothly across all 80 trunk epochs** (`val_unweighted_ce` `0.5498` at ep `20` → `0.5267` at ep `80`; `high_t_item_value_ce` `1.6968 → 1.6498`; `high_t_statPoints_value_ce` `1.5804 → 1.5256`; single-pass `P(sum ≤ 66)` `85.3% → 87.7%`).
- **Stage 2 at `128` passes (`n = 256`) failed Gate A** (`≥ 50.0%` unconstrained first-try legality before battle stages): **Cooled ep50 WSD (1 − √p), all-global 50/20/30 flat, shuffled moves** (`enc_mdlm_full_17m_phase_bundle_cd50`) scored **`0.4%` (`1/256`, `gate_a_passed = False`)**, dominated by `96.1%` `same move twice on one Pokémon`. **Move-shuffling confound:** unlike `#504` (`26.2%` at `128` passes, trained with sorted moves), `#559` trained with uniformly shuffled moves (`#556`), making `moves[0..3]` exchangeable so `128`-pass parallel commits (`~2.5` tokens/pass) trigger simultaneous duplicate-move collisions. Because move shuffling is a fourth difference from `#504`, `128`-pass legality and unguided move splicing cannot be attributed to capacity (`3.97M`) alone without `#566`.
- **Switching to `324` passes (`1` token/pass, `n = 32`, `seed = 12345`) separates sampler collisions, CFG mode collapse, and cooldown effects** *(reporting **effective species** = `exp(Shannon entropy)` of species counts across drawn teams, where `6.00` is the mathematical floor for 6-species teams)*:
  1. **Guided CFG (`ask = 0.53, guidance = 2.0`):** `1` token/pass lifts all three arms to **`81.2%–100.0%`** legal (`0.0%` exact train copies) **strictly via severe CFG mode collapse** onto `1–2` top-ask 6-species line-ups (`effective_species = 6.00` on both `#504` ep `79` and `#559` ep `80`; `6.70` on `cd50` ep `10`).
  2. **Unguided (`ask = n/a, guidance = 1.0`):** Removing CFG narrowing exposes the true blank-canvas ceiling:
     - **Cosine 3e-4 → 3e-5, alternating attention, sorted moves** (`enc_mdlm_full_17m`, `#504` ep `79`): **`12.5%` (`4/32`, 95% CI `[5.0%, 28.1%]`)** legal, `effective_species = 4.63` (`12/32` line-ups), collapsing on **`species used more than once = 87.5%` (`28/32`)** and `item used more than once = 9.4%` (`0.0%` unknown moves).
     - **Constant WSD 3e-4, all-global 50/20/30 flat, shuffled moves** (`enc_mdlm_full_17m_phase_bundle`, ep `80`, un-cooled): **`3.1%` (`1/32`, CI `[0.6%, 15.7%]`)** legal, `effective_species = 7.95` (`7/32` line-ups), with severe un-cooled BPE subword splicing (`a name Showdown does not know = 93.8%`: `not a Reg M-B item = 90.6%`, `not a Reg M-B species = 78.1%`, `not a Reg M-B move = 59.4%`), though `species used more than once` fell to `3.1%`.
     - **Cooled ep50 WSD (1 − √p), all-global 50/20/30 flat, shuffled moves** (`enc_mdlm_full_17m_phase_bundle_cd50`, ep `10`, cooled to `0`): **`21.9%` (`7/32`, CI `[11.0%, 38.8%]`)** legal, `effective_species = 8.53` (`15/32` line-ups, `0.0%` copies) — **`0.0%` unknown species, `0.0%` unknown item, `0.0%` duplicate item, `0.0%` Stat Points over `66`**, cutting `species used more than once` from `#504`'s `87.5% → 9.4%`. The sole dominant failure remaining is **`not a Reg M-B move = 75.0%`** (BPE multi-token move splicing under uniformly shuffled moves).

### Deviations from pre-registration

1. **Cooldown branched at epoch `50` instead of epoch `80`:** To inspect basin progress underneath the constant-LR plateau while the 80-epoch trunk finished, `enc_mdlm_full_17m_phase_bundle_cd50` branched from `ep50` (`60` total epochs) with `warmup_steps = 100` (documented from the local smoke audit). No separate cooldown was run from `ep80` after the trunk showed zero phase transition through ep `80`.
2. **Stage 2 Gate A (`n = 256`, `128` passes) ran on the `ep50` cooldown arm only:** The trunk's post-training Stage 2 script hit a CUDA OOM at `--val-batch 32`; after fixing `--val-batch 8` on the supervisor, Stage 2 ran cleanly on `enc_mdlm_full_17m_phase_bundle_cd50` (`0.4%` legal) and the trunk session was terminated to stop compute burn.
3. **Cooldown per-epoch legality used `324` passes instead of pre-registered `128` passes:** After diagnosing `95%–98%` duplicate-move parallel-commit collisions on shuffled moves at `128` passes during the trunk run, `cd50` was launched with `--legality-steps 324` (`1` token/pass). A matched `128`-pass check on `cd50` ep `6` (`0/16 = 0.0%`) and Stage 2 on `cd50` ep `10` (`1/256 = 0.4%`) confirmed the `0%` vs. `79.7%–98.4%` jump between W&B runs was strictly `128` vs. `324` passes.
4. **Post-hoc `324`-step unguided + diversity audits added:** Added `code/scripts/ettin_324step_audit.py` to evaluate all three arms at `324` passes on both guided (`ask = 0.53, g = 2.0`) and unguided (`ask = n/a, g = 1.0`) blank canvases with `effective_species` and `distinct_lineups` once guided CFG mode collapse was observed.

### Authoritative run links, scripts, and artifacts

- **Committed launch & audit scripts:** `code/scripts/colab_supervisor_559.py`, `code/scripts/ettin_324step_audit.py`
- **Colab CUDA L4 preflight:** `~/vgc-data/ettin_17m_phase_change/cuda_preflight_17m_n1.json` (`passed = true`, `bf16_max_diff = 0.2718 < 0.5`, all 7 layers `full_attention`, `attn.local_attention == (-1, -1)`).
- **Constant WSD 3e-4 trunk (`enc_mdlm_full_17m_phase_bundle`):** [W&B run `v85sacmw`](https://forge.coreweave.com/wandb/compress_rl/battle-factory-of-porygon-pi/runs/v85sacmw) | `~/vgc-data/ettin_17m_phase_change/enc_mdlm_full_17m_phase_bundle/enc_mdlm_full_17m_phase_bundle.json`
- **Cooled ep50 WSD (`enc_mdlm_full_17m_phase_bundle_cd50`):** [W&B run `hxg9qq6k`](https://forge.coreweave.com/wandb/compress_rl/battle-factory-of-porygon-pi/runs/hxg9qq6k) | `~/vgc-data/ettin_17m_phase_change/enc_mdlm_full_17m_phase_bundle_cd50/enc_mdlm_full_17m_phase_bundle_cd50.json`
- **Stage 2 (`128` passes, `n = 256`):** `~/vgc-data/ettin_17m_phase_change/eval/stage2_enc_mdlm_full_17m_phase_bundle_cd50.json`
- **Authoritative `324`-step guided + unguided diversity audits (`n = 32`, `seed = 12345`):**
  - `#504` control (`enc_mdlm_full_17m`, ep `79`, `sha256: 057846ee...`): `~/vgc-data/ettin_17m_phase_change/eval/control_504_324step_audit.json`
  - `#559` trunk ep `80` & `cd50` ep `10`: `~/vgc-data/ettin_17m_phase_change/eval/final_324step_audit.json` (plus `n = 64` ep `56` guided audit in `~/vgc-data/ettin_17m_phase_change/eval/ep56_steps324_n64.json`)

### Training curves and rule-breaking logs (`AGENTS.md`)

*Probe note on `dup_item_valid`:* In the single-pass `team[3..5]` blank-item probe, valid Reg M-B item probability mass is only `~2.4%` of the factorised 6-token distribution, so `dup_item_valid = 0.03%–0.06%` reflects low unconditioned valid-item mass rather than solved Item Clause at `128` passes (where sampled duplicates stayed `~33%`).

#### 1. Constant WSD 3e-4, all-global 50/20/30 flat, shuffled moves (`enc_mdlm_full_17m_phase_bundle`, `128`-pass per-epoch legality, `n = 64`, `ask = 0.53`, `g = 2.0`)

| Epoch | `train_loss` | `val_loss` (`1/t`) | `val_unweighted_ce` | `high_t_item_ce` | `high_t_sp_ce` | `P(sum ≤ 66)` | `dup_item_valid` | `illegal_share` (`128`p) | Same move twice | Stat Points > 66 | Dup item | Unknown name |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `0` | `n/a` | `9.5262` | `10.7286` | `12.2618` | `4.6837` | `0.4%` | `0.00%` | `100.0%` | `n/a` | `n/a` | `n/a` | `n/a` |
| `1` | `1.7202` | `0.5192` | `0.7121` | `1.9421` | `1.8585` | `68.3%` | `1.36%` | `100.0%` | `100.0%` | `9.4%` | `67.2%` | `100.0%` |
| `5` | `1.1424` | `0.4122` | `0.5935` | `1.7587` | `1.6764` | `75.2%` | `0.21%` | `100.0%` | `98.4%` | `32.8%` | `51.6%` | `98.4%` |
| `10` | `1.1156` | `0.3878` | `0.5674` | `1.7256` | `1.6207` | `81.2%` | `0.11%` | `98.4%` | `98.4%` | `32.8%` | `29.7%` | `79.7%` |
| `20` | `1.0975` | `0.3726` | `0.5498` | `1.6968` | `1.5804` | `85.3%` | `0.08%` | `100.0%` | `98.4%` | `40.6%` | `34.4%` | `65.6%` |
| `30` | `1.0872` | `0.3658` | `0.5418` | `1.6821` | `1.5622` | `85.2%` | `0.07%` | `100.0%` | `96.9%` | `29.7%` | `34.4%` | `70.3%` |
| `33` | `1.0857` | `0.3645` | `0.5401` | `1.6806` | `1.5589` | `85.9%` | `0.06%` | `100.0%` | `96.9%` | `45.3%` | `29.7%` | `65.6%` |
| `40` | `1.0828` | `0.3621` | `0.5374` | `1.6758` | `1.5516` | `87.3%` | `0.06%` | `100.0%` | `98.4%` | `39.1%` | `26.6%` | `57.8%` |
| `50` | `1.0747` | `0.3588` | `0.5336` | `1.6677` | `1.5439` | `87.7%` | `0.06%` | `100.0%` | `95.3%` | `45.3%` | `31.2%` | `68.8%` |
| `60` | `1.0737` | `0.3564` | `0.5307` | `1.6597` | `1.5357` | `87.2%` | `0.05%` | `100.0%` | `96.9%` | `40.6%` | `29.7%` | `64.1%` |
| `70` | `1.0692` | `0.3547` | `0.5286` | `1.6545` | `1.5325` | `87.9%` | `0.03%` | `100.0%` | `98.4%` | `43.8%` | `40.6%` | `53.1%` |
| `80` | `1.0656` | `0.3531` | `0.5267` | `1.6498` | `1.5256` | `87.7%` | `0.04%` | `98.4%` | `93.8%` | `35.9%` | `32.8%` | `65.6%` |

*(At epoch `0`, all 64 samples failed JSON parsing, so parsed-team rule columns are `n/a` / `null` in the run JSON.)*

#### 2. Cooled ep50 WSD (1 − √p), all-global 50/20/30 flat, shuffled moves (`enc_mdlm_full_17m_phase_bundle_cd50`, `324`-pass per-epoch legality, `n = 64`, `ask = 0.53`, `g = 2.0`, `warmup_steps = 100`, `adam_beta2 = 0.99`, `min_lr = 0.0`)

| Cooldown ep (total ep) | `val_loss` (`1/t`) | `val_unweighted_ce` | `P(sum ≤ 66)` | `dup_item_valid` | `illegal_share` (`324`p) | `legal_share` (`324`p) | Unknown move | Stat Points > 66 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `0` (`50`, 0 cd steps) | `0.3588` | `0.5336` | `87.7%` | `0.06%` | `20.3%` | `79.7%` (`51/64`) | `18.8%` | `3.1%` |
| `1` (`51`) | `0.3601` | `0.5351` | `87.9%` | `0.06%` | `20.3%` | `79.7%` (`51/64`) | `18.8%` | `1.6%` |
| `2` (`52`) | `0.3582` | `0.5329` | `86.8%` | `0.05%` | `20.3%` | `79.7%` (`51/64`) | `18.8%` | `0.0%` |
| `3` (`53`) | `0.3571` | `0.5315` | `87.4%` | `0.06%` | `12.5%` | `87.5%` (`56/64`) | `12.5%` | `0.0%` |
| `4` (`54`) | `0.3563` | `0.5304` | `87.2%` | `0.04%` | `14.1%` | `85.9%` (`55/64`) | `10.9%` | `3.1%` |
| `5` (`55`) | `0.3556` | `0.5296` | `87.3%` | `0.04%` | `7.8%` | `92.2%` (`59/64`) | `7.8%` | `1.6%` |
| `6` (`56`) | `0.3550` | `0.5290` | `86.9%` | `0.04%` | `21.9%` | `78.1%` (`50/64`) | `21.9%` | `0.0%` |
| `7` (`57`) | `0.3546` | `0.5285` | `87.2%` | `0.04%` | `6.2%` | `93.8%` (`60/64`) | `4.7%` | `1.6%` |
| `8` (`58`) | `0.3542` | `0.5280` | `87.5%` | `0.03%` | `6.2%` | `93.8%` (`60/64`) | `4.7%` | `1.6%` |
| `9` (`59`) | `0.3539` | `0.5277` | `87.5%` | `0.03%` | `7.8%` | `92.2%` (`59/64`) | `7.8%` | `0.0%` |
| `10` (`60`) | `0.3537` | `0.5274` | `87.3%` | `0.03%` | `1.6%` | `98.4%` (`63/64`) | `1.6%` | `0.0%` |

#### 3. Apples-to-apples sampler & diversity decomposition (`128` vs. `324` passes × guided vs. unguided)

| Arm (checkpoint) | Decode mode | Legal (`k/n`, 95% CI) | `copied_share` | Distinct line-ups | Effective species | Verdict & dominant rule breaks |
| --- | --- | --- | --- | --- | --- | --- |
| **Cosine 3e-4 → 3e-5, alternating attention, sorted moves** (`#504` ep `79`) | Guided `128`p (`n=256`) | `26.2%` (`67/256`) | `0.0%` | — | — | Misses Gate A (`Stat Points > 66`: `41.0%`, `dup item`: `33.2%`, `unknown`: `30.5%`) |
| **Cosine 3e-4 → 3e-5, alternating attention, sorted moves** (`#504` ep `79`) | Guided `324`p (`n=32`) | `81.2%` (`26/32`, `[64.7%, 91.1%]`) | `0.0%` | `1 / 32` | `6.00` | Collapses diversity to 1 line-up (`unknown move`: `18.8%`) |
| **Cosine 3e-4 → 3e-5, alternating attention, sorted moves** (`#504` ep `79`) | Unguided `324`p (`n=32`) | `12.5%` (`4/32`, `[5.0%, 28.1%]`) | `0.0%` | `12 / 32` | `4.63` | Fails Species Clause (`dup species`: `87.5%`, `dup item`: `9.4%`; `0.0%` unknown) |
| **Constant WSD 3e-4, all-global 50/20/30 flat, shuffled moves** (`#559` ep `80`) | Guided `324`p (`n=32`) | `100.0%` (`32/32`, `[89.3%, 100.0%]`) | `0.0%` | `1 / 32` | `6.00` | Collapses diversity to 1 line-up (zero rule breaks on that 1 line-up) |
| **Constant WSD 3e-4, all-global 50/20/30 flat, shuffled moves** (`#559` ep `80`) | Unguided `324`p (`n=32`) | `3.1%` (`1/32`, `[0.6%, 15.7%]`) | `0.0%` | `7 / 32` | `7.95` | Fails BPE spelling without cooldown (`unknown`: `93.8%` — `item` `90.6%`, `species` `78.1%`, `move` `59.4%`) |
| **Cooled ep50 WSD (1 − √p), all-global 50/20/30 flat, shuffled moves** (`cd50` ep `10`) | Guided `128`p (`n=256`) | `0.4%` (`1/256`, `[0.1%, 2.2%]`) | `0.0%` | — | — | Collides on shuffled moves (`same move twice`: `96.1%`, `unknown`: `64.1%`, `Stat Points > 66`: `37.9%`) |
| **Cooled ep50 WSD (1 − √p), all-global 50/20/30 flat, shuffled moves** (`cd50` ep `10`) | Guided `324`p (`n=32`) | `93.8%` (`30/32`, `[79.9%, 98.3%]`) | `0.0%` | `2 / 32` | `6.70` | Collapses diversity to 2 line-ups (`unknown move`: `6.2%`) |
| **Cooled ep50 WSD (1 − √p), all-global 50/20/30 flat, shuffled moves** (`cd50` ep `10`) | Unguided `324`p (`n=32`) | `21.9%` (`7/32`, `[11.0%, 38.8%]`) | `0.0%` | `15 / 32` | `8.53` | Cuts Species Clause failures (`87.5% → 9.4%`) & eliminates species/item splicing (`0.0%`), but stalls on moves (`unknown move`: `75.0%`, `unlearnable move`: `12.5%`) |

### Key takeaways for `#505` (68M / 150M) and `#566` (BPE on `Net84`)

1. **Pre-registered predictions audit:**
   - **Predictions 1 & 2 (phase change on 17M) — refuted:** High-`t` CE crawled smoothly rather than snapping, and unguided BPE move splicing remained `75.0%` after cooldown.
   - **Prediction 3 ("river valley" loss landscape — where high constant LR bounces off steep walls above the riverbed — and WSD cooldown) — mixed:** Validation loss improved cleanly during the `10`-epoch `1 − √progress` cooldown (`0.5336 → 0.52741`, beating ep `60` trunk `0.53068` and matching the trunk's ep `78` `0.52726` in `60` total epochs), and unguided BPE splicing dropped from `78.1%–90.6%` to `0.0%` on species and items relative to un-cooled ep `80`. However, guided `324`-step legality started at `79.7%` at cooldown ep `0` (before any cooldown step), swung noisily (`78.1%–98.4%`) on `1–2` mode-collapsed line-ups, and unguided legality stayed at `21.9%`.
2. **Eval guardrails proven necessary for all future text diffusion runs:** (a) Always evaluate shuffled-move text diffusion at `1` token/pass (`steps = num_maskable_slots`), since `128`-pass parallel commits cause `96%` duplicate-move collisions regardless of weight quality; (b) always log **unguided (`ask = n/a, g = 1.0`) legality + effective species** beside guided legality, since CFG `guidance = 2.0` can score `81%–100%` legal while collapsing to a single repeated line-up (`effective_species = 6.00`).
3. **Next actions:** Proceed with `#505` (`68M` / `150M` scaling, lifting non-vocab capacity from `3.97M` to `42.6M+`) and `#566` (swapping atomic 6-head → `50,280`-token BPE 1-head with end-only `[EOS]` padding on the `4.90M` `Net84` backbone, with a Stage 1 move-shuffled atomic `Net84` control to separate move shuffling from BPE tokenization).
