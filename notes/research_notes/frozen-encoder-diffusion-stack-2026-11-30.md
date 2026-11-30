---
created_at: 2026-11-30
updated_at: 2026-11-30
tags:
  - research
  - diffusion
  - architecture
issue: 501
parent_map: 499
---

# Frozen encoder, trainable diffusion stack (Option 2): architecture, conditioning, and high-mask collapse mitigation (2026-11-30)

## Recommendation

For **Frozen encoder, trainable diffusion stack** (`enc_mdlm_frozen_top`, Option 2) — the frozen-backbone ablation against **Full fine-tune, pretrained encoder** (`enc_mdlm_full`, Option 1) in map [#499](https://github.com/Rami-Ismael/Battle-Factory-of-Porygon-Pi/issues/499) — build **`FrozenEncoderDiffusionStack`** using **Gated embedding-skip stack, shared AdaLN-Zero, tied head** (`frozen_top_gated_adaln`):

1. **Fuse lossless frozen token embeddings with a multi-layer scalar-mix of the frozen encoder through a condition-driven gate:** $x_0 = \mathrm{LN}_e(e_0) + \sigma(W_g c + b_g) \odot \sum_{\ell=1}^{L+1} \alpha_\ell\,\mathrm{LN}_\ell(h^{(\ell)})$, where $e_0$ is the frozen `ModernBertEmbeddings` output and $h^{(\ell)}$ are the frozen encoder's $L$ layer outputs plus `final_norm`. This bypasses the frozen encoder's severe high-mask collapse (`t >= 0.90`, including **blank candidates**) and visible-token washout (`64%` signal loss at `t = 0.98`) while preserving pretrained contextual features on **partial candidates** (`t <= 0.70`).
2. **Stack $K$ trainable all-global bidirectional ModernBERT blocks with PixArt-style shared zero-initialized Adaptive Layer Normalization (`adaLN-single`) conditioned on continuous masking share $t$ and continuous `ask`:** Full global self-attention (`local_attention = (-1, -1)`, global Rotary Position Embeddings [RoPE] $\theta = 160{,}000$) removes the frozen encoder's 128-token local sliding window across the 598-token team JSON, explicit Fourier `ask` + learned null embedding fixes the frozen encoder's **310x `ask` signal attenuation** on **blank candidates**, and `adaLN-single` (shared conditioning projection + per-layer $6d$ bias table) starts every trainable block at exact identity without the $6Kd^2$ parameter bloat of per-layer AdaLN MLPs.
3. **Keep `decoder.weight` frozen and tied to `tok_embeddings.weight`, training `ModernBertPredictionHead` and `decoder.bias`:** Live probing of `jhu-clsp/ettin-encoder-150m` confirms **100.00%** linear self-retrieval across all **1,354 active Regulation M-B + `[PAD]` tokens** (`2.69%` of the `50,368` vocabulary), with `[PAD]` at rank 0 despite its smaller norm (`0.967` vs. active median `2.846`). Keeping `decoder.weight` tied prevents 12.9M–38.7M unused-vocabulary parameter bloat and preserves parameter fairness against **Full fine-tune, pretrained encoder**.
4. **Depth choice $K$ for a fair ablation (#506):** Use **$K = 4$** on `ettin-encoder-68m` (`11.63M` trainable, `17.0%` of Option 1, `0.60x` training MACs) and `ettin-encoder-150m` (`26.08M` trainable, `17.4%` of Option 1, `0.56x` training MACs), or **$K = 6$** on `ettin-encoder-17m` (`4.07M` trainable, matching `ettin-encoder-17m`'s `3.90M` backbone and the 84-field from-scratch discrete diffusion model `Net84`'s `L = 6`, `4.74M` backbone, at `0.87x` training MACs). Log `mean(sigmoid(enc_gate(c)))` across $t \in \{0.15, 0.30, 0.50, 0.70, 0.90, 1.00\}$ and `softmax(layer_weights)` over training to measure directly where the trainable stack uses vs. bypasses the frozen encoder.

---

## 1. Variant comparison

All variants wrap the same frozen `ModernBertForMaskedLM` backbone (`jhu-clsp/ettin-encoder-{17m, 68m, 150m}`, `vocab_size = 50,368`, `[MASK] = 50284`, `[PAD] = 50283`) under `torch.no_grad()` in `.eval()` mode, use all-global bidirectional attention in the $K$ trainable layers, and plug directly into the 644-token compact JSON **infill template** (`320` fixed scaffold and header tokens, `324` maskable value + `[PAD]` slot tokens) and the Masked Diffusion Language Modeling (MDLM) $1/t$-weighted cross-entropy loop.

| Arm (code ID) | Frozen inputs fed to stack | Conditioning (`t`, `ask`) | Output head | Trainable params: 17M ($K{=}6$) / 68M ($K{=}4$) / 150M ($K{=}4$) | Train / inference MACs vs. Option 1 (150M, $K{=}4$) | Verdict |
|---|---|---|---|---|---|---|
| **Gated embedding-skip stack, shared AdaLN-Zero, tied head** (`frozen_top_gated_adaln`) | Lossless $e_0$ + $c$-gated multi-layer scalar-mix $h_{\text{mix}}$ | Continuous $t$ (auto-inferred if omitted) + Fourier `ask` / null via `adaLN-single` | Trainable `head` + `decoder.bias`, frozen tied `decoder.weight` | `4.07M` / `11.63M` / `26.08M` | `0.56x` / `1.15x` | **Recommended.** Mitigates all four measured $t \to 1$ failure modes at minimal parameter and compute overhead. |
| **Cross-attention stack, visible-only keys, tied head** (`frozen_top_xattn`) | Clean $e_0$ stream + per-layer gated cross-attention into visible-only (`~is_mask`) $h_{\text{mix}}$ | Same `adaLN-single` for $t$ and `ask`, plus $K$ cross-attention gates | Trainable `head` + `decoder.bias`, frozen tied `decoder.weight` | `5.58M` / `15.57M` / `34.93M` | `0.64x` / `1.23x` | **Runner-up.** Cleanly isolates masked encoder states and allows periodic frozen-encoder refresh during sampling, at `+34%` trainable params and `+14%` training MACs. |
| **Final-layer stack, no skip, text-only ask** (`frozen_top_naive`) | Final frozen `last_hidden_state` only | None (text header only) | Trainable `head` + `decoder.bias`, frozen tied `decoder.weight` | `3.46M` / `9.23M` / `20.70M` | `0.56x` / `1.15x` | **Avoid.** Inherits `cos = 0.996` species collapse, `64%` visible-token washout at $t = 0.98$, and `310x` `ask` attenuation at $t = 1.0$. |
| *Sub-ablation:* **Untied vocabulary head, gated embedding-skip stack** (`frozen_top_gated_adaln_untied`) | Same as `frozen_top_gated_adaln` | Same as `frozen_top_gated_adaln` | Untied trainable `decoder.weight` (`50,368 x d`) | `16.97M` / `37.42M` / `64.76M` | `0.65x` / `1.15x` | **Discouraged.** Adds `12.9M–38.7M` parameters (`97.3%` unused in Regulation M-B) despite `100.00%` linear separability with frozen tied weights. |

*MACs are exact per-sequence multiply-accumulate counts at sequence length $L = 644$ (`644` global attention in the $K$ trainable layers; ModernBERT's alternating 1-in-3 global / 2-in-3 window-128 local attention in the $L_{\text{enc}}$ frozen layers; backward counted as `2x` forward for trainable layers and `1x` for the frozen tied `decoder.weight` matmul).*

---

## 2. Primary literature synthesis

1. **Decoupling clean representation from iterative denoising — E2D2** (Arriola, Schiff, Phung, Gokaslan, and Kuleshov, NeurIPS 2025, [arXiv:2510.22852](https://arxiv.org/abs/2510.22852)):
   - Shows that masked diffusion mixes two distinct jobs: building rich representations of visible context tokens and iteratively denoising masked slots. Splitting the model into a deep encoder ($N_{\text{Enc}} = 28$) and a lightweight denoising decoder ($N_{\text{Dec}} \in \{2, 6, 10, 14, \dots\}$) shifts the quality-throughput Pareto frontier outward.
   - Compares two encoder-decoder interfaces: (a) conditioning decoder layers on the encoder's last hidden state via fused self+cross attention (`h_enc || z_dec`), and (b) layer-matched shared key-value (KV) reuse (`h_enc^[j] || KV_dec^[i]`), which works best when initializing from pretrained weights.
   - **Boundary condition for our project:** E2D2's training and inference speedups rely heavily on block diffusion (caching clean prefix blocks), whereas block diffusion is ruled out project-wide (`code/docs/decisions/no-block-diffusion-models.md`) because Regulation M-B team infilling masks arbitrary positions across all six Pokémon. Still, E2D2's asymmetric depth ratio ($K \ll L_{\text{enc}}$) and encoder-decoder decoupling directly motivate **Cross-attention stack, visible-only keys, tied head** (`frozen_top_xattn`) and periodic encoder refresh.
2. **Pretrained Masked Language Models (MLMs) as denoisers — *BERT Is Already a Denoiser*** (Amador Díaz López, Oct 2026, [arXiv:2610.26601](https://arxiv.org/abs/2610.26601)):
   - Evaluates frozen `bert-base-uncased` directly under iterative confidence-order unmasking: token reconstruction falls from `61.0%` at `15%` corruption to `37.5%` at `45%` and `24.4%` at `60%`, and collapses into generic/repetitive predictions when visible context vanishes (`t -> 1`).
   - Shows that pretrained MLM representations supply strong local denoising at low-to-moderate corruption, but task-specific adaptation is required to handle high corruption and conditional task control.
3. **Frozen encoders + trainable diffusion denoisers — RMDM and side-network transfer**:
   - **Representation-based Masked Diffusion Model (RMDM)** (Hu, Huang, Zhou, and Huang, Sep 2026, [arXiv:2609.12382](https://arxiv.org/abs/2609.12382)) pairs a frozen pretrained encoder's continuous representations with a trainable conditioned masked diffusion denoiser to coordinate parallel token reveals across the whole sequence.
   - **Ladder Side-Tuning (LST)** (Sung, Cho, and Bansal, NeurIPS 2022, [arXiv:2206.06522](https://arxiv.org/abs/2206.06522)) demonstrates that freezing a pretrained encoder and feeding multi-layer activations into a trainable side/top network eliminates backpropagation through the heavy backbone (cutting activation memory and backward FLOPs sharply) while outperforming top-layer-only probing.
   - **ELMo scalar-mix** (Peters et al., NAACL 2018, [arXiv:1802.05365](https://arxiv.org/abs/1802.05365)) and **contextual representation geometry** (Ethayarajh, EMNLP 2019, [arXiv:1909.00512](https://arxiv.org/abs/1909.00512)) establish that MLM anisotropy increases in upper layers, so aggregating intermediate layers via learned softmax weights (`softmax(gamma)`) recovers richer, less collapsed features than reading `last_hidden_state` alone.
4. **Conditioning and stable zero-init injection — MDLM, DiT, PixArt-$\alpha$, and Flamingo**:
   - **MDLM** (Sahoo et al., NeurIPS 2024, [arXiv:2406.07524](https://arxiv.org/abs/2406.07524), Table 12) shows that *fully trained* masked diffusion backbones do not need explicit $t$ conditioning (`23.05` vs. `23.21` OpenWebText perplexity) because all layers can read the fraction of `[MASK]` tokens directly. That invariance breaks when the encoder is frozen: the *signal-to-noise ratio of the frozen encoder output itself* changes nonlinearly with $t$, so $t$-conditioned gating is specifically valuable in Option 2.
   - **DiT** (Peebles and Xie, ICCV 2023, [arXiv:2212.09748](https://arxiv.org/abs/2212.09748)) introduces AdaLN-Zero (zero-initialized residual gates so each block starts as an exact identity map). **PixArt-$\alpha$** (Chen et al., ICLR 2024, [arXiv:2310.00426](https://arxiv.org/abs/2310.00426)) introduces **`adaLN-single`** — one shared conditioning MLP predicting 6 global modulation vectors plus a per-layer $6d$ learned bias — avoiding the $6Kd^2$ parameter explosion of per-layer AdaLN MLPs (which at `d = 768` would add `3.54M` parameters per layer, nearly matching an entire ModernBERT layer's `5.02M` weights).
   - **Flamingo** (Alayrac et al., NeurIPS 2022, [arXiv:2204.14198](https://arxiv.org/abs/2204.14198)) uses zero-initialized gated cross-attention (`tanh(alpha)`) to fuse frozen encoder features into a transformer without disrupting pretrained representations at step 0.
5. **Backbone primary sources — ModernBERT, Ettin, and `transformers 4.57.3`**:
   - **ModernBERT** (Warner et al., Dec 2024, [arXiv:2412.13663](https://arxiv.org/abs/2412.13663)) and **Ettin** (Weller et al., Jul 2025, [arXiv:2507.11412](https://arxiv.org/abs/2507.11412)) pretrain with a **30% MLM masking share** (never high-mask diffusion), bias-free GeGLU MLPs, RoPE ($\theta = 160{,}000$), and alternating attention: global attention every 3rd layer (`layer_id % 3 == 0`) and a **128-token local sliding window (`+-64` tokens)** on the other 2/3 of layers.
   - Inspected directly in installed `transformers 4.57.3` (`modeling_modernbert.py`):
     - `ModernBertModel.forward` appends `hidden_states` *before* applying `self.final_norm` (lines 865–885), so `outputs.hidden_states[0]` is `ModernBertEmbeddings` (`norm(tok_embeddings(input_ids))`) and `outputs.last_hidden_state` is `final_norm(hidden_states[-1])`.
     - `ModernBertForMaskedLM` ties `self.decoder.weight` to `self.model.embeddings.tok_embeddings.weight` (`_tied_weights_keys = ["decoder.weight"]`, line 964) and passes `last_hidden_state` through `ModernBertPredictionHead` (`Linear(d, d, bias=False) -> GELU -> LayerNorm(d, bias=False)`) before `self.decoder` (which has a `50,368`-element trainable bias).

---

## 3. Empirical diagnosis of frozen `ModernBertForMaskedLM` collapse on the 644-token JSON infill template

To ground the Option 2 design in exact behavior rather than intuition, we ran a live forward-pass diagnostic on the locally cached `jhu-clsp/ettin-encoder-150m` (`L = 22`, `d = 768`, `H = 12`, `intermediate_size = 1152`) over `code/scripts/masked_diffusion_text.py`'s exact compact JSON **infill template** on `code/data/inplace-example-team.json`:

- **Verified token layout on Ettin's tokenizer:** `644` tokens total for numeric `ask` (`format and rules`: `33`, `ask`: `13`, `team`: `598`) and `642` tokens for `ask = None` (`unknown`, `ask`: `11`). Inside the `598`-token team JSON, `324` tokens are maskable value + `[PAD]` slots (`species = 10`, `item = 6`, `ability = 5`, Stat Alignment `nature = 3`, `moves = 4 x 6`, Stat Points `statPoints = 6 x 1`, i.e., `54` tokens per Pokémon) and `320` tokens are fixed header + JSON scaffold.
- **Per-Pokémon span vs. local attention window:** Each Pokémon's `species` slot begins at token indices `[52, 151, 250, 349, 448, 547]` — a stride of **99 tokens per Pokémon**. Because ModernBERT's local attention window is `+-64` tokens, **two-thirds of the frozen encoder's layers cannot connect a masked slot in Pokémon $i$ to Pokémon $i \pm 1$ or to the `ask` token at position `43`**.

### 3.1 Failure Mode 1: Anisotropy cliff at $t \ge 0.90$ and 6-Pokémon species collapse

Sweeping the linear masking share $t$ over the 324 value tokens (keeping the 320 scaffold + header tokens visible, exact MDLM training/sampling setup) and inspecting `final_norm` hidden states on masked positions:

| Masking share $t$ | Masked tokens | Mean pairwise cos (all `[MASK]`) | Mean cos (6 `species` first tokens) | Mean cos (`team[0].species` 10 tokens) | Centered effective rank (Roy & Vetterli 2007) | Pretrained logit entropy (nats) | Mean top-1 prob | Top-1 tokens (`team[0].species[0:4]`) |
|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `0.00` (clean) | `0` (eval on 324 val) | `0.6061` | — | — | `157.40` | — | — | — |
| `0.15` | `52` | `0.6901` | — | — | `33.01` | `4.474` | `0.336` | `['M', 'aus', 'hold', '-']` |
| `0.30` (MLM train) | `111` | `0.7310` | `0.7786` | `0.8052` | `65.42` | `5.346` | `0.261` | `['W', 'ig', 'ill', 'ever']` |
| `0.50` | `158` | `0.7551` | `0.7717` | `0.7817` | `90.51` | `5.690` | `0.229` | `['M', 'ide', 'hold', '\\_']` |
| `0.70` | `219` | `0.7570` | `0.8086` | `0.7976` | `101.79` | `5.936` | `0.203` | `['W', 'ide', 'hold', ' Sword']` |
| `0.90` | `298` | **`0.9175`** | **`0.9955`** | **`0.9715`** | `97.19` | `7.385` | `0.125` | `['B', ' "', ' "', ' "']` |
| `1.00` (**blank candidate**) | `324` | **`0.9550`** | **`0.9963`** | **`0.9792`** | **`72.28`** | `6.852` | **`0.038`** | `['"', 'ED', ' "', ' "']` |

Between `t = 0.70` and `t = 0.90–1.00`, frozen `ModernBertForMaskedLM` falls off a cliff. On a **blank candidate** (`t = 1.00`), the 6 Pokémon `species` first-token representations collapse to `0.9963` mean cosine similarity — and interior Pokémon pairs (`team[1..4]`) collapse to **`0.9976–0.9994`** (under 2 degrees apart) because their local `+-64`-token JSON neighborhoods are identical.

*(Note: slot symmetry at exact `t = 1.00` is itself benign because training shuffles Pokémon order every batch, so marginal predictions at step 0 should be symmetric across slots. The fatal consequence is what happens immediately after the first few reveals at `t = 0.90–0.99`, measured in §3.3 below.)*

### 3.2 Failure Mode 2: Non-monotonic layer-wise collapse and `final_norm` anisotropy

Layer-by-layer hidden-state profile at `t = 1.00` (**blank candidate**), alongside relative L2 difference between `ask = 0.80` (token 43 = `'80'`) and `ask = 0.20` (token 43 = `'20'`):

| Layer | Attention type | Mean cos (all 324 `[MASK]`) | Mean cos (6 `species`) | Centered effective rank | Rel. L2 diff `ask 0.80 vs 0.20` (all 324 `[MASK]`) | Rel. diff Pokémon 0 | Rel. diff Pokémon 5 |
|---:|---|---:|---:|---:|---:|---:|---:|
| `0` | `emb` | `1.0000` | `1.0000` | — | `0.000000` | `0.000000` | `0.000000` |
| `1` | `global` | `0.9999` | `0.9999` | `7.79` | `0.000035` | `0.000072` | `0.000018` |
| `6` | `local` | `0.9456` | `0.9938` | `47.57` | `0.000693` | `0.001720` | `0.000414` |
| `9` | `local` | **`0.9035`** | **`0.9837`** | `63.26` | `0.001088` | `0.002063` | `0.000849` |
| `15` | `local` | `0.9162` | `0.9873` | `79.67` | `0.002158` | `0.003034` | `0.001904` |
| `18` | `local` | `0.9209` | `0.9923` | **`81.17`** | `0.002677` | `0.003629` | `0.002509` |
| `22` | `global` | `0.9291` | `0.9941` | `72.13` | `0.002795` | `0.003621` | `0.002791` |
| `final` | `final_norm` | **`0.9550`** | **`0.9963`** | **`72.28`** | **`0.002215`** | `0.002854` | `0.002205` |

Two structural findings jump out:
- **Intermediate layers (`L9–L18`) are strictly less collapsed than `final_norm`** (`cos = 0.9035` vs. `0.9550`; centered effective rank `81.17` vs. `72.28`), confirming Ethayarajh (2019) and motivating a learned multi-layer scalar-mix instead of reading only `last_hidden_state`.
- **310x `ask` signal attenuation:** At header token 43 itself (`'80'` vs. `'20'`), the relative L2 difference is `0.9729` at layer 0 and `0.6931` at `final_norm`. By the time it propagates through frozen self-attention to the 324 masked value tokens, it drops to **`0.002215` (`0.22%`)** — a **310x attenuation**. A naive top stack fed only `last_hidden_state` without explicit `ask` conditioning would struggle to learn accurate ask-versus-got control or classifier-free guidance (CFG).

### 3.3 Failure Mode 3: Severe visible-token washout at `t = 0.90–0.98` (first generation passes)

Comparing two distinct teams (the example team vs. its reversed Pokémon order) under the exact same random mask pattern shows how badly the frozen 30%-MLM encoder washes out newly revealed tokens during the critical first passes of generation from a **blank candidate**:

| Masking share $t$ | Cross-team rel. L2 diff on **visible value tokens** at `L0` (frozen `emb`) | Cross-team rel. L2 diff on **visible value tokens** at `final_norm` | Cross-team rel. L2 diff on **masked tokens** at `final_norm` |
|---:|---:|---:|---:|
| `0.15` | `0.6847` | `0.6343` | `0.5551` |
| `0.30` | `0.7382` | `0.5890` | `0.4237` |
| `0.50` | `0.7262` | `0.5451` | `0.4220` |
| `0.70` | `0.6784` | `0.4782` | `0.3774` |
| `0.90` | `0.5683` | `0.4231` | `0.3039` |
| `0.98` (~6 visible tokens) | **`0.8882`** | **`0.3172`** (`-64%` loss!) | **`0.1174`** |

At `t = 0.98` (only ~6 value tokens unmasked — the exact regime of the first 6–20 passes of blank-candidate generation), the 318 `[MASK]` tokens drown out the 6 visible value tokens inside frozen self-attention, stripping **64%** of their distinguishing signal (`0.8882 -> 0.3172`) *even at the visible positions themselves*. Passing a **direct residual skip from frozen token embeddings $e_0$** into the trainable diffusion stack completely restores that `0.8882` token identity signal on every pass, so the trainable global attention layers can immediately condition the remaining 318 masked slots on every newly committed species, item, or move.

### 3.4 Verification of tied frozen `decoder.weight` and `[PAD]` (`id = 50283`)

Because `ModernBertEmbeddings` constructs `nn.Embedding(50368, d, padding_idx=50283)` and ties `decoder.weight` to `tok_embeddings.weight`, we inspected `W_emb` in `jhu-clsp/ettin-encoder-150m` against all **1,354 distinct Regulation M-B value + `[PAD]` tokens** (`2.69%` of the `50,368` vocabulary):

- `W_emb[50283]` (`[PAD]`) is **non-zero** (`||W|| = 0.9668`, vs. active-token median `2.8457`, max `3.4953`; pretrained `decoder.bias[50283] = -1.4574`). No active token has a near-zero embedding.
- Under unit-norm queries `W[i] / ||W[i]|| @ W.T` across the entire `50,368` vocabulary, **100.00%** (`1,354 / 1,354`) of active Regulation M-B + `[PAD]` tokens retrieve themselves as top-1, including **`[PAD]` at rank 0** (max cosine similarity to any other active token is `0.2119`, mean `-0.0103`).
- Therefore, keeping `decoder.weight` **frozen and tied** while training `ModernBertPredictionHead` (initialized from pretrained `head`) and `decoder.bias` (`50,368` scalars, compensating for `[PAD]`'s `-1.4574` pretrained bias and smaller norm) preserves 100% vocabulary expressivity without adding 12.9M–38.7M redundant trainable parameters. *(If Option 2 is run at `17M` where `d = 256`, repeat this 2-second self-retrieval check on `ettin-encoder-17m` in preflight before training.)*

---

## 4. Concrete PyTorch module design: `FrozenEncoderDiffusionStack` (`enc_mdlm_frozen_top`)

### 4.1 Architecture summary

```text
input_ids [B, L] (L=644 numeric ask, L=642 unknown; right-padded in mixed batches)
  │
  ├─► Frozen ModernBertModel (eval(), torch.no_grad(), output_hidden_states=True)
  │     ├── e_0 = hidden_states[0]                       [B, L, d]  (lossless token embeddings)
  │     └── h^(1..L_enc+1) = hidden_states[1:] + [final] [B, L, d]  (contextual encoder layers)
  │
  ├─► Multi-layer normalized scalar-mix (ELMo-style, L_enc+1 scalars + per-layer LN):
  │     h_mix = sum_l softmax(layer_weights)[l] * enc_norms[l](h^(l))
  │
  ├─► Conditioning vector c [B, d]:
  │     t_eff = t if provided else clamp(count(input_ids == MASK) / 324, 0, 1)
  │     c = t_mlp(fourier(t_eff)) + where(isnan(ask), ask_null, ask_mlp(fourier(ask)))
  │
  ├─► Time/ask-gated fusion at stack entry (bypasses t -> 1 collapse):
  │     x = emb_norm(e_0) + sigmoid(enc_gate(c)).unsqueeze(1) * h_mix     # zero-init -> 0.5 start
  │
  ├─► K x GlobalAdaLNBlock (full global bidirectional scaled dot-product attention + RoPE theta=160,000 + GeGLU):
  │     cond6 = adaln_proj(SiLU(c))                       [B, 6, d]  (shared adaLN-single, zero-init)
  │     per-block: (shift_a, scale_a, gate_a, shift_m, scale_m, gate_m) = cond6 + scale_shift_table_k
  │
  └─► out_norm(x) ─► trainable ModernBertPredictionHead (pretrained init)
                  ─► F.linear(h_out, frozen tok_embeddings.weight, trainable decoder_bias)
                  ─► logits [B, L, 50368]
```

### 4.2 Reference PyTorch implementation (verified forward + backward smoke pass)

```python
import copy
import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import ModernBertConfig, ModernBertForMaskedLM
from transformers.models.modernbert.modeling_modernbert import (
    ModernBertMLP,
    ModernBertRotaryEmbedding,
    apply_rotary_pos_emb,
)


class GlobalAdaLNBlock(nn.Module):
    """Global bidirectional ModernBERT block with PixArt-style adaLN-single."""

    def __init__(self, config: ModernBertConfig):
        super().__init__()
        d = config.hidden_size
        self.num_heads = config.num_attention_heads
        self.head_dim = d // self.num_heads
        self.attn_norm = nn.LayerNorm(d, eps=config.norm_eps, elementwise_affine=False)
        self.Wqkv = nn.Linear(d, 3 * d, bias=False)
        self.Wo = nn.Linear(d, d, bias=False)
        self.mlp_norm = nn.LayerNorm(d, eps=config.norm_eps, elementwise_affine=False)
        self.mlp = ModernBertMLP(config)
        # Zero-initialized per-layer modulation bias -> exact identity block at step 0.
        self.scale_shift_table = nn.Parameter(torch.zeros(6, d))

    def forward(
        self,
        x: torch.Tensor,
        cond6: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        attn_mask: torch.Tensor,
    ) -> torch.Tensor:
        bsz, seqlen, dim = x.shape
        shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp = (
            cond6 + self.scale_shift_table.unsqueeze(0)
        ).unbind(dim=1)

        h = self.attn_norm(x) * (1.0 + scale_msa.unsqueeze(1)) + shift_msa.unsqueeze(1)
        qkv = self.Wqkv(h).view(bsz, seqlen, 3, self.num_heads, self.head_dim)
        q, k, v = qkv.transpose(3, 1).unbind(dim=2)
        q, k = apply_rotary_pos_emb(q, k, cos, sin)
        attn_out = F.scaled_dot_product_attention(q, k, v, attn_mask=attn_mask)
        attn_out = attn_out.transpose(1, 2).contiguous().view(bsz, seqlen, dim)
        x = x + gate_msa.unsqueeze(1) * self.Wo(attn_out)

        h2 = self.mlp_norm(x) * (1.0 + scale_mlp.unsqueeze(1)) + shift_mlp.unsqueeze(1)
        x = x + gate_mlp.unsqueeze(1) * self.mlp(h2)
        return x


class FrozenEncoderDiffusionStack(nn.Module):
    """Option 2 (enc_mdlm_frozen_top): frozen ModernBERT encoder + K trainable global diffusion blocks."""

    def __init__(
        self,
        base_mlm: ModernBertForMaskedLM,
        num_top_layers: int = 4,
        nfreq: int = 8,
        mask_token_id: int = 50284,
        num_maskable_slots: int = 324,
    ):
        super().__init__()
        self.config = base_mlm.config
        self.mask_token_id = mask_token_id
        self.num_maskable_slots = num_maskable_slots
        d = self.config.hidden_size

        # 1. Frozen pretrained encoder (strictly eval + no_grad)
        self.encoder = base_mlm.model
        for p in self.encoder.parameters():
            p.requires_grad_(False)
        self.encoder.eval()

        # 2. Normalized multi-layer scalar-mix over frozen layers 1..L plus final_norm
        n_enc_states = self.config.num_hidden_layers + 1
        self.layer_weights = nn.Parameter(torch.zeros(n_enc_states))
        self.enc_norms = nn.ModuleList(
            [nn.LayerNorm(d, eps=self.config.norm_eps, bias=False) for _ in range(n_enc_states)]
        )
        self.emb_norm = nn.LayerNorm(d, eps=self.config.norm_eps, bias=False)

        # 3. Continuous t and ask conditioning (matches Net84.wvec Fourier + null convention)
        self.register_buffer("freqs", (2.0 ** torch.arange(nfreq)) * math.pi, persistent=False)
        cond_in = 2 * nfreq + 1
        self.t_mlp = nn.Sequential(nn.Linear(cond_in, d), nn.SiLU(), nn.Linear(d, d))
        self.ask_mlp = nn.Sequential(nn.Linear(cond_in, d), nn.SiLU(), nn.Linear(d, d))
        self.ask_null = nn.Parameter(torch.zeros(d))

        # 4. Conditioned gate blending frozen contextual mix onto lossless token embeddings
        self.enc_gate = nn.Linear(d, d)
        nn.init.zeros_(self.enc_gate.weight)
        nn.init.zeros_(self.enc_gate.bias)  # sigmoid(0) = 0.5 initial blend

        # 5. Shared adaLN-single projection (zero-init -> identity blocks at step 0)
        self.adaln_proj = nn.Sequential(nn.SiLU(), nn.Linear(d, 6 * d))
        nn.init.zeros_(self.adaln_proj[1].weight)
        nn.init.zeros_(self.adaln_proj[1].bias)

        # 6. K trainable global bidirectional diffusion layers with global RoPE
        global_cfg = ModernBertConfig(**self.config.to_dict())
        global_cfg.rope_theta = self.config.global_rope_theta
        self.rotary_emb = ModernBertRotaryEmbedding(config=global_cfg)
        self.blocks = nn.ModuleList([GlobalAdaLNBlock(self.config) for _ in range(num_top_layers)])
        self.out_norm = nn.LayerNorm(d, eps=self.config.norm_eps, bias=False)

        # 7. Trainable prediction head + bias over frozen tied vocabulary matrix
        self.head = copy.deepcopy(base_mlm.head)
        for p in self.head.parameters():
            p.requires_grad_(True)
        self.decoder_bias = nn.Parameter(base_mlm.decoder.bias.detach().clone())

    def train(self, mode: bool = True):
        super().train(mode)
        self.encoder.eval()
        return self

    def _fourier(self, v: torch.Tensor) -> torch.Tensor:
        z = v.float().view(-1, 1)
        return torch.cat([z, torch.sin(z * self.freqs), torch.cos(z * self.freqs)], dim=1)

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
        t: torch.Tensor | None = None,
        ask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        bsz, seqlen = input_ids.shape
        device = input_ids.device
        if attention_mask is None:
            attention_mask = torch.ones((bsz, seqlen), device=device, dtype=torch.bool)

        with torch.no_grad():
            enc_out = self.encoder(
                input_ids=input_ids,
                attention_mask=attention_mask,
                output_hidden_states=True,
                return_dict=True,
            )
            e0 = enc_out.hidden_states[0]
            enc_layers = list(enc_out.hidden_states[1:]) + [enc_out.last_hidden_state]

        weights = F.softmax(self.layer_weights, dim=0)
        h_mix = sum(w * norm(h) for w, norm, h in zip(weights, self.enc_norms, enc_layers))

        if t is None:
            t = (
                (input_ids == self.mask_token_id).sum(dim=1).float() / float(self.num_maskable_slots)
            ).clamp(0.0, 1.0)
        c_t = self.t_mlp(self._fourier(t)).to(e0.dtype)
        if ask is None:
            c_ask = self.ask_null.to(e0.dtype).unsqueeze(0).expand(bsz, -1)
        else:
            is_null = torch.isnan(ask)
            c_ask_raw = self.ask_mlp(self._fourier(torch.nan_to_num(ask, 0.0))).to(e0.dtype)
            c_ask = torch.where(is_null.view(-1, 1), self.ask_null.to(e0.dtype).unsqueeze(0).expand_as(c_ask_raw), c_ask_raw)
        c = c_t + c_ask

        gate = torch.sigmoid(self.enc_gate(c)).unsqueeze(1)
        x = self.emb_norm(e0) + gate * h_mix

        pos_ids = torch.arange(seqlen, device=device).unsqueeze(0)
        cos, sin = self.rotary_emb(x, position_ids=pos_ids)
        attn_mask_4d = attention_mask[:, None, None, :].to(torch.bool)
        cond6 = self.adaln_proj(c).view(bsz, 6, -1)

        for blk in self.blocks:
            x = blk(x, cond6, cos, sin, attn_mask_4d)

        h_out = self.head(self.out_norm(x))
        return F.linear(h_out, self.encoder.embeddings.tok_embeddings.weight, self.decoder_bias)
```

### 4.3 Plug-in compatibility and implementation safeguards

- **Drop-in MDLM loop compatibility:** When `t` is omitted, `t_eff` is computed directly from the realized mask fraction `(input_ids == 50284).sum(dim=1) / 324.0`, so the exact same sampler loop serves **blank candidates** (`t_eff = 1.00 -> 0.00`), whole-Pokémon Mask Lab infills (`t_eff = 54/324 = 0.167`), and single-field Mask Lab infills (`t_eff = 6/324 = 0.019`).
- **CFG alignment with Option 1:** During training, drop `ask` to `NaN` on the **exact same 15% of rows** whose text header is set to `unknown` (`ask = None`), so conditioned and unconditioned draws stay strictly aligned with Option 1's classifier-free guidance contract.
- **No-grad & checkpointing savings:** Because `self.encoder` runs inside `torch.no_grad()` and stays in `.eval()`, Option 2 stores **zero** activation tensors and **zero** AdamW optimizer states for the frozen encoder (`16.8M / 68.1M / 149.0M` frozen weights). Checkpoints save only the trainable `state_dict` (`~8–52 MB` in bf16) plus the pinned Hugging Face base revision.
- **Smoke verification completed:** Instantiated on `ettin-encoder-17m` (`K = 4`, `batch = 2`, `L = 644`, mixed numeric + `NaN` `ask`), confirming `logits.shape == (2, 644, 50368)`, initial cross-entropy `10.8358` ($\approx \ln 50368 = 10.827$), `frozen_has_grad == False`, and zero trainable parameters missing gradients.

---

## 5. Parameter, compute, and experimental fairness protocol for #506

| Ettin rung | Option 1 (`enc_mdlm_full`) trainable / backbone | Recommended Option 2 depth $K$ | Option 2 (`frozen_top_gated_adaln`) trainable | Trainable share of Option 1 | Train MACs vs. Option 1 | Inference MACs vs. Option 1 |
|---|---:|---:|---:|---:|---:|---:|
| `ettin-encoder-17m` (`L=7, d=256`) | `16.91M` / `3.90M` | `K = 6` (`K = 4` alt.) | `4.07M` (`2.95M`) | `24.1%` (`17.5%`) | `0.87x` (`0.77x`) | `1.29x` (`1.20x`) |
| `ettin-encoder-68m` (`L=19, d=512`) | `68.46M` / `42.36M` | `K = 4` (`K = 6` alt.) | `11.63M` (`16.09M`) | `17.0%` (`23.5%`) | `0.60x` (`0.68x`) | `1.15x` (`1.23x`) |
| `ettin-encoder-150m` (`L=22, d=768`) | `149.66M` / `110.33M` | `K = 4` (`K = 6` alt.) | `26.08M` (`36.11M`) | `17.4%` (`24.1%`) | `0.56x` (`0.64x`) | `1.15x` (`1.22x`) |

1. **Match training data budget first, report compute alongside:** Train Option 2 for the exact same epoch/step schedule, batch size, slot-order shuffling, `+-1/48` label noise, 15% `ask` dropout, exponential moving average (EMA) `0.999`, and cosine learning-rate schedule (`lr_schedule84.py`) on `results/lossdata84_foul_play_ridge_214k.npz` as Option 1, and log wall-clock hours + total training FLOPs + per-pass sampling latency side by side. Note that Option 2 trains faster (`0.56x–0.87x` MACs) and uses much less GPU memory, while sampling costs `+15%–29%` more MACs per pass because the $K$ global layers sit on top of the frozen encoder.
2. **Use `68m` or `150m` (`K = 4`) as the preferred Option 2 ablation host if `17m` succeeds:** At `17M` (`L = 7`), a 6-layer top stack (`4.07M`) is nearly as large as the entire frozen backbone (`3.90M`), blurring the distinction between "frozen encoder + diffusion stack" and "from-scratch transformer on frozen Ettin embeddings." At `68M` (`L = 19`, `K = 4`, `17.0%` trainable) or `150M` (`L = 22`, `K = 4`, `17.4%` trainable), the frozen backbone dominates capacity (`83%`) and tests the frozen-representation hypothesis cleanly.
3. **Required Option 2 diagnostic logs (in addition to `AGENTS.md` per-epoch `rule_shares`):**
   - Log `mean(sigmoid(enc_gate(c)))` evaluated at $t \in \{0.15, 0.30, 0.50, 0.70, 0.90, 1.00\}$ each validation interval. A downward slope as $t \to 1$ directly confirms the model learned to rely on the frozen encoder at low/mid $t$ and bypass frozen collapse via $e_0$ on **blank candidates**; a gate collapsing near `0` across *all* $t$ proves the frozen encoder is not contributing beyond its embeddings.
   - Log `softmax(layer_weights)` per epoch to verify whether the stack favors intermediate layers (`L9–L18`) over `final_norm`.

---

## Sources

- **E2D2:** Arriola, Schiff, Phung, Gokaslan, and Kuleshov (NeurIPS 2025), *Encoder-Decoder Diffusion Language Models for Efficient Training and Inference*, https://arxiv.org/abs/2510.22852, https://github.com/kuleshov-group/e2d2
- **BERT Is Already a Denoiser:** Amador Díaz López (2026), *BERT Is Already a Denoiser: Cheaply Unlocking Iterative Generation in Masked Language Models*, https://arxiv.org/abs/2610.26601
- **RMDM:** Hu, Huang, Zhou, and Huang (2026), *Representation-based Masked Diffusion Model*, https://arxiv.org/abs/2609.12382
- **ModernBERT:** Warner et al. (2024), *Smarter, Better, Faster, Longer: A Modern Bidirectional Encoder for Fast, Memory Efficient, and Long Context Finetuning and Inference*, https://arxiv.org/abs/2412.13663
- **Ettin:** Weller et al. (2025), *Seq vs Seq: An Open Suite of Paired Encoders and Decoders*, https://arxiv.org/abs/2507.11412
- **MDLM:** Sahoo et al. (NeurIPS 2024), *Simple and Effective Masked Diffusion Language Models*, https://arxiv.org/abs/2406.07524
- **MD4:** Shi et al. (NeurIPS 2024), *Simplified and Generalized Masked Diffusion for Discrete Data*, https://arxiv.org/abs/2406.04329
- **DiT (AdaLN-Zero):** Peebles and Xie (ICCV 2023), *Scalable Diffusion Models with Transformers*, https://arxiv.org/abs/2212.09748
- **PixArt-$\alpha$ (`adaLN-single`):** Chen et al. (ICLR 2024), *PixArt-$\alpha$: Fast Training of Diffusion Transformer for Photorealistic Text-to-Image Synthesis*, https://arxiv.org/abs/2310.00426
- **Ladder Side-Tuning (LST):** Sung, Cho, and Bansal (NeurIPS 2022), *LST: Ladder Side-Tuning for Parameter and Memory Efficient Transfer Learning*, https://arxiv.org/abs/2206.06522
- **Flamingo (gated residual/cross-attention):** Alayrac et al. (NeurIPS 2022), *Flamingo: a Visual Language Model for Few-Shot Learning*, https://arxiv.org/abs/2204.14198
- **Contextual anisotropy in upper encoder layers:** Ethayarajh (EMNLP 2019), *How Contextual are Contextualized Word Representations? Comparing the Geometry of BERT, ELMo, and GPT-2*, https://arxiv.org/abs/1909.00512
- **ELMo scalar-mix:** Peters et al. (NAACL 2018), *Deep contextualized word representations*, https://arxiv.org/abs/1802.05365
- **Effective rank:** Roy and Vetterli (EUSIPCO 2007), *The Effective Rank: A Measure of Effective Dimensionality*
- **Local codebase & installed model source:** `code/scripts/masked_diffusion_text.py`, `code/src/diffusion84.py`, `code/data/regmb-vocabulary.json`, `transformers 4.57.3` (`modeling_modernbert.py`), local cached checkpoint `jhu-clsp/ettin-encoder-150m`
