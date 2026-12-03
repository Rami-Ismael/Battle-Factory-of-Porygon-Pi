# EDM2 Primary-Source Audit for Pokémon Diffusion Models (`#539`)

Primary-source audit of **Analyzing and Improving the Training Dynamics of Diffusion Models (EDM2)** (Tero Karras, Miika Aittala, Jaakko Lehtinen, Janne Hellsten, Timo Aila, Samuli Laine; CVPR 2024 oral, [arXiv:2312.02696](https://arxiv.org/abs/2312.02696)) verified directly against `NVlabs/edm2@4bf8162f601bcc09472ce8a32dd0cbe8889dc8fc` and cross-referenced against our two local masked diffusion trainers:

- **84-field from-scratch discrete diffusion (`Net84`):** `code/src/diffusion84.py` (`5.54M` total / `4.74M` backbone params, `66,960` steps over 80 epochs on `Matched-214k`, `batch = 256`) and `code/src/lr_schedule84.py`.
- **Pretrained Ettin 17M text-encoder masked diffusion (`ModernBertForMaskedLM`):** `code/scripts/ettin_mdlm_train.py` (`16.91M` total / `3.97M` non-vocab params, `133,840` steps over 80 epochs on `Matched-214k`, `global_batch = 128`).

Parent map: [EDM2 training dynamics and post-hoc EMA for Pokémon diffusion models](https://github.com/Rami-Ismael/Battle-Factory-of-Porygon-Pi/issues/538).

---

## Summary Mapping Table

| EDM2 Pillar | Primary Source (`NVlabs/edm2@4bf8162f`) | Exact Formula / Behavior | `Net84` (`diffusion84.py`) | `Pretrained Ettin 17M` (`ettin_mdlm_train.py`) |
| --- | --- | --- | --- | --- |
| **1. Training-dynamics diagnostics** | Paper §2–3; `training_loop.py` | Track per-layer activation RMS, weight RMS, effective update-to-weight ratio $\|\Delta w\|_2 / \|w\|_2$, and per-noise-level gradient/loss variance. | Measure across layers (`emb`, 6 `TransformerEncoderLayer` blocks, `head`, `stat_head`) and 8 `t` strata (`t ∈ [1e-3, 1]`). | Measure across `tok_embeddings`, 7 ModernBERT blocks, `head`/`decoder`, and the 8 existing deterministic `t` strata. |
| **2. Post-hoc power-function EMA** | `training/phema.py:19-124`, `reconstruct_phema.py:78-202` (Eqs. 108, 121, 123, 126, 127, 151; Algs. 2–3) | Track `PowerFunctionEMA(stds=[0.050, 0.100])` with $\beta(s) = (1 - 1/s)^{\gamma + 1}$; synthesize any target $\sigma_{\text{rel}} \in (0, 0.289)$ via `solve_posthoc_coefficients`. Save raw weights (`No EMA`) separately. | `+44.3 MB` GPU RAM; `~444 MB` disk for 20 snapshot times × 2 tracks in fp16 (`11.1 MB`/snapshot). | `+135 MB` GPU RAM; `~1.08–1.35 GB` disk for 16–20 snapshot times × 2 tracks in fp16 (`33.8 MB`/snapshot). Strictly non-invasive to `#504`. |
| **3a. Inverse square-root LR** | `training/training_loop.py:47-53`, `train_edm2.py:26-37` | $\text{lr}(s) = \text{ref\_lr} / \sqrt{\max(s / s_{\text{ref}}, 1)} \cdot \min(s / s_{\text{ramp}}, 1)$; EDM2 sets $s_{\text{ref}} \approx 6.7\%$ of horizon. | Horizon-free replacement for `gidd_cosine`; start with `ref_lr = 5e-4` (standard norm) or `~5e-3–1e-2` (with MPConv), `s_ramp = 1,000`, `s_ref ∈ [4,500, 10,000]`. | Pretrained-safe; keep `ref_lr = 3e-4`, `s_ramp = 1,000`, `s_ref ≈ 9,000–15,000` (if graduated after `#504`). |
| **3b. Learned per-`t` uncertainty loss** | `networks_edm2.py:292-293, 313-315`, `training_loop.py:28-41` (Eqs. 14–16, 21) | `u(t) = MPConv(128, 1)(MPFourier(128)(c_noise))`; $\mathcal{L}_{\text{unc}} = \ell(x, t) / e^{u(t)} + u(t)$ (`128` params). | Wrap per-example `elbo_terms` (`diffusion84.py:277`) with `c_noise = log(t)/4`; keep `val_loss` and `nats_check` on raw `elbo_terms`. | Wrap per-example `ettin_mdlm_loss` (`ettin_mdlm_train.py:278`) with `u(t)`; keep deterministic val loss raw. |
| **4. MP layers + forced weight norm** | `networks_edm2.py:20-183` (Eqs. 47, 66, 75, 81, 88, 103; Fig. 21) | `normalize` (unit RMS), `MPConv` (forced unit-norm weight copy each step, `gain / sqrt(fan_in)`, **no weight decay** `wd = 0`), `mp_silu`, `mp_sum(t=0.3)`, QKV head-norm attention. | **Applies to `Net84` only.** Requires learnable `out_gain` (+ bias) on discrete output heads and learnable QK attention logit scale so discrete probabilities/attention are not capped. | **Out of scope** (breaks pretrained ModernBERT weights). |

---

## 1. Training-Dynamics Diagnostics (EDM2 §2–3)

EDM2 diagnoses why standard ADM U-Net training degrades before modifying any layer:

- **Activation magnitude drift:** Per-layer output RMS $\text{RMS}(h_\ell) = \sqrt{\frac{1}{N}\|h_\ell\|_2^2}$ drifts across depth and across training steps.
- **Weight magnitude growth:** Under Adam/AdamW, weights grow monotonically over training, which shrinks the effective angular step size (the effective learning rate decays silently as $\|w\|_2$ grows).
- **Effective update-to-weight ratio:** Measuring $\|\Delta w_\ell\|_2 / \|w_\ell\|_2$ per layer across epochs directly shows whether different blocks (embeddings, attention QKV/proj, FFN, output heads) are adapting at mismatched speeds.
- **Noise-level (`t`) loss and gradient imbalance:** Across our stratified antithetic masking rates $t \in [10^{-3}, 1]$ (`diffusion84.py:283-284`, `ettin_mdlm_train.py:278-322`), weighting by $1/t$ creates up to $1000\times$ variation in per-example loss scale. Measuring gradient norm / loss variance across the 8 deterministic `t` strata (`t ∈ {0.0625, 0.1875, ..., 0.9375}`) tells us whether small-`t` spikes destabilize updates before we add learned uncertainty weighting.

---

## 2. Post-Hoc Power-Function EMA (`training/phema.py` & `reconstruct_phema.py`)

### Exact equations (`NVlabs/edm2@4bf8162f`, `training/phema.py`)

1. **Relative standard deviation $\sigma_{\text{rel}} \leftrightarrow$ exponent $\gamma$** (`phema.py:19-33`, Eqs. 123 & 126, Algorithm 2):
   $$\sigma_{\text{rel}} = \sqrt{\frac{\gamma + 1}{(\gamma + 2)^2 (\gamma + 3)}} \iff \gamma = \max \operatorname{Re}\!\left(\text{roots}\!\left[\gamma^3 + 7\gamma^2 + (16 - \sigma_{\text{rel}}^{-2})\gamma + (12 - \sigma_{\text{rel}}^{-2})\right]\right)$$
   - Domain: $0 < \sigma_{\text{rel}} < \sqrt{1/12} \approx 0.2887$ (`reconstruct_phema.py:200` enforces `0.000 < v < 0.289`).
   - Reference values: $\sigma_{\text{rel}} = 0.050 \implies \gamma \approx 16.97$; $\sigma_{\text{rel}} = 0.100 \implies \gamma \approx 6.94$.
2. **Per-step decay $\beta$** (`phema.py:68-70`, Eq. 127):
   $$\beta(t_{\text{next}}) = \left(1 - \frac{t_\Delta}{t_{\text{next}}}\right)^{\gamma + 1}$$
   With constant batch size, $t_\Delta / t_{\text{next}} = 1 / s$ at 1-indexed optimizer step $s$:
   - At $s = 1$, $\beta = 0 \implies \theta^{\text{EMA}}_1 = \theta_1$ automatically (zero warm-up bias and no separate warm-up hack needed).
   - Update (`phema.py:104-108`): `p_ema.lerp_(p_net, 1 - beta)`.
   - Tracked pair (`phema.py:92`): `stds = [0.050, 0.100]` (two shadow copies).
3. **Post-hoc synthesis** (`phema.py:54-62, 76-85`, Eq. 151 & Algorithm 3):
   - Inner product between two power-function profiles $(t_a, \gamma_a)$ and $(t_b, \gamma_b)$:
     $$\langle p_a, p_b \rangle = \frac{(\gamma_a + 1)(\gamma_b + 1)\,(t_a / t_b)^{\,\mathbb{I}[t_a < t_b]\gamma_b - \mathbb{I}[t_a \ge t_b]\gamma_a}}{(\gamma_a + \gamma_b + 1)\max(t_a, t_b)}$$
   - Given $M$ saved snapshots $(t_i, \sigma_i)_{i=1}^M$ (with $0 < t_i \le t_{\text{out}}$), build the $M \times M$ Gram matrix $A_{ij} = \langle p_i, p_j \rangle$ and target inner-product vector $B_{ik} = \langle p_i, p_{\text{out},k} \rangle$, solve $A X = B$ (`np.linalg.solve(A, B)`), normalize columns $X \leftarrow X / \sum_i X_{ik}$, and linearly blend parameter tensors in `float32`: $\theta_{\text{out},k} = \sum_{i=1}^M X_{ik}\,\theta_i$ (`reconstruct_phema.py:125-145`).

### Handling **No EMA (raw weights)** and **Current fixed `0.999` EMA**

- Because $\sigma_{\text{rel}} = 0$ is a point mass at $t_{\text{out}}$ (outside `(0, 0.289)`), **No EMA (raw weights)** cannot be solved through `solve_posthoc_coefficients`; save raw `net.state_dict()` directly alongside the power-function snapshots (e.g., at periodic epochs + final epoch + best fixed-`0.999`-EMA epoch).
- Compare our current hardcoded `ema = 0.999`: on `Net84` Matched-214k (`66,960` steps), an exponential decay of `0.999` has std $= 1 / (1 - 0.999) = 1,000$ steps $\implies \sigma_{\text{rel}} \approx 1000 / 66960 \approx 0.015$. On `Ettin 17M` (`133,840` steps), `0.999` corresponds to $\sigma_{\text{rel}} \approx 0.0075$ — **much shorter than EDM2's typical optimal range ($\sigma_{\text{rel}} \in [0.03, 0.15]$)**! Sweeping `out_std` over `[0.005, 0.010, 0.015, 0.025, 0.050, 0.075, 0.100, 0.150, 0.200]` plus raw (`No EMA`) and existing fixed `0.999` covers the full spectrum cleanly.

### Memory, disk, and non-invasiveness budget

| Model | Params | 1 fp16 snapshot | 2 shadow fp32 tracks (GPU RAM) | 20 snapshot times × 2 tracks (fp16 disk) | + 10 raw fp16 snapshots |
| --- | ---: | ---: | ---: | ---: | ---: |
| `Net84` (`diffusion84.py`) | `5.54M` | `11.1 MB` | `44.3 MB` | `444 MB` | `+111 MB` (`~555 MB` total) |
| `Pretrained Ettin 17M` (`ettin_mdlm_train.py`) | `16.91M` | `33.8 MB` | `135.3 MB` | `1.35 GB` | `+338 MB` (`~1.69 GB` total) |

- **Snapshot cadence:** Saving every 4 epochs (`epochs 4, 8, ..., 80` → 20 snapshot times, 40 power-function snapshots) keeps `Ettin 17M` under `1.7 GB` on Google Drive and `Net84` under `0.6 GB`. (Or every 5 epochs = 16 snapshot times = `1.08 GB` for Ettin.)
- **Zero-impact guarantee for `#504`:** Run `PowerFunctionEMA.update(step, 1)` strictly under `torch.no_grad()` after `optimizer.step()` and existing `update_ema(...)`; never touch `model` parameters/gradients, `optimizer`, or any `torch`/`numpy` RNG state. Snapshot saving copies to CPU in `no_grad()` without mutating `model` or `ema_model`. Unit-test bit-for-bit equality of `model`, `ema_model` (`0.999`), and `val_loss` with the logger enabled vs. disabled.

---

## 3. Horizon-Free Inverse Square-Root LR & Learned Per-`t` Uncertainty Loss

### 3a. Inverse square-root LR (`training/training_loop.py:47-53`, `train_edm2.py:26-37`)

```python
lr = ref_lr
if ref_batches > 0:
    lr /= np.sqrt(max(step / ref_batches, 1.0))
if rampup_steps > 0:
    lr *= min(step / rampup_steps, 1.0)
```

- EDM2 presets (`train_edm2.py:26-37`) set `ref_batches = 70_000` for `1,048,576`-batch img512 runs and `35_000` for `524,288`-batch img64 runs—both `~6.7%` of total steps (`decay ≈ 0.067 × total_steps`), decaying the LR by `~3.87×` by the end of training without ever needing to know `total_steps` upfront.
- Mapping to our step counts (`warmup_steps = 1_000` matching `lr_schedule84.py:14`):
  - **`Net84` Matched-214k (`66,960` steps):** `ref_batches ≈ 4,500` (`6.7%`, ends at `0.26 × ref_lr`) or `10,000` (`15%`, ends at `0.39 × ref_lr`). With standard LayerNorm/AdamW, `ref_lr = 5e-4`; with forced weight normalization (`MPConv`), EDM2 uses a much larger `ref_lr` (`~5e-3–1e-2`) because unit-norm weights do not grow.
  - **`Pretrained Ettin 17M` (`133,840` steps):** `ref_batches ≈ 9,000` (`6.7%`), `ref_lr = 3e-4`.
- **Implementation:** Cleanly adds `"inv_sqrt"` as a third schedule in `code/src/lr_schedule84.py` (shared by both `diffusion84.py` and `ettin_mdlm_train.py`).

### 3b. Learned per-`t` uncertainty loss weighting (`networks_edm2.py:292-293, 313-315`, `training_loop.py:28-41`)

- EDM2 attaches a 128-channel Fourier + linear head predicting log-variance $u(\sigma)$:
  ```python
  logvar = self.logvar_linear(self.logvar_fourier(c_noise))  # [B, 1], 128 params
  loss = (weight / logvar.exp()) * sq_err + logvar           # Eq. 21
  ```
- **Adaptation to discrete masked diffusion (`diffusion84.py:277`, `ettin_mdlm_train.py:322`):**
  - Input feature: `c_noise = torch.log(t.clamp(min=1e-3)) / 4.0` (smooth across both small `t ~ 1e-3` and large `t ~ 1`).
  - Per-example weighted objective: given per-example raw ELBO loss $\ell_{\text{ELBO}}(x, t) \ge 0$, optimize:
    $$\mathcal{L}_{\text{unc}}(x, t) = \frac{\ell_{\text{ELBO}}(x, t)}{\exp(u(t))} + u(t)$$
    Initialize `logvar_linear` with zero gain/weights so $u(t) = 0 \implies \exp(u(t)) = 1$ at step 0 (exact baseline equivalence at init).
  - **Evaluation integrity rule:** `val_loss` (`diffusion84.py:298`), `nats_check`, and `ettin_mdlm_train.py`'s deterministic fixed-`t` validation loss MUST ALWAYS report the raw unweighted $\ell_{\text{ELBO}}(x, t)$ (never $\mathcal{L}_{\text{unc}}$), so early stopping and cross-arm comparisons stay strictly apples-to-apples. Log learned $u(t)$ across the 8 `t` strata to inspect which masking rates the network downweights/upweights.

---

## 4. Magnitude-Preserving (MP) Layers + Forced Weight Normalization for `Net84`

### Exact primitives (`NVlabs/edm2@4bf8162f`, `training/networks_edm2.py`)

| Primitive | Source lines | Formula |
| --- | --- | --- |
| `normalize(x, dim, eps=1e-4)` | `L20-25` | $x / \left(\epsilon + \sqrt{\frac{\text{numel}(\text{norm})}{\text{numel}(x)}}\,\|x\|_2\right)$ (unit RMS norm along `dim`) |
| `MPConv(in, out, kernel=[])` | `L91-108` | Train step: `self.weight.copy_(normalize(w))` (forced weight norm, Eq. 66); forward: `w = normalize(w) * (gain / sqrt(fan_in))`; **no bias** |
| `mp_silu(x)` | `L49-50` | `F.silu(x) / 0.596` (Eq. 81; unit output RMS on $\mathcal{N}(0, 1)$ input) |
| `mp_sum(a, b, t=0.3)` | `L55-56` | `a.lerp(b, t) / sqrt((1 - t)**2 + t**2)` (Eq. 88) |
| `mp_cat(a, b, dim, t=0.5)` | `L61-67` | Scaled concatenation preserving unit RMS (Eq. 103) |
| `MPFourier(C)` | `L73-84` | `cos(x * freqs + phases) * sqrt(2)` (Eq. 75; frozen random freqs/phases) |
| Attention QKV norm | `L172-178` | `q, k, v = normalize(qkv, dim=head_dim).unbind(3)` before scaled dot-product attention, `MPConv` out-proj, `mp_sum(x, y, t=0.3)` |
| Output gain | `L210, L268` | Learnable scalar `out_gain` initialized to `0` (`self.out_conv(x, gain=self.out_gain)`) |

### Translating EDM2 U-Net blocks to `Net84`'s 6-layer Transformer (`diffusion84.py:91-180`)

Replacing `nn.TransformerEncoderLayer` (`L127-129`) with an EDM2 `MPTransformerBlock` requires four specific adaptations for discrete categorical logits:

1. **Embeddings & conditioning (`L111-126, 157-164`):**
   - Replace `tproj` and `wproj` with `MPFourier` + `MPConv` (preserving `wnull` for CFG ask dropout).
   - Keep `emb[k]`, `stat_emb`, and `pos` unit-RMS normalized (forced row normalization each step or `normalize(h, dim=-1)` on entry to block 0), combining field embedding, position, ask, and `t` via `mp_sum`.
2. **Self-attention logit scale (critical difference from U-Net):**
   - EDM2's `Block` (`L174-175`) normalizes `q`, `k`, and `v` per head (`d_h = 256 / 8 = 32`), which keeps dot products $q \cdot k / \sqrt{d_h}$ near $O(1)$. In discrete Pokémon slot-binding (`#474` / `slot_binding_circuit84.py`), sharp cross-field attention (linking a Pokémon's species to its moves/ability/Mega Stone) may need sharper logits than $O(1)$. Either test pure EDM2 QKV norm vs. QKV norm with a learnable per-head scalar temperature `attn_scale` (initialized to `1.0`, matching nGPT/cosine attention).
3. **FFN & residuals:**
   - Replace `Linear -> GELU -> Linear` with `MPConv(d, 4d) -> mp_silu -> dropout -> MPConv(4d, d)`, combined with the residual stream via `mp_sum(x, y, t=res_balance)` (`res_balance = 0.3`, `attn_balance = 0.3`). Drop `LayerNorm` inside blocks (activation norm is preserved by `mp_sum` + `MPConv` + `normalize`).
4. **Discrete output heads (`L112, 114, 177-180`) — MUST have learnable gain & bias:**
   - Pure unit-norm `MPConv` outputs have RMS $\approx 1$, which caps softmax sharpness and prevents assigning near-zero probability to illegal moves/items/abilities in table-free cross-entropy!
   - Give each output head (`head[k]` and `stat_head`) a learnable scalar `out_gain` (initialized to `1.0` rather than EDM2's `0.0` so initial logits don't start totally flat, or `0.0` matching uniform start) plus a learnable bias vector `b_k` (for class frequency priors).
5. **Optimizer & LR when `MPConv` is enabled (`training_loop.py:64`, `train_edm2.py:26-37`):**
   - Set **`weight_decay = 0.0`** on all `MPConv` parameters (using plain `Adam`, `betas = (0.9, 0.98)` or `(0.9, 0.99)`).
   - Re-tune `ref_lr` upward: because `MPConv` forces unit weight norm (`||w||_RMS = 1`), the effective step size differs from standard AdamW (`5e-4`); run a quick 5-minute LR probe (`1e-3, 3e-3, 1e-2`) before locking the pre-registered `Net84` MP arm in `#542`.
