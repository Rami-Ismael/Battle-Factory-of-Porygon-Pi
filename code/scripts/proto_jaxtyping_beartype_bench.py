"""PROTOTYPE (throwaway, #666): Measure jaxtyping + beartype runtime cost on Ettin 17M training and sampling.

Compares three execution modes on the exact same Pretrained Ettin 17M model (`jhu-clsp/ettin-encoder-17m`,
all-global attention, 644-token layout, 324 maskable slots, real 214k dataset rows):

  1. `checks_off`            -- baseline (identical to Option 2 pytest-only during training/sampling runs)
  2. `explicit_jaxtyped`     -- Option 1: `@jaxtyped(typechecker=beartype)` on hot-path tensor functions
                                (excluding inner `torch.compile` kernels, which crash under Dynamo)
  3. `import_hook`           -- Option 3: `jaxtyping.install_import_hook(..., 'beartype.beartype')` across
                                `ettin_mdlm_data`, `ettin_mdlm_checkpoint`, `ettin_mdlm_precision`,
                                `ettin_mdlm_objective`, and `ettin_mdlm_sample` (wrapping every function)

Also runs:
  - Isolated per-call `beartype + jaxtyping` microbenchmark (microseconds/call on real tensor shapes)
  - Exact count of `@jaxtyped` invocations per training step and per 324-pass sampling batch
  - `torch.compile` compatibility probe with `install_import_hook` and inner `@jaxtyped` helpers
  - Verification that shape/dtype mismatches actually raise `TypeCheckError` (not silently degraded to `Any`)

Usage (laptop MPS or CPU):
    ~/.local/share/vgc-pilot-runtime/venv/bin/python code/scripts/proto_jaxtyping_beartype_bench.py --device mps
    ~/.local/share/vgc-pilot-runtime/venv/bin/python code/scripts/proto_jaxtyping_beartype_bench.py --device cpu

Usage (Modal NVIDIA L4 CUDA):
    modal run code/scripts/proto_jaxtyping_beartype_bench.py
"""
import argparse
import copy
import json
import shutil
import statistics
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

CODE_DIR = Path(__file__).resolve().parents[1]
REMOTE_CODE = '/root/repo/code'
HOME = Path.home()
RESULTS = HOME / 'Documents/code/vgc-team-generator-pilot/results'
TABLE_LOCAL = RESULTS / 'lossdata84_foul_play_ridge_214k.npz'
REMOTE_TABLE = '/opt/vgc/lossdata84_foul_play_ridge_214k.npz'
LOCAL_OUT_DIR = HOME / 'vgc-data/proto_jaxtyping_beartype_666'

HF_VOLUME_NAME = 'vgc-hf-cache'
HF_CACHE = '/hf-cache'
GPU = 'L4'
PRICE_PER_HOUR_USD = 0.80

SCRIPT_FILES: tuple[str, ...] = (
    'ettin_mdlm_data.py',
    'ettin_mdlm_checkpoint.py',
    'ettin_mdlm_objective.py',
    'ettin_mdlm_precision.py',
    'ettin_mdlm_sample.py',
    'masked_diffusion_text.py',
    'masked_diffusion_sampler.py',
    'masked_diffusion_memory_bench.py',
    'mask_paste.py',
    'inplace_prompt_grid.py',
    'proto_jaxtyping_beartype_bench.py',
)
SRC_FILES: tuple[str, ...] = (
    'phase_timer.py',
    'team_codec.py',
    'checkpoints.py',
)
DATA_FILES: tuple[str, ...] = (
    'regmb-vocabulary.json',
    'pokedex.json',
    'masked-lora-excluded-teams.json',
    'inplace-example-team.json',
)
PACKAGES: tuple[str, ...] = (
    'torch==2.7.1',
    'numpy==2.2.6',
    'transformers==5.27.0',
    'tokenizers>=0.23.1,<0.24.0',
    'pydantic>=2.0',
    'jaxtyping==0.3.11',
    'beartype==0.23.1',
)

# ---------------------------------------------------------------------------
# Realistic jaxtyping signatures applied to hot-path Ettin tensor functions
# ---------------------------------------------------------------------------

def _apply_hotpath_jaxtyping_annotations(
    mode: str,
    *,
    compiled: bool,
    eobj: Any,
    eckpt: Any,
    esample: Any,
) -> tuple[int, dict[str, int]]:
    """Attach genuine jaxtyping shape+dtype annotations to hot-path Ettin tensor functions.

    In `explicit_jaxtyped`, wraps those functions with `@jaxtyped(typechecker=beartype)` plus a call counter.
    In `import_hook`, modules were already AST-rewritten by `install_import_hook`; we still attach the
    same jaxtyping annotations and re-wrap with `@jaxtyped(typechecker=beartype)` so shape checks run on
    every tensor signature in addition to the hook's wrapping of every non-tensor function in the modules.
    Returns `(n_annotated_functions, call_counts_dict)`.
    """
    import torch
    from beartype import beartype
    from jaxtyping import Bool, Float, Int64, jaxtyped

    Tensor = torch.Tensor
    counts: dict[str, int] = {}

    def _annotate_and_wrap(
        owner: Any,
        attr: str,
        ann: dict[str, Any],
        *,
        wrap: bool,
    ) -> None:
        fn = getattr(owner, attr)
        raw = getattr(fn, '__wrapped__', fn)
        # Merge updated jaxtyping annotations on top of existing ones.
        new_ann = dict(getattr(raw, '__annotations__', {}))
        new_ann.update(ann)
        raw.__annotations__ = new_ann
        # Also remove string annotations so jaxtyping evaluates real objects cleanly.
        key = f'{owner.__name__}.{attr}'
        counts[key] = 0
        if wrap:
            checked = jaxtyped(typechecker=beartype)(raw)

            def _counted(*args: Any, __fn=checked, __key=key, **kwargs: Any) -> Any:
                counts[__key] += 1
                return __fn(*args, **kwargs)

            _counted.__name__ = raw.__name__
            _counted.__qualname__ = raw.__qualname__
            _counted.__wrapped__ = raw
            setattr(owner, attr, _counted)

    wrap = mode in ('explicit_jaxtyped', 'import_hook')

    # --- ettin_mdlm_objective.py (training hot path) ---
    obj_specs: list[tuple[Any, str, dict[str, Any]]] = [
        (eobj, 'antithetic_t', {
            'return': Float[Tensor, 'b'],
        }),
        (eobj, '_sample_mixed_u_mask', {
            'semantic_group_ids': Int64[Tensor, 'l'],
            'mon_group_ids': Int64[Tensor, 'l'],
            'return': Float[Tensor, 'b l'],
        }),
        (eobj, '_row_loss_weights', {
            't': Float[Tensor, 'b'],
            'return': Float[Tensor, 'b'],
        }),
        (eobj, '_nonzero_masked_tokens', {
            'masked_mask': Bool[Tensor, 'b l'],
        }),
        (eobj, '_all_slot_masked_tokens', {
            'masked_mask': Bool[Tensor, 'b l'],
            'slot_idx': Int64[Tensor, 's'],
        }),
        (eobj, '_prepare_masked_step_tensors', {
            't_values': Float[Tensor, 'b'] | None,
            'u_mask': Float[Tensor, 'b l'] | None,
            'slot_idx': Int64[Tensor, 's'] | None,
        }),
        (eobj, '_chunk_lm_head_ce_step', {
            'h_c': Float[Tensor, 'c d'],
            'labels_c': Int64[Tensor, ' c'],
            'weights_c': Float[Tensor, ' c'],
            'denom': Float[Tensor, ''],
            'return': tuple[Float[Tensor, ' c'], Float[Tensor, '']],
        }),
        (eobj, '_chunked_head_forward_and_local_backward', {
            'h_masked': Float[Tensor, 'n d'],
            'labels_m': Int64[Tensor, ' n'],
            'weights_m': Float[Tensor, ' n'],
            'denom': Float[Tensor, ''],
            'return': tuple[Float[Tensor, ''], Float[Tensor, ' n'], Float[Tensor, 'n d']],
        }),
        (eobj, '_chunked_lm_head_ce', {
            'h_masked': Float[Tensor, 'n d'],
            'labels_m': Int64[Tensor, ' n'],
            'weights_m': Float[Tensor, ' n'],
            'denom': Float[Tensor, ''],
            'return': tuple[Float[Tensor, ''], Float[Tensor, ' n']],
        }),
        (eobj, '_bucket_stratum_tensors', {
            'row_idx': Int64[Tensor, 'n'],
            't': Float[Tensor, 'b'],
            'ce_acc': Float[Tensor, 'n'],
            'is_pad': Bool[Tensor, 'n'],
            'valid': Bool[Tensor, 'n'] | None,
            'return': tuple[Float[Tensor, 's 2'], Int64[Tensor, 's 2']],
        }),
        (eobj, '_bucket_t_band_field_tensors', {
            'row_idx': Int64[Tensor, 'n'],
            'col_idx': Int64[Tensor, 'n'],
            't': Float[Tensor, 'b'],
            'ce_acc': Float[Tensor, 'n'],
            'is_pad': Bool[Tensor, 'n'],
            'field_type_ids': Int64[Tensor, 'l'],
            'valid': Bool[Tensor, 'n'] | None,
            'return': tuple[Float[Tensor, '3 f'], Int64[Tensor, '3 f']],
        }),
        (eobj, '_build_device_loss_output', {
            'loss': Float[Tensor, ''],
            'token_ce': Float[Tensor, 'n'],
            'weighted_nll': Float[Tensor, 'n'],
            't': Float[Tensor, 'b'],
            'eligible_count_t': Int64[Tensor, ''],
            'masked_count_t': Int64[Tensor, ''],
            'field_type_ids': Int64[Tensor, 'l'] | None,
        }),
        (eobj, '_compute_mdlm_loss_device', {
            't_values': Float[Tensor, 'b'] | None,
            'u_mask': Float[Tensor, 'b l'] | None,
            'field_type_ids': Int64[Tensor, 'l'] | None,
            'slot_idx': Int64[Tensor, 's'] | None,
        }),
    ]

    # --- ettin_mdlm_checkpoint.py (backbone & slot logits boundaries) ---
    ckpt_specs: list[tuple[Any, str, dict[str, Any]]] = [
        (eckpt, 'backbone_hidden', {
            'input_ids': Int64[Tensor, 'b l'],
            'attention_mask': Int64[Tensor, 'b l'] | None,
            'return': Float[Tensor, 'b l d'],
        }),
        (eckpt, 'sparse_slot_logits', {
            'input_ids': Int64[Tensor, 'b l'],
            'attention_mask': Int64[Tensor, 'b l'],
            'return': Float[Tensor, '... v'],
        }),
    ]
    # Only wrap inner `block_mask_logit` when eager; under torch.compile it is called inside
    # `_compiled_chunk_head_ce_impl` and crashes TorchDynamo with a spurious TypeCheckError.
    if not compiled:
        ckpt_specs.append((eckpt, 'block_mask_logit', {
            'logits': Float[Tensor, '... v'],
            'return': Float[Tensor, '... v'],
        }))

    # --- ettin_mdlm_sample.py (324-step decoding hot path) ---
    sample_specs: list[tuple[Any, str, dict[str, Any]]] = [
        (esample, 'score_positions_from_probs', {
            'probs': Float[Tensor, 'b s v'],
            'drawn_tokens': Int64[Tensor, 'b s'] | None,
            'return': Float[Tensor, 'b s'],
        }),
        (esample, 'apply_cfg_and_forbid_mask', {
            'logits_cond': Float[Tensor, 'b s v'],
            'logits_uncond': Float[Tensor, 'b s v'] | None,
            'return': Float[Tensor, 'b s v'],
        }),
        (esample, '_forbid_mask_raw_scores', {
            'logits_cond': Float[Tensor, 'b s v'],
            'return': Float[Tensor, 'b s v'],
        }),
        (esample, '_select_hidden_positions', {
            'tensor': Float[Tensor, 'b l d'],
            'positions': Int64[Tensor, 's'] | Int64[Tensor, 'b s'],
            'return': Float[Tensor, 'b s d'],
        }),
        (esample, '_finalize_branch_scores', {
            'logits_cond': Float[Tensor, 'b s v'],
            'logits_uncond': Float[Tensor, 'b s v'] | None,
            'return': tuple[
                Float[Tensor, 'b s v'],
                Float[Tensor, 'b s v'] | None,
                Float[Tensor, 'b s v'] | None,
            ],
        }),
        (esample, '_step_branch_log_probs', {
            'x_cond': Int64[Tensor, 'b l'],
            'x_uncond': Int64[Tensor, 'b l'] | None,
            'positions': Int64[Tensor, 's'] | Int64[Tensor, 'b s'],
            'attn_mask': Int64[Tensor, 'b2 l'] | None,
            'return': tuple[
                Float[Tensor, 'b s v'],
                Float[Tensor, 'b s v'] | None,
                Float[Tensor, 'b s v'] | None,
            ],
        }),
        (esample, '_stateless_uniform_for_slots', {
            'row_seeds_t': Int64[Tensor, 'b 1'],
            'slot_ids': Int64[Tensor, 'b s'] | Int64[Tensor, '1 s'],
            'return': Float[Tensor, 'b s'],
        }),
        (esample, '_sample_from_probs', {
            'probs': Float[Tensor, '... v'],
            'u': Float[Tensor, '...'],
            'return': Int64[Tensor, '...'],
        }),
        (esample, '_draw_tokens_and_conf', {
            'scores': Float[Tensor, 'b s v'],
            'row_seeds_t': Int64[Tensor, 'b 1'] | None,
            'slot_ids': Int64[Tensor, 'b s'] | Int64[Tensor, '1 s'],
            'return': tuple[
                Int64[Tensor, 'b s'],
                Float[Tensor, 'b s'] | None,
                Float[Tensor, 'b s v'] | None,
            ],
        }),
        (esample, '_compute_step_scores', {
            'guided': Float[Tensor, 'b s v'],
            'x0': Int64[Tensor, 'b s'],
            'guided_conf': Float[Tensor, 'b s'] | None,
            'probs_t1': Float[Tensor, 'b s v'] | None,
            'lp_c': Float[Tensor, 'b s v'] | None,
            'lp_u': Float[Tensor, 'b s v'] | None,
            'return': Float[Tensor, 'b s'],
        }),
        (esample, '_remove_chosen_from_masked_local', {
            'masked_local': Int64[Tensor, 'b rem'],
            'chosen_eval': Int64[Tensor, 'b k'],
            'return': Int64[Tensor, 'b next_rem'] | None,
        }),
        (esample, '_select_confidence_topk', {
            'x0': Int64[Tensor, 'b e'],
            'conf': Float[Tensor, 'b e'],
            'still_masked_eval': Bool[Tensor, 'b e'] | None,
            'still_masked': Bool[Tensor, 'b s'],
            'rem_per_row': Int64[Tensor, 'b'],
            'eval_local': Int64[Tensor, 'b e'] | None,
            'masked_local': Int64[Tensor, 'b e'] | None,
        }),
        (esample, '_commit_step_tokens', {
            'x_cond': Int64[Tensor, 'b l'],
            'x_uncond': Int64[Tensor, 'b l'] | None,
            'slot_idx': Int64[Tensor, 's'],
            'current': Int64[Tensor, 'b s'],
            'still_masked': Bool[Tensor, 'b s'],
            'rem_per_row': Int64[Tensor, 'b'],
            'commit_rank': Int64[Tensor, 'b s'],
            'commit_step': Int64[Tensor, 'b s'],
            'committed_per_row': Int64[Tensor, 'b'],
            'chosen': Int64[Tensor, 'b k'],
            'picked': Int64[Tensor, 'b k'],
            'valid_pick': Bool[Tensor, 'b k'],
        }),
        (esample, '_sample_random_step', {
            'x_cond': Int64[Tensor, 'b l'],
            'x_uncond': Int64[Tensor, 'b l'] | None,
            'slot_idx': Int64[Tensor, 's'],
            'still_masked': Bool[Tensor, 'b s'],
            'rem_per_row': Int64[Tensor, 'b'],
            'rand_order': Int64[Tensor, 'b s'],
        }),
        (esample, '_sample_confidence_step', {
            'x_cond': Int64[Tensor, 'b l'],
            'x_uncond': Int64[Tensor, 'b l'] | None,
            'slot_idx': Int64[Tensor, 's'],
            'all_local_ids': Int64[Tensor, '1 s'],
            'current': Int64[Tensor, 'b s'],
            'still_masked': Bool[Tensor, 'b s'],
            'rem_per_row': Int64[Tensor, 'b'],
            'commit_rank': Int64[Tensor, 'b s'],
            'commit_step': Int64[Tensor, 'b s'],
            'committed_per_row': Int64[Tensor, 'b'],
        }),
    ]

    all_specs = obj_specs + ckpt_specs + sample_specs
    for owner, attr, ann in all_specs:
        _annotate_and_wrap(owner, attr, ann, wrap=wrap)

    # Also wrap _MaskedTokens.gather (method on BaseModel).
    gather_raw = getattr(eobj._MaskedTokens.gather, '__wrapped__', eobj._MaskedTokens.gather)
    gather_raw.__annotations__ = {
        'hidden': Float[Tensor, 'b l d'],
        'return': Float[Tensor, 'n d'],
    }
    key = '_MaskedTokens.gather'
    counts[key] = 0
    if wrap:
        checked_gather = jaxtyped(typechecker=beartype)(gather_raw)

        def _counted_gather(self: Any, hidden: Any, __fn=checked_gather, __key=key) -> Any:
            counts[__key] += 1
            return __fn(self, hidden)

        eobj._MaskedTokens.gather = _counted_gather

    return len(all_specs) + 1, counts


def _prepare_hook_sandbox(code_dir: Path) -> tempfile.TemporaryDirectory[str]:
    """Create a temp copy of `code/` with `@runtime_checkable` on Protocols so `install_import_hook` can import."""
    td = tempfile.TemporaryDirectory(prefix='proto_jaxtyping_')
    tmp_code = Path(td.name) / 'code'
    shutil.copytree(code_dir / 'scripts', tmp_code / 'scripts')
    shutil.copytree(code_dir / 'src', tmp_code / 'src')
    shutil.copytree(code_dir / 'data', tmp_code / 'data')

    # Add @runtime_checkable to the two Protocols that crash beartype on import_hook.
    ckpt_p = tmp_code / 'scripts' / 'ettin_mdlm_checkpoint.py'
    ckpt_txt = ckpt_p.read_text()
    ckpt_txt = ckpt_txt.replace(
        'from typing import Any, Protocol',
        'from typing import Any, Protocol, runtime_checkable',
    ).replace(
        'class HubModelAdapter(Protocol):',
        '@runtime_checkable\nclass HubModelAdapter(Protocol):',
    )
    ckpt_p.write_text(ckpt_txt)

    pt_p = tmp_code / 'src' / 'phase_timer.py'
    pt_txt = pt_p.read_text()
    pt_txt = pt_txt.replace(
        'from typing import Protocol',
        'from typing import Protocol, runtime_checkable',
    ).replace(
        'class PhaseTimer(Protocol):',
        '@runtime_checkable\nclass PhaseTimer(Protocol):',
    ).replace(
        'class TotalsPhaseTimer(PhaseTimer, Protocol):',
        '@runtime_checkable\nclass TotalsPhaseTimer(PhaseTimer, Protocol):',
    )
    pt_p.write_text(pt_txt)
    return td


def _sync(device: Any) -> None:
    import torch

    if device.type == 'cuda':
        torch.cuda.synchronize(device)
    elif device.type == 'mps':
        torch.mps.synchronize()


def _microbench_beartype(device: Any, n_iters: int = 5000) -> dict[str, Any]:
    """Measure pure Python overhead per call of `@jaxtyped(typechecker=beartype)` on realistic Ettin tensor shapes."""
    import torch
    from beartype import beartype
    from jaxtyping import Float, Int64, jaxtyped

    def plain_fn(
        x: Float[torch.Tensor, 'b s v'],
        y: Float[torch.Tensor, 'b s v'] | None,  # noqa: ARG001
        idx: Int64[torch.Tensor, 'b s'],
    ) -> tuple[Float[torch.Tensor, 'b s v'], Int64[torch.Tensor, 'b s']]:
        return x, idx

    checked_fn = jaxtyped(typechecker=beartype)(plain_fn)

    # Small zero-cost dummy tensors on target device (checks inspect .shape/.dtype only, never tensor data).
    x = torch.empty((64, 324, 256), device=device, dtype=torch.float32)
    y = torch.empty((64, 324, 256), device=device, dtype=torch.float32)
    idx = torch.empty((64, 324), device=device, dtype=torch.int64)

    # Verify real jaxtyping shape check is active (not silently degraded to Any).
    from jaxtyping import TypeCheckError
    try:
        checked_fn(torch.empty((64, 324), device=device), y, idx)
        raise RuntimeError('_microbench_beartype: jaxtyping did NOT reject rank-2 tensor!')
    except TypeCheckError:
        pass

    for _ in range(50):
        plain_fn(x, y, idx)
        checked_fn(x, y, idx)

    t0 = time.perf_counter()
    for _ in range(n_iters):
        plain_fn(x, y, idx)
    plain_us = (time.perf_counter() - t0) * 1e6 / n_iters

    t0 = time.perf_counter()
    for _ in range(n_iters):
        checked_fn(x, y, idx)
    checked_us = (time.perf_counter() - t0) * 1e6 / n_iters

    return {
        'n_iters': n_iters,
        'plain_us_per_call': round(plain_us, 3),
        'jaxtyped_beartype_us_per_call': round(checked_us, 3),
        'overhead_us_per_call': round(checked_us - plain_us, 3),
    }


def _probe_torch_compile_failure(device: Any) -> dict[str, Any]:
    """Empirically test `torch.compile` when a function or inner helper is wrapped by `@jaxtyped(typechecker=beartype)`."""
    import torch
    from beartype import beartype
    from jaxtyping import Float, TypeCheckError, jaxtyped

    backend = 'inductor' if device.type == 'cuda' else 'eager'

    @jaxtyped(typechecker=beartype)
    def inner_checked(x: Float[torch.Tensor, 'b l']) -> Float[torch.Tensor, 'b l']:
        return x * 2.0

    # Verify eager check is genuinely active before compiling.
    try:
        inner_checked(torch.randn((4,), device=device))
        raise RuntimeError('_probe_torch_compile_failure: inner_checked did NOT reject rank-1 tensor!')
    except TypeCheckError:
        pass

    def outer_compiled_calls_checked(x: torch.Tensor) -> torch.Tensor:
        return inner_checked(x) + 1.0

    def plain_inner(x: Float[torch.Tensor, 'b l']) -> Float[torch.Tensor, 'b l']:
        return x * 2.0

    compiled_plain = torch.compile(plain_inner, backend=backend)

    @jaxtyped(typechecker=beartype)
    def outer_checked_calls_compiled(x: Float[torch.Tensor, 'b l']) -> Float[torch.Tensor, 'b l']:
        return compiled_plain(x)

    x = torch.randn((4, 16), device=device, dtype=torch.float32)
    results: dict[str, Any] = {'backend': backend}
    for name, fn in [
        ('torch_compile_on_jaxtyped', torch.compile(inner_checked, backend=backend)),
        ('torch_compile_calling_jaxtyped_helper', torch.compile(outer_compiled_calls_checked, backend=backend)),
        ('outer_jaxtyped_calling_torch_compile_plain', outer_checked_calls_compiled),
    ]:
        try:
            out = fn(x)
            _sync(device)
            results[name] = {'ok': True, 'shape': list(out.shape)}
        except Exception as exc:
            results[name] = {
                'ok': False,
                'error_type': type(exc).__name__,
                'error_head': str(exc).splitlines()[0][:200],
            }
    return results


def _run_single_arm(args: argparse.Namespace) -> dict[str, Any]:  # noqa: C901
    """Run one arm (`checks_off`, `explicit_jaxtyped`, or `import_hook`) in a clean process."""
    import numpy as np
    import torch
    from jaxtyping import TypeCheckError, install_import_hook

    code_dir = Path(args.code_dir).resolve()
    sandbox: tempfile.TemporaryDirectory[str] | None = None
    try:
        if args.arm in ('explicit_jaxtyped', 'import_hook'):
            sandbox = _prepare_hook_sandbox(code_dir)
            eff_code = Path(sandbox.name) / 'code'
        else:
            eff_code = code_dir

        sys.path.insert(0, str(eff_code / 'scripts'))
        sys.path.insert(0, str(eff_code / 'src'))

        hook_mods = [
            'ettin_mdlm_data',
            'ettin_mdlm_checkpoint',
            'ettin_mdlm_precision',
            'ettin_mdlm_objective',
            'ettin_mdlm_sample',
        ]
        # Under `import_hook` + `compile`, `ettin_mdlm_checkpoint` compiled kernels crash Dynamo if hooked.
        # Record that cleanly if requested; otherwise test hooking non-compiled modules when `skip_ckpt_hook` is set.
        if args.arm == 'import_hook':
            active_hook_mods = [m for m in hook_mods if not (args.skip_ckpt_hook and m == 'ettin_mdlm_checkpoint')]
            hook = install_import_hook(active_hook_mods, 'beartype.beartype')
        else:
            active_hook_mods = []
            hook = None

        import ettin_mdlm_checkpoint as eckpt
        import ettin_mdlm_data as edata
        import ettin_mdlm_objective as eobj
        import ettin_mdlm_precision as _eprec  # noqa: F401  # imported so import_hook instruments it
        import ettin_mdlm_sample as esample

        if hook is not None:
            hook.uninstall()

        device = eckpt.resolve_device(args.device)
        use_amp = eckpt.resolve_amp_bf16(args.amp_bf16, device)
        if device.type == 'cuda':
            eckpt.configure_cuda_accelerator(device, enable_tf32=True)

        n_annotated, call_counts = _apply_hotpath_jaxtyping_annotations(
            args.arm,
            compiled=bool(args.compile_model),
            eobj=eobj,
            eckpt=eckpt,
            esample=esample,
        )

        # Verify that shape checks actually fire when enabled!
        check_verified = False
        if args.arm != 'checks_off':
            try:
                esample._forbid_mask_raw_scores(torch.zeros((2, 3), device=device), mask_id=0)
            except TypeCheckError:
                check_verified = True
            if not check_verified:
                raise RuntimeError(f'Arm {args.arm} failed verification: rank-2 tensor did NOT raise TypeCheckError!')

        # Load real tokenizer, data table, and Pretrained Ettin 17M model.
        tok = eckpt.load_tokenizer('17m')
        table_path = Path(args.table)
        tbl = edata.load_214k_npz(table_path, exclude_nats_heldout=False)
        tr_x, tr_w = tbl['train_x'], tbl['train_w']
        batcher = edata.EttinFastBatcher(tok)
        model = eckpt.build_model('17m', init_mode='pretrained', global_attn_every_n_layers=1).to(device)
        ema_model = copy.deepcopy(model).eval()

        compile_info = eckpt.compile_model(
            model,
            device=device,
            enabled=bool(args.compile_model),
            compile_lm_head_chunk=bool(args.compile_model),
        )
        compile_ema_info = eckpt.compile_model(
            ema_model,
            device=device,
            enabled=bool(args.compile_model),
            compile_lm_head_chunk=False,
        )

        opt = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=0.01, betas=(0.9, 0.98))
        model_params = list(model.parameters())
        ema_params = list(ema_model.parameters())
        objective = eobj.EttinMdlmObjective(
            batcher=batcher,
            device=device,
            use_amp_bf16=use_amp,
            loss_weighting='weighted_ce',
            mask_mix=eobj.DEFAULT_MASK_MIX,
            ce_chunk_tokens=2048,
            masked_token_selection='nonzero',
        )

        # Pre-assemble deterministic training batches so we time pure training step + jaxtyping cost.
        total_train_steps = args.train_warmup + args.train_steps
        batches = []
        rng = np.random.default_rng(2026)
        for step_i in range(total_train_steps):
            idx = rng.integers(0, len(tr_x), size=args.global_batch)
            b, _, _ = batcher.assemble(
                tr_x[idx],
                tr_w[idx],
                shuffle_slots=True,
                shuffle_moves=True,
                rng=np.random.default_rng(1000 + step_i),
                pin_memory=(device.type == 'cuda'),
            )
            batches.append(b)

        def _reset_counts() -> None:
            for k in call_counts:
                call_counts[k] = 0

        # --- 1. Training steps ---
        model.train()
        train_error: str | None = None
        train_ms: list[float] = []
        train_calls_per_step = 0
        try:
            # Add extra warmup on MPS/CUDA so GPU clocks and caches are settled before timing.
            gen = torch.Generator(device=device).manual_seed(42)
            for step_i in range(total_train_steps):
                if step_i == args.train_warmup:
                    _reset_counts()
                _sync(device)
                t0 = time.perf_counter()
                opt.zero_grad(set_to_none=True)
                res = objective.accumulate_step(
                    model,
                    batches[step_i],
                    micro_batch=args.micro_batch,
                    generator=gen,
                    backward=True,
                    track_strata=True,
                    materialize_metrics=False,
                )
                if res.finite:
                    torch.nn.utils.clip_grad_norm_(model_params, 1.0)
                    opt.step()
                    with torch.no_grad():
                        torch._foreach_lerp_(ema_params, model_params, 1.0 - 0.998)
                _sync(device)
                elapsed_ms = (time.perf_counter() - t0) * 1000.0
                if step_i >= args.train_warmup:
                    train_ms.append(elapsed_ms)
            train_calls_per_step = sum(call_counts.values()) // max(1, args.train_steps)
            train_calls_breakdown = {
                k: v // max(1, args.train_steps) for k, v in sorted(call_counts.items()) if v > 0
            }
        except Exception as exc:
            train_error = f'{type(exc).__name__}: {str(exc).splitlines()[0][:200]}'
            train_calls_breakdown = {}

        # --- 2. Sampling batches (unguided random-order & guided confidence-order) ---
        ema_model.eval()
        prompt_cond = batcher.blank_canvas_ids(ask=0.53)
        prompt_uncond = batcher.blank_canvas_ids(ask=None)
        canvas_cond = torch.tensor(prompt_cond, dtype=torch.long, device=device).unsqueeze(0).repeat(args.sample_batch, 1)
        canvas_uncond = torch.tensor(prompt_uncond, dtype=torch.long, device=device).unsqueeze(0).repeat(args.sample_batch, 1)
        row_seeds = [12345 + i for i in range(args.sample_batch)]

        sampling_results: dict[str, Any] = {}
        for mode_name, guidance, order, c_uncond in [
            ('unguided_random', 1.0, 'random', None),
            ('guided_confidence', 2.0, 'confidence', canvas_uncond),
        ]:
            # Warmup (short 4-step warmup to trigger torch.compile graph capture without wasting GPU time).
            err: str | None = None
            times_s: list[float] = []
            calls_per_batch = 0
            calls_bd: dict[str, int] = {}
            try:
                esample.sample_ettin_mdlm(
                    ema_model,
                    canvas_cond,
                    batcher.slot_indices,
                    mask_id=batcher.mask_id,
                    canvas_uncond=c_uncond,
                    guidance=guidance,
                    temperature=1.0,
                    steps=args.sample_steps,
                    max_steps=min(4, args.sample_steps),
                    row_seeds=row_seeds,
                    use_amp_bf16=use_amp,
                    decoding_order=order,
                )
                _sync(device)
                _reset_counts()
                for rep in range(args.sample_reps):
                    _sync(device)
                    t0 = time.perf_counter()
                    esample.sample_ettin_mdlm(
                        ema_model,
                        canvas_cond,
                        batcher.slot_indices,
                        mask_id=batcher.mask_id,
                        canvas_uncond=c_uncond,
                        guidance=guidance,
                        temperature=1.0,
                        steps=args.sample_steps,
                        row_seeds=row_seeds,
                        use_amp_bf16=use_amp,
                        decoding_order=order,
                    )
                    _sync(device)
                    times_s.append(time.perf_counter() - t0)
                calls_per_batch = sum(call_counts.values()) // max(1, args.sample_reps)
                calls_bd = {k: v // max(1, args.sample_reps) for k, v in sorted(call_counts.items()) if v > 0}
            except Exception as exc:
                err = f'{type(exc).__name__}: {str(exc).splitlines()[0][:200]}'

            sampling_results[mode_name] = {
                'guidance': guidance,
                'decoding_order': order,
                'batch_size': args.sample_batch,
                'steps': args.sample_steps,
                'reps': args.sample_reps,
                'times_s': [round(t, 4) for t in times_s],
                'median_s': round(statistics.median(times_s), 4) if times_s else None,
                'mean_s': round(statistics.mean(times_s), 4) if times_s else None,
                'ms_per_pass': round(statistics.median(times_s) * 1000.0 / max(1, args.sample_steps), 3) if times_s else None,
                'jaxtyped_calls_per_batch': calls_per_batch,
                'calls_breakdown': calls_bd,
                'error': err,
            }

        out: dict[str, Any] = {
            'arm': args.arm,
            'device': str(device),
            'gpu_name': torch.cuda.get_device_name(0) if device.type == 'cuda' else None,
            'torch_version': torch.__version__,
            'amp_bf16': use_amp,
            'compile_model': bool(args.compile_model),
            'compile_info': compile_info,
            'compile_ema_info': compile_ema_info,
            'hooked_modules': active_hook_mods,
            'n_annotated_tensor_fns': n_annotated,
            'check_verified_raises_on_mismatch': check_verified,
            'train': {
                'global_batch': args.global_batch,
                'micro_batch': args.micro_batch,
                'grad_accum_steps': args.global_batch // args.micro_batch,
                'warmup_steps': args.train_warmup,
                'timed_steps': args.train_steps,
                'step_ms': [round(t, 3) for t in train_ms],
                'median_ms': round(statistics.median(train_ms), 3) if train_ms else None,
                'mean_ms': round(statistics.mean(train_ms), 3) if train_ms else None,
                'stdev_ms': round(statistics.stdev(train_ms), 3) if len(train_ms) >= 2 else None,
                'jaxtyped_calls_per_step': train_calls_per_step,
                'calls_breakdown': train_calls_breakdown,
                'error': train_error,
            },
            'sampling': sampling_results,
        }
        if args.run_microbench:
            out['microbench'] = _microbench_beartype(device)
            out['torch_compile_probe'] = _probe_torch_compile_failure(device)
        return out
    finally:
        if sandbox is not None:
            sandbox.cleanup()


def _run_suite_subprocess(
    *,
    python_exe: str,
    script_path: Path,
    code_dir: Path,
    table_path: Path,
    device: str,
    amp_bf16: bool,
    global_batch: int,
    micro_batch: int,
    train_warmup: int,
    train_steps: int,
    sample_batch: int,
    sample_steps: int,
    sample_reps: int,
    configs: list[tuple[str, bool, bool]],
) -> dict[str, Any]:
    """Run each `(arm, compile_model, skip_ckpt_hook)` in a clean subprocess and collect JSON."""
    results: dict[str, Any] = {'configs': []}
    for idx, (arm, compile_model, skip_ckpt_hook) in enumerate(configs):
        label = f"{arm}_{'compiled' if compile_model else 'eager'}{'_no_ckpt_hook' if skip_ckpt_hook else ''}"
        print(f'\n[bench] Running {label} (device={device}, gb={global_batch}, mb={micro_batch}, sample_b={sample_batch}x{sample_steps})...', flush=True)
        with tempfile.NamedTemporaryFile(suffix='.json', delete=False) as tf:
            out_json = Path(tf.name)
        cmd = [
            python_exe, '-u', str(script_path),
            '--single-arm', arm,
            '--code-dir', str(code_dir),
            '--table', str(table_path),
            '--device', device,
            '--global-batch', str(global_batch),
            '--micro-batch', str(micro_batch),
            '--train-warmup', str(train_warmup),
            '--train-steps', str(train_steps),
            '--sample-batch', str(sample_batch),
            '--sample-steps', str(sample_steps),
            '--sample-reps', str(sample_reps),
            '--out-json', str(out_json),
        ]
        if amp_bf16:
            cmd.append('--amp-bf16')
        if compile_model:
            cmd.append('--compile-model')
        if skip_ckpt_hook:
            cmd.append('--skip-ckpt-hook')
        if idx == 0:
            cmd.append('--run-microbench')
        proc = subprocess.run(cmd, capture_output=True, text=True)
        if proc.returncode != 0:
            print(f'[bench] {label} FAILED rc={proc.returncode}', flush=True)
            print(proc.stderr[-1000:], flush=True)
            results['configs'].append({
                'label': label,
                'arm': arm,
                'compile_model': compile_model,
                'skip_ckpt_hook': skip_ckpt_hook,
                'fatal_error': proc.stderr.strip().splitlines()[-1] if proc.stderr.strip() else f'rc={proc.returncode}',
            })
        else:
            payload = json.loads(out_json.read_text())
            payload['label'] = label
            results['configs'].append(payload)
            tr = payload['train']
            ug = payload['sampling']['unguided_random']
            gd = payload['sampling']['guided_confidence']
            print(
                f"  train={tr['median_ms']} ms (calls={tr['jaxtyped_calls_per_step']}, err={tr['error']}) | "
                f"unguided={ug['median_s']} s (calls={ug['jaxtyped_calls_per_batch']}, err={ug['error']}) | "
                f"guided={gd['median_s']} s (calls={gd['jaxtyped_calls_per_batch']}, err={gd['error']})",
                flush=True,
            )
        out_json.unlink(missing_ok=True)
    return results


def _format_summary(suite: dict[str, Any], title: str) -> str:
    lines = [f'# {title}', '']
    configs = suite['configs']
    first = next((c for c in configs if 'microbench' in c), None)
    if first:
        mb = first['microbench']
        lines.append(
            f"- **Device:** `{first.get('gpu_name') or first.get('device')}` "
            f"(`torch={first.get('torch_version')}`, `amp_bf16={first.get('amp_bf16')}`)"
        )
        lines.append(
            f"- **Pure per-call overhead (`@jaxtyped(typechecker=beartype)`):** "
            f"`{mb['jaxtyped_beartype_us_per_call']:.2f} us/call` vs `{mb['plain_us_per_call']:.2f} us/call` plain "
            f"(**+{mb['overhead_us_per_call']:.2f} us/call**)"
        )
        probe = first.get('torch_compile_probe') or {}
        if probe:
            lines.append(f"- **`torch.compile` probe (`backend={probe.get('backend')}`):**")
            for k in (
                'torch_compile_on_jaxtyped',
                'torch_compile_calling_jaxtyped_helper',
                'outer_jaxtyped_calling_torch_compile_plain',
            ):
                v = probe.get(k, {})
                status = 'OK' if v.get('ok') else f"FAIL ({v.get('error_type')}: {v.get('error_head')})"
                lines.append(f"  - `{k}`: {status}")
        lines.append('')

    lines.append(
        '| Arm | Compile | Train median (ms) | Train Δ vs off | Train calls | '
        'Unguided 324p (s) | Unguided Δ | Unguided calls | '
        'Guided 324p (s) | Guided Δ | Guided calls |'
    )
    lines.append('|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|')

    # Find baselines per compile setting.
    baselines: dict[bool, dict[str, Any]] = {}
    for c in configs:
        if c.get('arm') == 'checks_off' and 'train' in c:
            baselines[bool(c['compile_model'])] = c

    def _fmt_delta(val: float | None, base: float | None, unit: str) -> str:
        if val is None or base is None or base <= 0:
            return '—'
        diff = val - base
        pct = 100.0 * diff / base
        return f'{diff:+.2f}{unit} ({pct:+.2f}%)'

    for c in configs:
        if 'fatal_error' in c:
            lines.append(f"| `{c['label']}` | {c['compile_model']} | FATAL | {c['fatal_error']} | — | — | — | — | — | — | — |")
            continue
        comp = bool(c['compile_model'])
        base = baselines.get(comp)
        tr = c['train']
        ug = c['sampling']['unguided_random']
        gd = c['sampling']['guided_confidence']
        tr_b = base['train']['median_ms'] if base else None
        ug_b = base['sampling']['unguided_random']['median_s'] if base else None
        gd_b = base['sampling']['guided_confidence']['median_s'] if base else None

        tr_str = f"{tr['median_ms']:.2f}" if tr['median_ms'] is not None else f"ERR: {tr['error']}"
        ug_str = f"{ug['median_s']:.3f}" if ug['median_s'] is not None else f"ERR: {ug['error']}"
        gd_str = f"{gd['median_s']:.3f}" if gd['median_s'] is not None else f"ERR: {gd['error']}"
        lines.append(
            f"| `{c['label']}` | {comp} | {tr_str} | {_fmt_delta(tr['median_ms'], tr_b, ' ms')} | {tr['jaxtyped_calls_per_step']} | "
            f"{ug_str} | {_fmt_delta(ug['median_s'], ug_b, ' s')} | {ug['jaxtyped_calls_per_batch']} | "
            f"{gd_str} | {_fmt_delta(gd['median_s'], gd_b, ' s')} | {gd['jaxtyped_calls_per_batch']} |"
        )
    return '\n'.join(lines) + '\n'


def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description='Prototype #666: benchmark jaxtyping + beartype cost on Ettin 17M.')
    p.add_argument('--single-arm', dest='arm', default='', choices=('', 'checks_off', 'explicit_jaxtyped', 'import_hook'))
    p.add_argument('--code-dir', default=str(CODE_DIR))
    p.add_argument('--table', default=str(TABLE_LOCAL))
    p.add_argument('--device', default='mps')
    p.add_argument('--amp-bf16', action='store_true')
    p.add_argument('--compile-model', action='store_true')
    p.add_argument('--skip-ckpt-hook', action='store_true')
    p.add_argument('--run-microbench', action='store_true')
    p.add_argument('--global-batch', type=int, default=32)
    p.add_argument('--micro-batch', type=int, default=8)
    p.add_argument('--train-warmup', type=int, default=2)
    p.add_argument('--train-steps', type=int, default=8)
    p.add_argument('--sample-batch', type=int, default=8)
    p.add_argument('--sample-steps', type=int, default=324)
    p.add_argument('--sample-reps', type=int, default=2)
    p.add_argument('--out-json', default='')
    p.add_argument('--tag', default='laptop')
    return p.parse_args()


# ---------------------------------------------------------------------------
# Modal L4 CUDA entrypoint (`modal run code/scripts/proto_jaxtyping_beartype_bench.py`)
# ---------------------------------------------------------------------------

try:
    import modal
except ImportError:
    modal = None

if modal is not None:
    image = (
        modal.Image.from_registry('python:3.11-slim-bookworm')
        .apt_install('build-essential')
        .pip_install(*PACKAGES)
        .env({
            'PYTHONUNBUFFERED': '1',
            'PYTORCH_CUDA_ALLOC_CONF': 'expandable_segments:True',
            'HF_HUB_DISABLE_XET': '1',
            'HF_HOME': HF_CACHE,
        })
    )
    for _name in SCRIPT_FILES:
        image = image.add_local_file(CODE_DIR / 'scripts' / _name, f'{REMOTE_CODE}/scripts/{_name}')
    for _name in SRC_FILES:
        image = image.add_local_file(CODE_DIR / 'src' / _name, f'{REMOTE_CODE}/src/{_name}')
    for _name in DATA_FILES:
        image = image.add_local_file(CODE_DIR / 'data' / _name, f'{REMOTE_CODE}/data/{_name}')
    if TABLE_LOCAL.is_file():
        image = image.add_local_file(TABLE_LOCAL, REMOTE_TABLE)

    hf_volume = modal.Volume.from_name(HF_VOLUME_NAME, create_if_missing=True)
    app = modal.App('proto-jaxtyping-beartype-666')

    @app.function(
        image=image,
        gpu=GPU,
        cpu=4.0,
        memory=24_576,
        timeout=30 * 60,
        volumes={HF_CACHE: hf_volume},
    )
    def run_cuda_bench_remote() -> dict[str, Any]:
        script_path = Path(REMOTE_CODE) / 'scripts' / 'proto_jaxtyping_beartype_bench.py'
        # Production L4 recipe: global_batch=256, micro_batch=256, legality_batch=64, steps=324, amp_bf16=True.
        # Test both compiled (production) and eager, plus 4-microbatch accumulation (gb=256, mb=64).
        compiled_and_eager = _run_suite_subprocess(
            python_exe=sys.executable,
            script_path=script_path,
            code_dir=Path(REMOTE_CODE),
            table_path=Path(REMOTE_TABLE),
            device='cuda',
            amp_bf16=True,
            global_batch=256,
            micro_batch=256,
            train_warmup=3,
            train_steps=12,
            sample_batch=64,
            sample_steps=324,
            sample_reps=2,
            configs=[
                ('checks_off', True, False),
                ('explicit_jaxtyped', True, False),
                ('import_hook', True, False),        # Expected to fail torch.compile on ettin_mdlm_checkpoint!
                ('import_hook', True, True),         # Hook all except ettin_mdlm_checkpoint
                ('checks_off', False, False),
                ('explicit_jaxtyped', False, False),
                ('import_hook', False, False),
            ],
        )
        grad_accum = _run_suite_subprocess(
            python_exe=sys.executable,
            script_path=script_path,
            code_dir=Path(REMOTE_CODE),
            table_path=Path(REMOTE_TABLE),
            device='cuda',
            amp_bf16=True,
            global_batch=256,
            micro_batch=64,
            train_warmup=3,
            train_steps=12,
            sample_batch=64,
            sample_steps=324,
            sample_reps=1,
            configs=[
                ('checks_off', True, False),
                ('explicit_jaxtyped', True, False),
            ],
        )
        hf_volume.commit()
        return {
            'l4_b256_mb256': compiled_and_eager,
            'l4_b256_mb64_grad_accum': grad_accum,
            'summary_md': (
                _format_summary(compiled_and_eager, 'Modal NVIDIA L4: Ettin 17M (batch=256, micro=256, sample=64x324)')
                + '\n'
                + _format_summary(grad_accum, 'Modal NVIDIA L4: Ettin 17M (batch=256, micro=64, 4x grad accum)')
            ),
        }

    @app.local_entrypoint()
    def modal_main() -> None:
        t0 = time.time()
        payload = run_cuda_bench_remote.remote()
        wall_min = (time.time() - t0) / 60.0
        est_cost = PRICE_PER_HOUR_USD * (wall_min / 60.0)
        payload['modal_wall_minutes'] = round(wall_min, 2)
        payload['modal_est_cost_usd'] = round(est_cost, 4)
        LOCAL_OUT_DIR.mkdir(parents=True, exist_ok=True)
        (LOCAL_OUT_DIR / 'cuda_l4_results.json').write_text(json.dumps(payload, indent=2) + '\n')
        (LOCAL_OUT_DIR / 'cuda_l4_summary.md').write_text(payload['summary_md'])
        print(payload['summary_md'], flush=True)
        print(f'[modal] Done in {wall_min:.2f} min (est. ${est_cost:.4f}); saved to {LOCAL_OUT_DIR}', flush=True)


def main() -> None:
    args = _parse_args()
    if args.arm:
        result = _run_single_arm(args)
        if args.out_json:
            Path(args.out_json).write_text(json.dumps(result, indent=2) + '\n')
        else:
            print(json.dumps(result, indent=2))
        return

    suite = _run_suite_subprocess(
        python_exe=sys.executable,
        script_path=Path(__file__).resolve(),
        code_dir=Path(args.code_dir).resolve(),
        table_path=Path(args.table).resolve(),
        device=args.device,
        amp_bf16=args.amp_bf16,
        global_batch=args.global_batch,
        micro_batch=args.micro_batch,
        train_warmup=args.train_warmup,
        train_steps=args.train_steps,
        sample_batch=args.sample_batch,
        sample_steps=args.sample_steps,
        sample_reps=args.sample_reps,
        configs=[
            ('checks_off', False, False),
            ('explicit_jaxtyped', False, False),
            ('import_hook', False, False),
        ],
    )
    summary = _format_summary(
        suite,
        f'Laptop ({args.device}): Ettin 17M (batch={args.global_batch}, micro={args.micro_batch}, sample={args.sample_batch}x{args.sample_steps})',
    )
    LOCAL_OUT_DIR.mkdir(parents=True, exist_ok=True)
    (LOCAL_OUT_DIR / f'{args.tag}_{args.device}_results.json').write_text(json.dumps(suite, indent=2) + '\n')
    (LOCAL_OUT_DIR / f'{args.tag}_{args.device}_summary.md').write_text(summary)
    print('\n' + summary, flush=True)


if __name__ == '__main__':
    main()
