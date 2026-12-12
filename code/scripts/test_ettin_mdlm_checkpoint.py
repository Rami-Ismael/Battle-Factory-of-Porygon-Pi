"""Interface-level CPU-only tests for Ettin model lifecycle & checkpoint codec (`ettin_mdlm_checkpoint.py`)."""
from __future__ import annotations

import importlib.util
import json
import math
import sys
import tempfile
import types
import unittest
from pathlib import Path
from typing import Any, ClassVar

import torch
import torch.nn as nn

_SCRIPTS_DIR = str(Path(__file__).resolve().parent)
_SRC_DIR = str(Path(__file__).resolve().parents[1] / 'src')
for _d in (_SCRIPTS_DIR, _SRC_DIR):
    if _d not in sys.path:
        sys.path.insert(0, _d)

import checkpoints as ckpt_io
import ettin_mdlm_checkpoint as eckpt
import ettin_mdlm_data as edata
import ettin_mdlm_precision as eprec
from early_stopping import EarlyStopper, TrainingSelection


class TinyModernBertLayer(nn.Module):
    def __init__(self, local_attention: tuple[int, int]) -> None:
        super().__init__()
        self.attn = types.SimpleNamespace(local_attention=local_attention)


class TinyModernBertForMaskedLM(nn.Module):
    """Minimal ModernBERT-shaped model implementing tied weights, sparse head, and layer metadata."""

    def __init__(
        self,
        *,
        vocab_size: int = 64,
        dim: int = 16,
        pad_id: int | None = 0,
        config: Any = None,
        tie_on_init: bool = False,
        force_bad_local_attn_layer: int | None = None,
    ) -> None:
        super().__init__()
        self.config = config
        self.grad_checkpointing_enabled = False
        self.grad_checkpointing_kwargs: dict[str, Any] | None = None
        self.model = nn.Module()
        self.model.embeddings = nn.Module()
        self.model.embeddings.tok_embeddings = nn.Embedding(vocab_size, dim, padding_idx=pad_id)
        self.model.proj = nn.Linear(dim, dim, bias=False)
        self.model.norm = nn.LayerNorm(dim)
        num_layers = int(getattr(config, 'num_hidden_layers', 7)) if config is not None else 7
        layer_types = list(getattr(config, 'layer_types', ()) or ['full_attention' if i % 3 == 0 else 'sliding_attention' for i in range(num_layers)])
        layers = []
        for idx in range(num_layers):
            la = (-1, -1) if layer_types[idx] == 'full_attention' else (64, 64)
            if force_bad_local_attn_layer == idx:
                la = (64, 64)
            layers.append(TinyModernBertLayer(la))
        self.model.layers = nn.ModuleList(layers)

        def _backbone_forward(input_ids: torch.Tensor, attention_mask: torch.Tensor):
            if attention_mask.ndim != 2:
                raise ValueError('expected 2D attention_mask')
            h = self.model.embeddings.tok_embeddings(input_ids)
            h = self.model.norm(h + self.model.proj(h)) * attention_mask.unsqueeze(-1).to(h.dtype)
            return types.SimpleNamespace(last_hidden_state=h)

        self.model.forward = _backbone_forward  # type: ignore[method-assign]
        self.head = nn.Sequential(nn.Linear(dim, dim, bias=False), nn.GELU(), nn.LayerNorm(dim))
        self.decoder = nn.Linear(dim, vocab_size, bias=True)
        if tie_on_init:
            self.tie_weights()

    def tie_weights(self) -> None:
        self.decoder.weight = self.model.embeddings.tok_embeddings.weight

    def gradient_checkpointing_enable(self, gradient_checkpointing_kwargs: dict[str, Any] | None = None) -> None:
        self.grad_checkpointing_enabled = True
        self.grad_checkpointing_kwargs = dict(gradient_checkpointing_kwargs or {})

    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor):
        h = self.model(input_ids=input_ids, attention_mask=attention_mask).last_hidden_state
        return types.SimpleNamespace(logits=self.decoder(self.head(h)))


class FakeHubModelAdapter:
    """Deterministic ModernBERT-shaped `HubModelAdapter` requiring zero HF network or `transformers`."""

    def __init__(
        self,
        *,
        local_rope_theta: float = 160000.0,
        global_rope_theta: float = 160000.0,
        num_hidden_layers: int = 7,
        vocab_size: int = 64,
        dim: int = 16,
        force_bad_local_attn_layer: int | None = None,
    ) -> None:
        self.local_rope_theta = local_rope_theta
        self.global_rope_theta = global_rope_theta
        self.num_hidden_layers = num_hidden_layers
        self.vocab_size = vocab_size
        self.dim = dim
        self.force_bad_local_attn_layer = force_bad_local_attn_layer
        self.calls: list[tuple[str, dict[str, Any]]] = []

    def load_tokenizer(self, repo: str, *, revision: str) -> Any:
        self.calls.append(('load_tokenizer', {'repo': repo, 'revision': revision}))
        return types.SimpleNamespace(repo=repo, revision=revision, mask_token_id=1, pad_token_id=0)

    def load_config(self, repo: str, *, revision: str) -> Any:
        self.calls.append(('load_config', {'repo': repo, 'revision': revision}))
        n = 3
        return types.SimpleNamespace(
            num_hidden_layers=self.num_hidden_layers,
            global_attn_every_n_layers=n,
            local_rope_theta=self.local_rope_theta,
            global_rope_theta=self.global_rope_theta,
            layer_types=['full_attention' if i % n == 0 else 'sliding_attention' for i in range(self.num_hidden_layers)],
            reference_compile=True,
            _attn_implementation='eager',
        )

    def load_pretrained_model(self, repo: str, *, revision: str, config: Any, dtype: torch.dtype) -> nn.Module:
        self.calls.append(('load_pretrained_model', {'repo': repo, 'revision': revision, 'dtype': dtype, 'config': config}))
        torch.manual_seed(101)
        return TinyModernBertForMaskedLM(
            vocab_size=self.vocab_size,
            dim=self.dim,
            pad_id=0,
            config=config,
            tie_on_init=False,
            force_bad_local_attn_layer=self.force_bad_local_attn_layer,
        ).to(dtype=dtype)

    def build_random_model(self, config: Any, *, attn_implementation: str) -> nn.Module:
        self.calls.append(('build_random_model', {'attn_implementation': attn_implementation, 'config': config}))
        return TinyModernBertForMaskedLM(
            vocab_size=self.vocab_size,
            dim=self.dim,
            pad_id=0,
            config=config,
            tie_on_init=False,
            force_bad_local_attn_layer=self.force_bad_local_attn_layer,
        )


class EttinCheckpointCodecTest(unittest.TestCase):
    def test_build_model_enforces_sdpa_compile_padding_tied_weights_and_all_global_rope(self) -> None:
        hub = FakeHubModelAdapter()
        tok = eckpt.load_tokenizer('17m', hub=hub)
        self.assertEqual(tok.repo, edata.ETTIN_SCALES['17m'].repo)
        self.assertEqual(tok.revision, edata.ETTIN_SCALES['17m'].revision)

        model = eckpt.build_model(
            '17m',
            init_mode='pretrained',
            grad_checkpointing=True,
            global_attn_every_n_layers=1,
            hub=hub,
        )
        self.assertFalse(model.config.reference_compile)
        self.assertEqual(model.config._attn_implementation, 'sdpa')
        self.assertEqual(model.config.global_attn_every_n_layers, 1)
        self.assertEqual(model.config.layer_types, ['full_attention'] * 7)
        self.assertIsNone(model.model.embeddings.tok_embeddings.padding_idx)
        self.assertEqual(
            model.model.embeddings.tok_embeddings.weight.data_ptr(),
            model.decoder.weight.data_ptr(),
        )
        self.assertTrue(model.grad_checkpointing_enabled)
        self.assertEqual(model.grad_checkpointing_kwargs, {'use_reentrant': False})

        # Confirm [PAD]=0 receives non-zero input embedding gradient after build_model clears padding_idx.
        inp = torch.tensor([[0, 0, 1, 2]])
        h = model.model(inp, torch.ones_like(inp)).last_hidden_state
        (h[:, 0] * torch.linspace(1.0, 2.0, h.shape[-1])).sum().backward()
        self.assertGreater(float(model.model.embeddings.tok_embeddings.weight.grad[0].abs().sum().item()), 0.0)

        # Random-init builds with sdpa and respects seed deterministically.
        r1 = eckpt.build_model('17m', init_mode='random', seed=7, hub=hub)
        r2 = eckpt.build_model('17m', init_mode='random', seed=7, hub=hub)
        for k, v in r1.state_dict().items():
            self.assertTrue(torch.equal(v, r2.state_dict()[k]), k)

        with self.assertRaises(ValueError):
            eckpt.build_model('17m', init_mode='unknown', hub=hub)

    def test_build_model_rejects_rope_theta_mismatch_and_planted_sliding_layer(self) -> None:
        bad_rope_hub = FakeHubModelAdapter(local_rope_theta=10000.0, global_rope_theta=160000.0)
        with self.assertRaises(ValueError):
            eckpt.build_model('17m', init_mode='pretrained', global_attn_every_n_layers=1, hub=bad_rope_hub)
        with self.assertRaises(ValueError):
            eckpt.build_model('17m', init_mode='pretrained', global_attn_every_n_layers=2, hub=bad_rope_hub)

        bad_layer_hub = FakeHubModelAdapter(force_bad_local_attn_layer=2)
        with self.assertRaises(RuntimeError):
            eckpt.build_model('17m', init_mode='pretrained', global_attn_every_n_layers=1, hub=bad_layer_hub)

    def test_resolve_amp_bf16_forbids_mps_bf16(self) -> None:
        with self.assertRaises(ValueError):
            eckpt.resolve_amp_bf16(True, torch.device('mps'))
        self.assertFalse(eckpt.resolve_amp_bf16(False, torch.device('mps')))
        self.assertFalse(eckpt.resolve_amp_bf16(True, torch.device('cpu')))

    def test_sparse_slot_logits_matches_full_forward_for_bool_mask_1d_and_2d_indices(self) -> None:
        hub = FakeHubModelAdapter()
        model = eckpt.build_model('17m', init_mode='random', seed=3, hub=hub)
        ids = torch.randint(2, 64, (3, 10))
        attn = torch.ones_like(ids)
        full_logits = model(ids, attn).logits

        # 2D boolean mask [B, L] -> [N_masked, V]
        mask = torch.zeros((3, 10), dtype=torch.bool)
        mask[0, [1, 4]] = True
        mask[1, [2, 3, 7]] = True
        mask[2, [0]] = True
        out_bool = eckpt.sparse_slot_logits(model, ids, attn, mask)
        self.assertEqual(tuple(out_bool.shape), (6, 64))
        self.assertTrue(torch.allclose(out_bool, full_logits[mask], atol=1e-5))

        # 1D integer slot indices [S] -> [B, S, V]
        idx_1d = torch.tensor([1, 4, 8], dtype=torch.long)
        out_1d = eckpt.sparse_slot_logits(model, ids, attn, idx_1d)
        self.assertEqual(tuple(out_1d.shape), (3, 3, 64))
        self.assertTrue(torch.allclose(out_1d, full_logits.index_select(1, idx_1d), atol=1e-5))

        # 2D integer slot indices [B, S] -> [B, S, V]
        idx_2d = torch.tensor([[0, 2], [3, 5], [1, 9]], dtype=torch.long)
        out_2d = eckpt.sparse_slot_logits(model, ids, attn, idx_2d)
        self.assertEqual(tuple(out_2d.shape), (3, 2, 64))
        b_idx = torch.arange(3).unsqueeze(1)
        self.assertTrue(torch.allclose(out_2d, full_logits[b_idx, idx_2d], atol=1e-5))

        # 4D attention mask must be rejected
        with self.assertRaises(ValueError):
            eckpt.sparse_slot_logits(model, ids, torch.zeros((3, 1, 10, 10)), idx_1d)

    def test_ema_checkpoint_roundtrip_legacy_compat_and_mismatch_rejection(self) -> None:
        hub = FakeHubModelAdapter()
        model = eckpt.build_model('17m', init_mode='random', seed=5, global_attn_every_n_layers=1, hub=hub)

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            ckpt_path = root / 'all_global.pt'
            eckpt.save_ema_checkpoint(
                ckpt_path,
                model,
                scale='17m',
                init_mode='pretrained',
                epoch=12,
                step=400,
                best_val_loss=0.31,
                best_metric='val_unweighted_ce',
                best_metric_value=0.42,
                guided_decoding_order='confidence',
                unguided_decoding_order='random',
                config={'shuffle_moves': True, 'val_shuffle_slots': True},
            )
            self.assertEqual(eckpt.peek_checkpoint_epoch(ckpt_path), 12)
            self.assertIsNone(eckpt.peek_checkpoint_epoch(root / 'missing.pt'))

            loaded, meta = eckpt.load_ema_checkpoint(ckpt_path, device='cpu', hub=hub)
            self.assertEqual(meta['global_attn_every_n_layers'], 1)
            self.assertEqual(meta['layer_types'], ['full_attention'] * 7)
            self.assertEqual(meta['best_metric'], 'val_unweighted_ce')
            self.assertAlmostEqual(meta['best_metric_value'], 0.42)
            self.assertEqual(meta['guided_decoding_order'], 'confidence')
            self.assertEqual(meta['unguided_decoding_order'], 'random')
            self.assertIs(meta['shuffle_moves'], True)
            self.assertIs(meta['val_shuffle_slots'], True)
            self.assertFalse(loaded.training)
            for k, v in model.state_dict().items():
                self.assertTrue(torch.equal(v, loaded.state_dict()[k]), k)

            # Read-only legacy #504/#547 checkpoint omitting newer metadata fields loads cleanly.
            base_default = eckpt.build_model('17m', init_mode='random', seed=9, hub=hub)
            legacy_path = root / 'legacy_504.pt'
            eckpt.atomic_save_torch(
                legacy_path,
                {
                    'scale': '17m',
                    'init_mode': 'pretrained',
                    'null_ask': edata.NULL_ASK,
                    'epoch': 33,
                    'step': 55000,
                    'best_val_loss': 0.29,
                    'model_state_dict': base_default.state_dict(),
                    'config': {'shuffle_slots': True},
                },
            )
            _, legacy_meta = eckpt.load_ema_checkpoint(legacy_path, device='cpu', hub=hub)
            self.assertEqual(legacy_meta['epoch'], 33)
            self.assertEqual(legacy_meta['best_metric'], 'val_loss')
            self.assertAlmostEqual(legacy_meta['best_metric_value'], 0.29)
            self.assertEqual(legacy_meta['guided_decoding_order'], 'confidence')
            self.assertEqual(legacy_meta['unguided_decoding_order'], 'confidence')
            self.assertIsNone(legacy_meta['shuffle_moves'])
            self.assertIsNone(legacy_meta['val_shuffle_slots'])

            # Reject bad null_ask, bad scale, bad layer_types, and attention mismatch.
            bad_null = root / 'bad_null.pt'
            eckpt.atomic_save_torch(bad_null, {'scale': '17m', 'null_ask': 'none', 'model_state_dict': base_default.state_dict()})
            with self.assertRaisesRegex(ValueError, 'null_ask'):
                eckpt.load_ema_checkpoint(bad_null, device='cpu', hub=hub)

            with self.assertRaisesRegex(ValueError, 'scale'):
                eckpt.load_ema_checkpoint(ckpt_path, device='cpu', expected_scale='68m', hub=hub)

            with self.assertRaisesRegex(ValueError, 'global_attn_every_n_layers'):
                eckpt.load_ema_checkpoint(ckpt_path, device='cpu', global_attn_every_n_layers=3, hub=hub)

            # Reject loading a legacy checkpoint (omitting global_attn_every_n_layers) with an explicit override.
            with self.assertRaisesRegex(ValueError, 'Legacy checkpoint'):
                eckpt.load_ema_checkpoint(legacy_path, device='cpu', global_attn_every_n_layers=1, hub=hub)

            # Reject injected models that violate sdpa or reference_compile=False invariants on load.
            bad_compile = eckpt.build_model('17m', init_mode='random', seed=9, hub=hub)
            bad_compile.config.reference_compile = True
            with self.assertRaisesRegex(RuntimeError, 'reference_compile'):
                eckpt.load_ema_checkpoint(legacy_path, device='cpu', model=bad_compile)

            bad_sdpa = eckpt.build_model('17m', init_mode='random', seed=9, hub=hub)
            bad_sdpa.config._attn_implementation = 'eager'
            with self.assertRaisesRegex(RuntimeError, 'sdpa'):
                eckpt.load_ema_checkpoint(legacy_path, device='cpu', model=bad_sdpa)

            bad_lt = root / 'bad_lt.pt'
            eckpt.atomic_save_torch(
                bad_lt,
                {
                    'scale': '17m',
                    'null_ask': edata.NULL_ASK,
                    'global_attn_every_n_layers': 1,
                    'layer_types': ['sliding_attention'] * 7,
                    'model_state_dict': model.state_dict(),
                },
            )
            with self.assertRaisesRegex(ValueError, 'layer_types'):
                eckpt.load_ema_checkpoint(bad_lt, device='cpu', hub=hub)

    def test_resume_state_roundtrip_legacy_provenance_and_wsd_extension(self) -> None:
        hub = FakeHubModelAdapter()
        m1 = eckpt.build_model('17m', init_mode='random', seed=1, hub=hub)
        ema1 = eckpt.build_model('17m', init_mode='random', seed=2, hub=hub)
        opt1 = torch.optim.AdamW(m1.parameters(), lr=1e-3)
        stopper1 = EarlyStopper(patience=3)
        stopper1.observe(1, 0.50)

        prov = {
            'scale': '17m',
            'init_mode': 'random',
            'epochs': 80,
            'lr_schedule': 'gidd_cosine',
            'adam_beta2': 0.98,
            'best_metric': 'val_loss',
            'global_attn_every_n_layers': None,
            'mask_mix': [0.0, 0.0, 1.0],
            'loss_weighting': 'weighted_ce',
            'init_from_checkpoint': None,
            'shuffle_slots': True,
            'shuffle_moves': True,
            'val_shuffle_slots': True,
        }

        with tempfile.TemporaryDirectory() as tmp:
            res_path = Path(tmp) / 'resume.pt'
            eckpt.save_resume_state(
                res_path, m1, ema1, opt1, stopper1,
                epoch=5, step=50, curves=[{'epoch': 1}], provenance=prov, terminal_stop_reason=None,
            )

            m2 = eckpt.build_model('17m', init_mode='random', seed=99, hub=hub)
            ema2 = eckpt.build_model('17m', init_mode='random', seed=98, hub=hub)
            opt2 = torch.optim.AdamW(m2.parameters(), lr=1e-3)
            stopper2 = EarlyStopper(patience=3)
            state = eckpt.load_resume_state(
                res_path, m2, ema2, opt2, stopper2, device='cpu', expected_provenance=prov
            )
            self.assertTrue(state.resumed)
            self.assertEqual(state.epoch, 5)
            self.assertEqual(state.step, 50)
            self.assertEqual(state.curves, [{'epoch': 1}])
            self.assertIsNone(state.terminal_stop_reason)
            self.assertAlmostEqual(stopper2.best, 0.50)

            # A resume file saved before the 2026-12-12 rename says `inv_t`; it must resume under `weighted_ce`.
            old_name_ck = ckpt_io.load_checkpoint(res_path, trusted_objects=True, map_location='cpu')
            old_name_ck['provenance']['loss_weighting'] = 'inv_t'
            eckpt.atomic_save_torch(res_path, old_name_ck)
            state_old_name = eckpt.load_resume_state(
                res_path, m2, ema2, opt2, stopper2, device='cpu', expected_provenance=prov
            )
            self.assertEqual(state_old_name.epoch, 5)

            # Changed epoch horizon on gidd_cosine must fail loudly.
            with self.assertRaises(ValueError):
                eckpt.load_resume_state(
                    res_path, m2, ema2, opt2, stopper2,
                    device='cpu', expected_provenance={**prov, 'epochs': 100},
                )

            # Legacy pre-#559 resume checkpoint (missing the 6 newer #559 keys) resumes under default config.
            legacy_ck = ckpt_io.load_checkpoint(res_path, trusted_objects=True, map_location='cpu')
            for k in ('lr_schedule', 'adam_beta2', 'best_metric', 'global_attn_every_n_layers', 'mask_mix', 'loss_weighting', 'init_from_checkpoint'):
                legacy_ck['provenance'].pop(k, None)
            eckpt.atomic_save_torch(res_path, legacy_ck)
            state_leg = eckpt.load_resume_state(
                res_path, m2, ema2, opt2, stopper2, device='cpu', expected_provenance=prov
            )
            self.assertEqual(state_leg.epoch, 5)
            with self.assertRaises(ValueError):
                eckpt.load_resume_state(
                    res_path, m2, ema2, opt2, stopper2,
                    device='cpu', expected_provenance={**prov, 'loss_weighting': 'uniform'},
                )
            # A checkpoint from before #628 drew its masks on the device: resuming with device noise works,
            # switching to CPU-drawn noise (`host_noise`) must fail loudly instead of splicing two noise streams.
            eckpt.load_resume_state(
                res_path, m2, ema2, opt2, stopper2,
                device='cpu', expected_provenance={**prov, 'mask_noise_source': 'device'},
            )
            with self.assertRaises(ValueError):
                eckpt.load_resume_state(
                    res_path, m2, ema2, opt2, stopper2,
                    device='cpu', expected_provenance={**prov, 'mask_noise_source': 'cpu'},
                )

            # wsd_constant permits extending epochs (80 -> 100) and rejects shrinking (80 -> 60).
            wsd_prov = {**prov, 'lr_schedule': 'wsd_constant', 'epochs': 80}
            eckpt.save_resume_state(
                res_path, m1, ema1, opt1, stopper1, epoch=5, step=50, curves=[], provenance=wsd_prov,
            )
            state_ext = eckpt.load_resume_state(
                res_path, m2, ema2, opt2, stopper2,
                device='cpu', expected_provenance={**wsd_prov, 'epochs': 100},
            )
            self.assertEqual(state_ext.epoch, 5)
            with self.assertRaises(ValueError):
                eckpt.load_resume_state(
                    res_path, m2, ema2, opt2, stopper2,
                    device='cpu', expected_provenance={**wsd_prov, 'epochs': 60},
                )

    def test_ema_and_resume_persist_training_selection_and_legacy_stop_metric(self) -> None:
        hub = FakeHubModelAdapter()
        m1 = eckpt.build_model('17m', init_mode='random', seed=3, hub=hub)
        ema1 = eckpt.build_model('17m', init_mode='random', seed=4, hub=hub)
        opt1 = torch.optim.AdamW(m1.parameters(), lr=1e-3)
        ts1 = TrainingSelection(best_metric='unguided_illegal_share', stop_metric='val_loss', patience=3)
        ts1.observe_entry(2, {
            'val_loss': 0.38,
            'unguided_legality': {'illegal_share': 0.25, 'unreadable_share': 0.0, 'errors_per_team': 0.5},
        }, step=200)
        ts1.observe_entry(4, {
            'val_loss': 0.31,
            'unguided_legality': {'illegal_share': 0.50, 'unreadable_share': 0.0, 'errors_per_team': 1.0},
        }, step=400)
        prov = {
            'scale': '17m',
            'init_mode': 'random',
            'epochs': 80,
            'lr_schedule': 'gidd_cosine',
            'adam_beta2': 0.98,
            'best_metric': 'unguided_illegal_share',
            'stop_metric': 'val_loss',
            'unguided_legality_teams': 64,
            'legality_seed': 12345,
            'legality_steps': 128,
        }
        with tempfile.TemporaryDirectory() as tmp:
            ckpt_path = Path(tmp) / 'final.pt'
            eckpt.save_ema_checkpoint(
                ckpt_path,
                ema1,
                scale='17m',
                init_mode='random',
                epoch=4,
                step=400,
                best_epoch=2,
                best_val_loss=0.31,
                best_val_loss_at_best_epoch=0.38,
                best_metric='unguided_illegal_share',
                best_metric_value=0.25,
                best_selection_key=[0.25, 0.0, 0.5, 0.38],
                best_illegal_share=0.25,
                best_unreadable_share=0.0,
                best_errors_per_team=0.5,
            )
            _, meta = eckpt.load_ema_checkpoint(ckpt_path, device='cpu', hub=hub)
            self.assertEqual(meta['epoch'], 4)
            self.assertEqual(meta['best_epoch'], 2)
            self.assertEqual(meta['best_metric'], 'unguided_illegal_share')
            self.assertAlmostEqual(meta['best_metric_value'], 0.25)
            self.assertEqual(meta['best_selection_key'], [0.25, 0.0, 0.5, 0.38])
            self.assertAlmostEqual(meta['best_illegal_share'], 0.25)
            self.assertAlmostEqual(meta['best_unreadable_share'], 0.0)
            self.assertAlmostEqual(meta['best_errors_per_team'], 0.5)
            self.assertAlmostEqual(meta['best_val_loss'], 0.31)
            self.assertAlmostEqual(meta['best_val_loss_at_best_epoch'], 0.38)

            res_path = Path(tmp) / 'resume.pt'
            eckpt.save_resume_state(
                res_path, m1, ema1, opt1, ts1,
                epoch=4, step=400, curves=[], provenance=prov,
            )
            m2 = eckpt.build_model('17m', init_mode='random', seed=9, hub=hub)
            ema2 = eckpt.build_model('17m', init_mode='random', seed=10, hub=hub)
            opt2 = torch.optim.AdamW(m2.parameters(), lr=1e-3)
            ts2 = TrainingSelection(best_metric='unguided_illegal_share', stop_metric='val_loss', patience=3)
            eckpt.load_resume_state(
                res_path, m2, ema2, opt2, ts2,
                device='cpu', expected_provenance=prov,
            )
            self.assertEqual(ts2.state_dict(), ts1.state_dict())
            self.assertEqual(ts2.summary()['best_epoch'], 2)
            self.assertEqual(ts2.summary()['best_val_loss_epoch'], 4)

            # M1 regression: legacy #559 resume with best_metric='val_unweighted_ce' and omitted stop_metric
            # derives stop_metric='val_unweighted_ce' and rejects mixing val_loss into EarlyStopper.
            raw = ckpt_io.load_checkpoint(res_path, trusted_objects=True, map_location='cpu')
            raw.pop('selection_state', None)
            raw['provenance'] = {
                'scale': '17m', 'init_mode': 'random', 'epochs': 80,
                'lr_schedule': 'wsd_constant', 'adam_beta2': 0.98, 'best_metric': 'val_unweighted_ce',
            }
            eckpt.atomic_save_torch(res_path, raw)
            ts_wrong = TrainingSelection(best_metric='val_unweighted_ce', stop_metric='val_loss', patience=3)
            with self.assertRaisesRegex(ValueError, 'stop_metric'):
                eckpt.load_resume_state(
                    res_path, m2, ema2, opt2, ts_wrong,
                    device='cpu',
                    expected_provenance={**raw['provenance'], 'stop_metric': 'val_loss'},
                )
            ts_ok = TrainingSelection(best_metric='val_unweighted_ce', stop_metric='val_unweighted_ce', patience=3)
            eckpt.load_resume_state(
                res_path, m2, ema2, opt2, ts_ok,
                device='cpu',
                expected_provenance={**raw['provenance'], 'stop_metric': 'val_unweighted_ce'},
            )
            self.assertEqual(ts_ok.summary()['best_epoch'], 4)
            self.assertAlmostEqual(ts_ok.summary()['best_metric_value'], 0.31)

            # Legacy resume provenance omitting unguided_decoding_order defaults to 'confidence'
            # (rejecting 'random' and allowing explicit 'confidence').
            eckpt.save_resume_state(
                res_path, m1, ema1, opt1, ts1,
                epoch=4, step=400, curves=[], provenance=prov,
            )
            with self.assertRaisesRegex(ValueError, 'unguided_decoding_order'):
                eckpt.load_resume_state(
                    res_path, m2, ema2, opt2, ts2,
                    device='cpu',
                    expected_provenance={**prov, 'unguided_decoding_order': 'random'},
                )
            eckpt.load_resume_state(
                res_path, m2, ema2, opt2, ts2,
                device='cpu',
                expected_provenance={**prov, 'unguided_decoding_order': 'confidence'},
            )

    def test_atomic_write_json_sanitizes_non_finite_floats_and_collect_provenance(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            out_path = Path(tmp) / 'sub/out.json'
            eckpt.atomic_write_json(
                out_path,
                {'a': float('nan'), 'b': [1.5, math.inf, -math.inf], 'c': {'ok': 2.0}},
            )
            raw = out_path.read_text()
            self.assertNotIn('NaN', raw)
            self.assertNotIn('Infinity', raw)
            parsed = json.loads(raw)
            self.assertEqual(parsed, {'a': None, 'b': [1.5, None, None], 'c': {'ok': 2.0}})

            manifest = Path(tmp) / 'bundle_manifest.json'
            manifest.write_text(json.dumps({'git_commit': 'abc123456789', 'bundle_sha256': 'deadbeef'}))
            prov = eckpt.collect_provenance(manifest_path=manifest, repo_dir=Path(tmp))
            self.assertEqual(prov['git_commit'], 'abc123456789')
            self.assertEqual(prov['bundle_sha256'], 'deadbeef')

    def test_load_resume_state_reconciles_fused_adamw_policy_and_tf32_config(self) -> None:
        self.assertEqual(
            eckpt.configure_cuda_accelerator(torch.device('cpu'), enable_tf32=True),
            {'tf32_matmul': False, 'tf32_cudnn': False},
        )
        hub = FakeHubModelAdapter()
        prov = {
            'scale': '17m', 'init_mode': 'random', 'epochs': 10,
            'lr_schedule': 'wsd_constant', 'adam_beta2': 0.98,
            'best_metric': 'unguided_illegal_share', 'stop_metric': 'val_loss',
        }
        with tempfile.TemporaryDirectory() as tmp:
            m1 = eckpt.build_model('17m', init_mode='random', seed=1, hub=hub)
            ema1 = eckpt.build_model('17m', init_mode='random', seed=1, hub=hub)
            opt1 = torch.optim.AdamW(m1.parameters(), lr=1e-3, betas=(0.9, 0.98), eps=1e-6)
            # Perform one step to populate optimizer momentum & step state.
            loss = m1(torch.ones((1, 4), dtype=torch.long), torch.ones((1, 4), dtype=torch.long)).logits.sum()
            loss.backward()
            opt1.step()
            opt1.zero_grad(set_to_none=True)

            ts1 = TrainingSelection(best_metric='unguided_illegal_share', stop_metric='val_loss', patience=3)
            res_path = Path(tmp) / 'resume_fused.pt'
            eckpt.save_resume_state(
                res_path, m1, ema1, opt1, ts1, epoch=1, step=1, curves=[], provenance=prov,
            )
            # Simulate a CUDA-saved checkpoint whose param_groups recorded fused=True being loaded on CPU.
            raw = ckpt_io.load_checkpoint(res_path, trusted_objects=True, map_location='cpu')
            for g in raw['optimizer_state_dict']['param_groups']:
                g['fused'] = True
            eckpt.atomic_save_torch(res_path, raw)

            m2 = eckpt.build_model('17m', init_mode='random', seed=2, hub=hub)
            ema2 = eckpt.build_model('17m', init_mode='random', seed=2, hub=hub)
            opt2 = torch.optim.AdamW(m2.parameters(), lr=1e-3, betas=(0.9, 0.98), eps=1e-6)
            ts2 = TrainingSelection(best_metric='unguided_illegal_share', stop_metric='val_loss', patience=3)
            eckpt.load_resume_state(
                res_path, m2, ema2, opt2, ts2, device='cpu', expected_provenance=prov,
            )
            self.assertTrue(all(not g.get('fused', False) for g in opt2.param_groups))
            for st in opt2.state.values():
                if 'step' in st:
                    self.assertEqual(st['step'].device.type, 'cpu')
            # Next step on CPU must succeed cleanly without fused-device mismatch errors.
            loss2 = m2(torch.ones((1, 4), dtype=torch.long), torch.ones((1, 4), dtype=torch.long)).logits.sum()
            loss2.backward()
            opt2.step()

            # Reverse direction: plain (fused=False) saved state reconciled into a fused=True target policy.
            opt_target_fused = torch.optim.AdamW(m2.parameters(), lr=1e-3, betas=(0.9, 0.98), eps=1e-6)
            opt_target_fused.defaults['fused'] = True
            opt_target_fused.load_state_dict(opt1.state_dict())
            for g in opt_target_fused.param_groups:
                g['fused'] = False
            eckpt._reconcile_optimizer_state(opt_target_fused)
            self.assertTrue(all(bool(g.get('fused', False)) for g in opt_target_fused.param_groups))
            for p, st in opt_target_fused.state.items():
                if 'step' in st:
                    self.assertEqual(st['step'].device, p.device)
                    self.assertEqual(st['step'].dtype, torch.float32)

    @unittest.skipUnless(torch.cuda.is_available(), 'requires CUDA')
    def test_load_resume_state_plain_to_fused_adamw_on_cuda(self) -> None:
        hub = FakeHubModelAdapter()
        prov = {
            'scale': '17m', 'init_mode': 'random', 'epochs': 10,
            'lr_schedule': 'wsd_constant', 'adam_beta2': 0.98,
            'best_metric': 'unguided_illegal_share', 'stop_metric': 'val_loss',
        }
        with tempfile.TemporaryDirectory() as tmp:
            m1 = eckpt.build_model('17m', init_mode='random', seed=1, hub=hub)
            ema1 = eckpt.build_model('17m', init_mode='random', seed=1, hub=hub)
            opt1 = torch.optim.AdamW(m1.parameters(), lr=1e-3, betas=(0.9, 0.98), eps=1e-6, fused=False)
            m1(torch.ones((1, 4), dtype=torch.long), torch.ones((1, 4), dtype=torch.long)).logits.sum().backward()
            opt1.step()
            res_path = Path(tmp) / 'plain_to_fused.pt'
            ts1 = TrainingSelection(best_metric='unguided_illegal_share', stop_metric='val_loss', patience=3)
            eckpt.save_resume_state(res_path, m1, ema1, opt1, ts1, epoch=1, step=1, curves=[], provenance=prov)

            dev = torch.device('cuda')
            m2 = eckpt.build_model('17m', init_mode='random', seed=2, hub=hub).to(dev)
            ema2 = eckpt.build_model('17m', init_mode='random', seed=2, hub=hub).to(dev)
            opt2 = torch.optim.AdamW(m2.parameters(), lr=1e-3, betas=(0.9, 0.98), eps=1e-6, fused=True)
            ts2 = TrainingSelection(best_metric='unguided_illegal_share', stop_metric='val_loss', patience=3)
            eckpt.load_resume_state(res_path, m2, ema2, opt2, ts2, device=dev, expected_provenance=prov)
            self.assertTrue(all(bool(g.get('fused', False)) for g in opt2.param_groups))
            for st in opt2.state.values():
                if 'step' in st:
                    self.assertEqual(st['step'].device.type, 'cuda')
                    self.assertEqual(st['step'].dtype, torch.float32)
            m2(torch.ones((1, 4), dtype=torch.long, device=dev), torch.ones((1, 4), dtype=torch.long, device=dev)).logits.sum().backward()
            opt2.step()

    def test_torch_compile_fallback_and_non_mutating_checkpoint_round_trip(self) -> None:
        self.assertEqual(eckpt.resolve_torch_compile(True, torch.device('cpu')), (False, 'eager_fallback_cpu'))
        self.assertEqual(eckpt.resolve_torch_compile(True, torch.device('mps')), (False, 'eager_fallback_mps'))
        self.assertEqual(eckpt.resolve_torch_compile(False, torch.device('cuda')), (False, 'disabled'))

        hub = FakeHubModelAdapter()
        model = eckpt.build_model('17m', init_mode='random', seed=5, global_attn_every_n_layers=1, hub=hub)
        # Default compile_model on CPU safely falls back to eager.
        info_cpu = eckpt.compile_model(model, device=torch.device('cpu'), enabled=True)
        self.assertFalse(info_cpu['compiled'])
        self.assertEqual(info_cpu['reason'], 'eager_fallback_cpu')
        self.assertFalse(eckpt.is_model_compiled(model))

        # Force eager-backend compile on CPU to verify non-mutating handles and unwrapped checkpoints.
        info = eckpt.compile_model(
            model, device=torch.device('cpu'), enabled=True, backend='eager', _allow_non_cuda=True,
        )
        self.assertTrue(info['compiled'])
        self.assertTrue(eckpt.is_model_compiled(model))
        self.assertTrue(all('_orig_mod' not in k for k in model.state_dict()))

        ids = torch.randint(0, 64, (2, 12))
        attn = torch.ones_like(ids)
        idx = torch.tensor([1, 3, 5, 7], dtype=torch.long)
        logits_compiled = eckpt.sparse_slot_logits(model, ids, attn, idx, unpadded=True)
        eckpt.uncompile_model(model)
        self.assertFalse(eckpt.is_model_compiled(model))
        logits_eager = eckpt.sparse_slot_logits(model, ids, attn, idx, unpadded=True)
        self.assertLess(float((logits_compiled - logits_eager).abs().max().item()), 1e-6)

        # Re-compile and verify EMA + resume checkpoint round-trips produce clean unwrapped state dicts.
        eckpt.compile_model(model, device=torch.device('cpu'), enabled=True, backend='eager', _allow_non_cuda=True)
        ema = eckpt.build_model('17m', init_mode='random', seed=5, global_attn_every_n_layers=1, hub=hub)
        eckpt.compile_model(ema, device=torch.device('cpu'), enabled=True, backend='eager', _allow_non_cuda=True)
        opt = torch.optim.AdamW(model.parameters(), lr=1e-3, betas=(0.9, 0.98), eps=1e-6)
        prov = {
            'scale': '17m', 'init_mode': 'random', 'epochs': 5,
            'lr_schedule': 'gidd_cosine', 'adam_beta2': 0.98,
            'best_metric': 'unguided_illegal_share', 'stop_metric': 'val_loss',
            'global_attn_every_n_layers': 1,
        }
        with tempfile.TemporaryDirectory() as tmp:
            ema_path = Path(tmp) / 'compiled_ema.pt'
            res_path = Path(tmp) / 'compiled_resume.pt'
            eckpt.save_ema_checkpoint(
                ema_path, ema, scale='17m', init_mode='random', epoch=2, step=10, best_val_loss=1.23,
                global_attn_every_n_layers=1,
            )
            raw_ema = ckpt_io.load_checkpoint(ema_path, trusted_objects=True, map_location='cpu')
            self.assertTrue(all('_orig_mod' not in k for k in raw_ema['model_state_dict']))
            loaded_ema, _ = eckpt.load_ema_checkpoint(ema_path, expected_scale='17m', hub=hub)
            for k, v in ema.state_dict().items():
                self.assertTrue(torch.equal(loaded_ema.state_dict()[k], v))

            ts = TrainingSelection(best_metric='unguided_illegal_share', stop_metric='val_loss', patience=3)
            eckpt.save_resume_state(res_path, model, ema, opt, ts, epoch=2, step=10, curves=[], provenance=prov)
            raw_res = ckpt_io.load_checkpoint(res_path, trusted_objects=True, map_location='cpu')
            self.assertTrue(all('_orig_mod' not in k for k in raw_res['model_state_dict']))
            self.assertTrue(all('_orig_mod' not in k for k in raw_res['ema_state_dict']))

            m2 = eckpt.build_model('17m', init_mode='random', seed=9, global_attn_every_n_layers=1, hub=hub)
            ema2 = eckpt.build_model('17m', init_mode='random', seed=9, global_attn_every_n_layers=1, hub=hub)
            opt2 = torch.optim.AdamW(m2.parameters(), lr=1e-3, betas=(0.9, 0.98), eps=1e-6)
            ts2 = TrainingSelection(best_metric='unguided_illegal_share', stop_metric='val_loss', patience=3)
            restored = eckpt.load_resume_state(
                res_path, m2, ema2, opt2, ts2, device='cpu', expected_provenance=prov,
            )
            self.assertTrue(restored.resumed)
            self.assertEqual((restored.epoch, restored.step), (2, 10))
        eckpt.uncompile_model(model)
        eckpt.uncompile_model(ema)

    @unittest.skipUnless(importlib.util.find_spec('transformers'), 'transformers is not in code/requirements.txt')
    def test_modernbert_unpadded_sdpa_fast_path_matches_exact_and_has_zero_graph_breaks(self) -> None:
        from transformers import ModernBertConfig, ModernBertForMaskedLM

        for every_n in (1, 3):
            cfg = ModernBertConfig(
                vocab_size=128,
                hidden_size=32,
                intermediate_size=64,
                num_hidden_layers=4,
                num_attention_heads=4,
                max_position_embeddings=64,
                pad_token_id=0,
                eos_token_id=1,
                bos_token_id=2,
                cls_token_id=2,
                sep_token_id=1,
                global_attn_every_n_layers=every_n,
                local_attention=16,
                local_rope_theta=160000.0,
                global_rope_theta=160000.0,
                reference_compile=False,
            )
            cfg._attn_implementation = 'sdpa'
            cfg.layer_types = ['full_attention' if i % every_n == 0 else 'sliding_attention' for i in range(4)]
            m = ModernBertForMaskedLM(cfg).eval()
            eckpt.enforce_model_invariants(m, global_attn_every_n_layers=every_n)
            self.assertTrue(eckpt.supports_unpadded_sdpa_fast_path(m))

            ids = torch.randint(0, 128, (2, 32))
            ones = torch.ones_like(ids)
            h_padded_api = eckpt.backbone_hidden(m, ids, ones, unpadded=False)
            h_fast = eckpt.backbone_hidden(m, ids, ones, unpadded=True)
            self.assertEqual(float((h_padded_api - h_fast).abs().max().item()), 0.0)

            exp = torch._dynamo.explain(eckpt._modernbert_unpadded_hidden)(m, ids)
            self.assertEqual(exp.graph_count, 1)
            self.assertEqual(exp.graph_break_count, 0)
            sdpa_nodes = [
                n for n in exp.graphs[0].graph.nodes if 'scaled_dot_product_attention' in str(n.target)
            ]
            self.assertEqual(len(sdpa_nodes), 4)
            if every_n == 1:
                self.assertTrue(all(n.kwargs.get('attn_mask') is None for n in sdpa_nodes))

            # Non-SDPA attention implementations must NOT take the unpadded SDPA fast path.
            m.config._attn_implementation = 'eager'
            self.assertFalse(eckpt.supports_unpadded_sdpa_fast_path(m))

    def test_compiled_model_registry_releases_model_on_gc_without_explicit_uncompile(self) -> None:
        import gc
        import weakref

        model = TinyModernBertForMaskedLM(vocab_size=64, dim=16)
        ref = weakref.ref(model)
        info = eckpt.compile_model(model, device=torch.device('cpu'), backend='eager', _allow_non_cuda=True)
        self.assertTrue(info['compiled'])
        self.assertTrue(eckpt.is_model_compiled(model))
        ids = torch.randint(0, 64, (2, 8))
        out = eckpt.backbone_hidden(model, ids, torch.ones_like(ids), unpadded=False)
        self.assertEqual(tuple(out.shape), (2, 8, 16))
        del out, model
        gc.collect()
        self.assertIsNone(ref())
        self.assertEqual(len(eckpt._COMPILED_MODEL_HANDLES), 0)

    def test_transformers_v5_rope_parameters_and_attention_type_invariants(self) -> None:
        v5_cfg = types.SimpleNamespace(
            _attn_implementation='sdpa',
            num_hidden_layers=3,
            global_attn_every_n_layers=1,
            layer_types=['full_attention', 'full_attention', 'full_attention'],
            rope_parameters={
                'sliding_attention': {'rope_type': 'default', 'rope_theta': 160000.0},
                'full_attention': {'rope_type': 'default', 'rope_theta': 160000.0},
            },
        )
        layers = [types.SimpleNamespace(attention_type='full_attention') for _ in range(3)]
        v5_model = types.SimpleNamespace(config=v5_cfg, model=types.SimpleNamespace(layers=layers), use_kernels=True)
        eckpt.enforce_model_invariants(v5_model, global_attn_every_n_layers=1)
        self.assertFalse(v5_model.use_kernels)

        bad_layer = types.SimpleNamespace(
            config=v5_cfg,
            model=types.SimpleNamespace(
                layers=[
                    types.SimpleNamespace(attention_type='full_attention'),
                    types.SimpleNamespace(attention_type='sliding_attention'),
                    types.SimpleNamespace(attention_type='full_attention'),
                ]
            ),
        )
        with self.assertRaisesRegex(RuntimeError, 'attention_type'):
            eckpt.enforce_model_invariants(bad_layer, global_attn_every_n_layers=1)

        bad_rope_cfg = types.SimpleNamespace(
            _attn_implementation='sdpa',
            num_hidden_layers=3,
            global_attn_every_n_layers=1,
            layer_types=['full_attention', 'full_attention', 'full_attention'],
            rope_parameters={
                'sliding_attention': {'rope_type': 'default', 'rope_theta': 10000.0},
                'full_attention': {'rope_type': 'default', 'rope_theta': 160000.0},
            },
        )
        bad_rope_model = types.SimpleNamespace(config=bad_rope_cfg, model=types.SimpleNamespace(layers=layers))
        with self.assertRaisesRegex(ValueError, 'local_rope_theta'):
            eckpt.enforce_model_invariants(bad_rope_model, global_attn_every_n_layers=1)

    def test_compile_model_routes_no_grad_eval_to_dedicated_static_eval_handle(self) -> None:
        torch.manual_seed(6243)
        model = TinyModernBertForMaskedLM(
            vocab_size=64,
            dim=16,
            config=types.SimpleNamespace(
                model_type='modernbert',
                _attn_implementation='sdpa',
                num_hidden_layers=3,
                layer_types=['full_attention', 'full_attention', 'full_attention'],
            ),
        )
        orig_fwd = model.model.forward
        model.model.forward = lambda input_ids, attention_mask=None: orig_fwd(
            input_ids,
            torch.ones_like(input_ids) if (attention_mask is None or isinstance(attention_mask, dict)) else attention_mask,
        )  # type: ignore[method-assign]
        x = torch.randint(0, 64, (2, 12), dtype=torch.long)
        attn = torch.ones_like(x)

        eager_out = eckpt.backbone_hidden(model, x, attn, unpadded=True)
        info = eckpt.compile_model(
            model, device=torch.device('cpu'), enabled=True, backend='eager', _allow_non_cuda=True,
        )
        self.assertTrue(info['compiled'])
        try:
            handle = eckpt._COMPILED_MODEL_HANDLES[model]
            self.assertIsNot(handle.eval_backbone_unpadded, handle.backbone_unpadded)
            self.assertIsNot(handle.eval_backbone_masked, handle.backbone_masked)

            called: list[str] = []
            orig_eval_unpad = handle.eval_backbone_unpadded
            orig_train_unpad = handle.backbone_unpadded
            orig_eval_masked = handle.eval_backbone_masked
            orig_train_masked = handle.backbone_masked
            spy_handle = eckpt._CompiledModelHandles(
                backbone_unpadded=lambda b, inp: (called.append('train_unpad'), orig_train_unpad(b, inp))[1],
                backbone_masked=lambda b, inp, am: (called.append('train_masked'), orig_train_masked(b, inp, am))[1],
                eval_backbone_unpadded=lambda b, inp: (called.append('eval_unpad'), orig_eval_unpad(b, inp))[1],
                eval_backbone_masked=lambda b, inp, am: (called.append('eval_masked'), orig_eval_masked(b, inp, am))[1],
                chunk_head_ce=handle.chunk_head_ce,
                mode=handle.mode,
                compile_lm_head_chunk=handle.compile_lm_head_chunk,
            )
            eckpt._COMPILED_MODEL_HANDLES[model] = spy_handle

            with torch.no_grad():
                eval_out = eckpt.backbone_hidden(model, x, attn, unpadded=True)
                eval_masked_out = eckpt.backbone_hidden(model, x, attn, unpadded=False)
            with torch.enable_grad():
                train_out = eckpt.backbone_hidden(model, x, attn, unpadded=True)
                train_masked_out = eckpt.backbone_hidden(model, x, attn, unpadded=False)

            self.assertEqual(called, ['eval_unpad', 'eval_masked', 'train_unpad', 'train_masked'])
            self.assertTrue(torch.allclose(eval_out, eager_out, atol=1e-6))
            self.assertTrue(torch.allclose(eval_masked_out, eager_out, atol=1e-6))
            self.assertTrue(torch.allclose(train_out.detach(), eager_out, atol=1e-6))
            self.assertTrue(torch.allclose(train_masked_out.detach(), eager_out, atol=1e-6))
        finally:
            eckpt.uncompile_model(model)
            if hasattr(torch, '_dynamo'):
                torch._dynamo.reset()

        # On CPU/MPS without _allow_non_cuda, compile_model must fall back cleanly to eager.
        cpu_info = eckpt.compile_model(model, device=torch.device('cpu'), enabled=True)
        self.assertFalse(cpu_info['compiled'])
        self.assertEqual(cpu_info['reason'], 'eager_fallback_cpu')



class _SmallNet(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.proj = nn.Linear(6, 6)
        self.norm = nn.LayerNorm(6)


def _precision_after_steps(mode: str, seed: int, n_steps: int) -> tuple[nn.Module, eprec.WeightPrecision, nn.Module]:
    torch.manual_seed(seed)
    model = _SmallNet()
    precision = eprec.build_weight_precision(model, mode=mode, lr=1e-2, weight_decay=0.1, seed=seed)
    ema = precision.build_ema_model()
    gen = torch.Generator().manual_seed(77)
    for step in range(1, n_steps + 1):
        for param in model.parameters():
            param.grad = torch.randn(param.shape, generator=gen).to(param.dtype)
        precision.clip_grad_norm(1.0)
        precision.step()
        precision.zero_grad()
        precision.update_ema(ema, step=step, decay=0.9)
    return model, precision, ema


class WeightsModeResumeStateTest(unittest.TestCase):
    """`save_resume_state` / `load_resume_state` with a `WeightPrecision` in place of the optimizer (`#629`)."""

    PROV: ClassVar[dict[str, str]] = {'scale': '17m', 'init_mode': 'random'}

    def _save(self, path: Path, model: nn.Module, ema: nn.Module, optimizer: Any) -> None:
        eckpt.save_resume_state(
            path, model, ema, optimizer, EarlyStopper(patience=3), epoch=1, step=2, curves=[], provenance=self.PROV,
        )

    def _load(self, path: Path, model: nn.Module, ema: nn.Module, optimizer: Any) -> eckpt.ResumeState:
        return eckpt.load_resume_state(
            path, model, ema, optimizer, EarlyStopper(patience=3), device='cpu', expected_provenance=self.PROV,
        )

    def test_round_trip_restores_true_weights_and_optimizer_state_in_every_mode(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            for mode in eprec.WEIGHTS_MODES:
                with self.subTest(mode=mode):
                    path = Path(tmp) / f'{mode}_resume.pt'
                    model, precision, ema = _precision_after_steps(mode, seed=1, n_steps=2)
                    self._save(path, model, ema, precision)
                    raw = ckpt_io.load_checkpoint(path, trusted_objects=True, map_location='cpu')
                    self.assertEqual(raw['weights_mode'], mode)
                    self.assertEqual('precision_state' in raw, mode != 'fp32')
                    self.assertEqual('optimizer_state_dict' in raw, mode == 'fp32')
                    resumed_model, resumed, resumed_ema = _precision_after_steps(mode, seed=9, n_steps=0)
                    self.assertTrue(self._load(path, resumed_model, resumed_ema, resumed).resumed)
                    for key, value in precision.float32_state_dict().items():
                        self.assertTrue(torch.equal(value, resumed.float32_state_dict()[key]), key)
                    for key, value in ema.state_dict().items():
                        self.assertTrue(torch.equal(value, resumed_ema.state_dict()[key]), key)
                    # The EMA is saved as float32 (bf16_full's bfloat16 EMA upcast exactly) and comes back in the
                    # mode's own EMA dtype.
                    self.assertTrue(all(v.dtype == torch.float32 for v in raw['ema_state_dict'].values()))
                    self.assertTrue(all(p.dtype == precision.ema_dtype for p in resumed_ema.parameters()))
                    for net, prec in ((model, precision), (resumed_model, resumed)):
                        gen = torch.Generator().manual_seed(5)
                        for param in net.parameters():
                            param.grad = torch.randn(param.shape, generator=gen).to(param.dtype)
                        prec.step()
                    for key, value in model.state_dict().items():
                        self.assertTrue(torch.equal(value, resumed_model.state_dict()[key]), key)

    def test_cross_mode_raises_and_fp32_files_stay_compatible_with_plain_optimizers(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            sr_path, fp32_path, plain_path = (Path(tmp) / f'{n}.pt' for n in ('sr', 'fp32', 'plain'))
            self._save(sr_path, *_reorder(_precision_after_steps('bf16_sr', seed=1, n_steps=1)))
            for target in ('fp32', 'bf16_master', 'bf16_nearest', 'bf16_full'):
                model, precision, ema = _precision_after_steps(target, seed=2, n_steps=0)
                with self.subTest(target=target), self.assertRaisesRegex(ValueError, 'weights_mode'):
                    self._load(sr_path, model, ema, precision)
            plain_model = _SmallNet()
            with self.assertRaisesRegex(ValueError, 'weights_mode'):
                self._load(sr_path, plain_model, _SmallNet(), _pre_629_adamw(plain_model))

            # A file written through the fp32 precision object loads into a plain AdamW (pre-#629 reader) ...
            self._save(fp32_path, *_reorder(_precision_after_steps('fp32', seed=1, n_steps=2)))
            plain_model = _SmallNet()
            plain_opt = _pre_629_adamw(plain_model)
            self._load(fp32_path, plain_model, _SmallNet(), plain_opt)
            self.assertEqual(len(plain_opt.state), 2 * 2)
            # ... and a pre-#629 file (plain AdamW, no weights_mode key) loads into the fp32 precision object.
            self._save(plain_path, plain_model, _SmallNet(), plain_opt)
            self.assertNotIn('weights_mode', ckpt_io.load_checkpoint(plain_path, trusted_objects=True, map_location='cpu'))
            model, precision, ema = _precision_after_steps('fp32', seed=3, n_steps=0)
            self._load(plain_path, model, ema, precision)
            assert precision.optimizer is not None
            self.assertEqual(len(precision.optimizer.state), 2 * 2)
            model, precision, ema = _precision_after_steps('bf16_master', seed=3, n_steps=0)
            with self.assertRaisesRegex(ValueError, 'weights_mode'):
                self._load(plain_path, model, ema, precision)


def _pre_629_adamw(model: _SmallNet) -> torch.optim.AdamW:
    """The two-group AdamW `ettin_mdlm_train.build_optimizer` builds for `_SmallNet` (decay, no decay)."""
    return torch.optim.AdamW(
        [
            {'params': [model.proj.weight], 'weight_decay': 0.1},
            {'params': [model.proj.bias, model.norm.weight, model.norm.bias], 'weight_decay': 0.0},
        ],
        lr=1e-2, betas=(0.9, 0.98), eps=1e-6,
    )


def _reorder(built: tuple[nn.Module, eprec.WeightPrecision, nn.Module]) -> tuple[nn.Module, nn.Module, Any]:
    """`(model, precision, ema)` -> `(model, ema, precision)`, the `save_resume_state` argument order."""
    model, precision, ema = built
    return model, ema, precision


if __name__ == '__main__':
    unittest.main()
