"""CPU-only unit tests for the general Modal CUDA runner for Ettin MDLM training (`ettin_mdlm_modal.py`)."""
from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

_SCRIPTS_DIR = str(Path(__file__).resolve().parent)
if _SCRIPTS_DIR not in sys.path:
    sys.path.insert(0, _SCRIPTS_DIR)

import ettin_mdlm_modal as mod


def _sample_receipt(
    *,
    passed: bool = True,
    gpu_name: str = 'NVIDIA L4',
    scale: str = '17m',
    global_batch: int = 256,
    micro_batch: int = 256,
    val_batch: int = 256,
    legality_batch: int = 64,
    guided_legality_mode: str = 'off',
    global_attn_every_n_layers: int = 1,
    compile_model: bool = True,
    ce_chunk_tokens: int = 2048,
    target_vram_frac: float = 0.85,
    legality_teams_cap: int = 64,
) -> dict:
    return {
        'passed': passed,
        'gpu_name': gpu_name,
        'scale': scale,
        'global_attn_every_n_layers': global_attn_every_n_layers,
        'compile_model': compile_model,
        'ce_chunk_tokens': ce_chunk_tokens,
        'guided_legality_mode': guided_legality_mode,
        'recommended_batches': {
            'passed': passed,
            'gpu_name': gpu_name,
            'global_batch': global_batch,
            'micro_batch': micro_batch,
            'val_batch': val_batch,
            'legality_batch': legality_batch,
            'target_vram_frac': target_vram_frac,
            'legality_teams_cap': legality_teams_cap,
            'peak_vram_pct': 48.1,
        },
        'sample_previews': [{'ask': 0.33}, {'ask': 0.53}, {'ask': 0.67}],
    }


class TestEttinMdlmModal(unittest.TestCase):
    def test_preflight_receipt_filename_separates_batch_and_guided_mode(self) -> None:
        f128 = mod.preflight_receipt_filename('17m', 128, 'off')
        f256 = mod.preflight_receipt_filename('17m', 256, 'off')
        f256_ev = mod.preflight_receipt_filename('17m', 256, 'every')
        self.assertNotEqual(f128, f256)
        self.assertNotEqual(f256, f256_ev)
        self.assertTrue(f256.endswith('.json'))

    def test_receipt_matches_spec_checks_all_compatibility_fields(self) -> None:
        spec = mod.ModalRunSpec(
            run_name='enc_mdlm_full_17m_b256_lr424e4',
            global_batch=256,
            guided_legality_mode='off',
            global_attn_every_n_layers=1,
            compile_model=True,
            ce_chunk_tokens=2048,
            target_vram_frac=0.85,
            unguided_legality_teams=64,
        )
        self.assertTrue(mod.receipt_matches_spec(_sample_receipt(), spec, gpu_name='NVIDIA L4'))
        self.assertFalse(mod.receipt_matches_spec(_sample_receipt(passed=False), spec, gpu_name='NVIDIA L4'))
        self.assertFalse(mod.receipt_matches_spec(_sample_receipt(gpu_name='NVIDIA A10G'), spec, gpu_name='NVIDIA L4'))
        self.assertFalse(mod.receipt_matches_spec(_sample_receipt(global_batch=128), spec, gpu_name='NVIDIA L4'))
        self.assertFalse(
            mod.receipt_matches_spec(_sample_receipt(guided_legality_mode='every'), spec, gpu_name='NVIDIA L4')
        )
        self.assertFalse(mod.receipt_matches_spec(_sample_receipt(compile_model=False), spec, gpu_name='NVIDIA L4'))
        self.assertFalse(mod.receipt_matches_spec(_sample_receipt(ce_chunk_tokens=1024), spec, gpu_name='NVIDIA L4'))
        self.assertFalse(
            mod.receipt_matches_spec(_sample_receipt(target_vram_frac=0.75), spec, gpu_name='NVIDIA L4')
        )

    def test_build_preflight_cmd_forwards_all_relevant_flags(self) -> None:
        spec = mod.ModalRunSpec(
            run_name='enc_mdlm_full_17m_b256_lr3e4',
            global_batch=256,
            guided_legality_mode='off',
            global_attn_every_n_layers=1,
            compile_model=True,
            ce_chunk_tokens=2048,
            target_vram_frac=0.85,
            legality_teams=64,
            unguided_legality_teams=64,
        )
        cmd = mod.build_preflight_cmd(spec, out_dir='/vol/test/preflight')
        self.assertTrue(cmd[2].endswith('ettin_mdlm_preflight.py'))
        self.assertEqual(cmd[cmd.index('--mode') + 1], 'cuda-preflight')
        self.assertEqual(cmd[cmd.index('--global-batch') + 1], '256')
        self.assertEqual(cmd[cmd.index('--guided-legality-mode') + 1], 'off')
        self.assertEqual(cmd[cmd.index('--target-vram-frac') + 1], '0.85')
        self.assertIn('--compile', cmd)
        self.assertEqual(cmd[cmd.index('--ce-chunk-tokens') + 1], '2048')
        self.assertEqual(cmd[cmd.index('--global-attn-every-n-layers') + 1], '1')

    def test_build_train_cmd_uses_vram_receipt_and_scaling_flags(self) -> None:
        spec = mod.ModalRunSpec(
            run_name='enc_mdlm_full_17m_b256_lr424e4',
            reader_name='Sqrt-scaled 4.24e-4, batch 256 (enc_mdlm_full_17m_b256_lr424e4)',
            epochs=80,
            stop_after_epoch=20,
            global_batch=256,
            peak_lr=4.24e-4,
            min_lr=4.24e-4,
            lr_schedule='wsd_constant',
            warmup_steps=500,
            ema_decay=0.998,
            patience=0,
            guided_legality_mode='off',
            wandb_group='ettin-17m-batch256-625',
        )
        rec = _sample_receipt()['recommended_batches']
        cmd = mod.build_train_cmd(
            spec,
            out_dir='/vol/ettin_17m_batch256_625/enc_mdlm_full_17m_b256_lr424e4',
            receipt_path='/vol/ettin_17m_batch256_625/preflight/cuda_preflight_17m_b256_guided_off.json',
            recommended_batches=rec,
        )
        self.assertTrue(cmd[2].endswith('ettin_mdlm_train.py'))
        self.assertEqual(cmd[cmd.index('--global-batch') + 1], '256')
        self.assertEqual(cmd[cmd.index('--micro-batch') + 1], '256')
        self.assertEqual(cmd[cmd.index('--val-batch') + 1], '256')
        self.assertEqual(cmd[cmd.index('--legality-batch') + 1], '64')
        self.assertTrue(cmd[cmd.index('--vram-receipt') + 1].endswith('cuda_preflight_17m_b256_guided_off.json'))
        self.assertIn('--no-auto-batch', cmd)
        self.assertEqual(cmd[cmd.index('--peak-lr') + 1], '0.000424')
        self.assertEqual(cmd[cmd.index('--min-lr') + 1], '0.000424')
        self.assertEqual(cmd[cmd.index('--warmup-steps') + 1], '500')
        self.assertEqual(cmd[cmd.index('--ema-decay') + 1], '0.998')
        self.assertEqual(cmd[cmd.index('--stop-after-epoch') + 1], '20')
        self.assertEqual(cmd[cmd.index('--guided-legality-mode') + 1], 'off')
        self.assertEqual(cmd[cmd.index('--unguided-decoding-order') + 1], 'random')
        self.assertEqual(cmd[cmd.index('--best-metric') + 1], 'unguided_illegal_share')
        self.assertEqual(cmd[cmd.index('--wandb-mode') + 1], 'offline')
        self.assertEqual(cmd[cmd.index('--wandb-group') + 1], 'ettin-17m-batch256-625')
        self.assertIn('--resume', cmd)

    def test_build_train_cmd_falls_back_to_auto_batch_without_receipt_and_handles_smoke(self) -> None:
        spec = mod.ModalRunSpec(
            run_name='enc_mdlm_smoke',
            global_batch=256,
            smoke=True,
        )
        cmd = mod.build_train_cmd(spec, out_dir='/vol/test/smoke')
        self.assertIn('--auto-batch', cmd)
        self.assertNotIn('--vram-receipt', cmd)
        self.assertIn('--smoke', cmd)
        self.assertEqual(cmd[cmd.index('--epochs') + 1], '1')
        self.assertEqual(cmd[cmd.index('--wandb-mode') + 1], 'disabled')
        self.assertNotIn('--stop-after-epoch', cmd)

    def test_load_specs_file_merges_shared_defaults(self) -> None:
        payload = {
            'shared': {
                'vol_subdir': 'ettin_17m_batch256_625',
                'epochs': 80,
                'stop_after_epoch': 20,
                'lr_schedule': 'wsd_constant',
                'wandb_group': 'ettin-17m-batch256-625',
            },
            'arms': [
                {
                    'run_name': 'enc_mdlm_full_17m_b128_lr3e4',
                    'reader_name': 'Control 3e-4, batch 128',
                    'global_batch': 128,
                    'peak_lr': 3e-4,
                    'min_lr': 3e-4,
                    'warmup_steps': 1000,
                    'ema_decay': 0.999,
                },
                {
                    'run_name': 'enc_mdlm_full_17m_b256_lr424e4',
                    'reader_name': 'Sqrt-scaled 4.24e-4, batch 256',
                    'global_batch': 256,
                    'peak_lr': 4.24e-4,
                    'min_lr': 4.24e-4,
                    'warmup_steps': 500,
                    'ema_decay': 0.998,
                },
            ],
        }
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / 'specs.json'
            p.write_text(json.dumps(payload))
            specs = mod.load_specs_file(p)
        self.assertEqual(len(specs), 2)
        self.assertEqual(specs[0].vol_subdir, 'ettin_17m_batch256_625')
        self.assertEqual(specs[0].global_batch, 128)
        self.assertEqual(specs[0].warmup_steps, 1000)
        self.assertEqual(specs[0].ema_decay, 0.999)
        self.assertEqual(specs[1].global_batch, 256)
        self.assertAlmostEqual(specs[1].peak_lr, 4.24e-4)
        self.assertEqual(specs[1].warmup_steps, 500)
        self.assertEqual(specs[1].ema_decay, 0.998)

    def test_load_specs_file_rejects_unknown_keys(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / 'bad.json'
            p.write_text(json.dumps({'arms': [{'run_name': 'a', 'bogus_flag': 123}]}))
            with self.assertRaisesRegex(ValueError, 'Unknown ModalRunSpec fields'):
                mod.load_specs_file(p)

    def test_build_container_env_sets_expandable_segments_and_hf_cache(self) -> None:
        env = mod.build_container_env(base_env={'PATH': '/usr/bin'})
        self.assertEqual(env['PYTORCH_CUDA_ALLOC_CONF'], 'expandable_segments:True')
        self.assertEqual(env['HF_HOME'], mod.HF_CACHE)
        self.assertEqual(env['PYTHONUNBUFFERED'], '1')
        self.assertEqual(env['HF_HUB_DISABLE_XET'], '1')

    def test_build_train_cmd_validates_against_real_trainer_parser_and_config(self) -> None:
        import ettin_mdlm_launch as elaunch
        import ettin_mdlm_train as etrain

        parser = etrain.build_arg_parser()
        rec = _sample_receipt()['recommended_batches']
        for smoke in (False, True):
            spec = mod.ModalRunSpec(
                run_name='enc_mdlm_full_17m_b256_lr424e4',
                reader_name='Sqrt-scaled 4.24e-4, batch 256',
                epochs=80,
                stop_after_epoch=20,
                global_batch=256,
                peak_lr=4.24e-4,
                min_lr=4.24e-4,
                warmup_steps=500,
                ema_decay=0.998,
                guided_legality_mode='off',
                smoke=smoke,
            )
            cmd = mod.build_train_cmd(
                spec,
                out_dir='/vol/test/run',
                receipt_path='/vol/test/receipt.json',
                recommended_batches=rec,
            )
            parsed = parser.parse_args(cmd[3:])
            cfg = elaunch.TrainConfig.from_args(parsed, device_type='cuda')
            self.assertEqual(cfg.global_batch, 256)
            self.assertEqual(cfg.micro_batch, 256)
            self.assertEqual(cfg.guided_legality_mode, 'off')
            self.assertIsNone(cfg.guided_legality_every)

    def test_weights_mode_is_forwarded_only_when_not_fp32_and_parses_in_the_trainer(self) -> None:
        import ettin_mdlm_launch as elaunch
        import ettin_mdlm_train as etrain

        self.assertIn('ettin_mdlm_precision.py', mod.SCRIPT_FILES)
        default_cmd = mod.build_train_cmd(mod.ModalRunSpec(run_name='arm_fp32'), out_dir='/vol/test/fp32')
        self.assertNotIn('--weights-mode', default_cmd)
        self.assertIn('--amp-bf16', default_cmd)
        for mode in ('bf16_sr', 'bf16_master', 'bf16_nearest', 'bf16_full'):
            spec = mod.spec_from_mapping({'run_name': f'arm_{mode}', 'weights_mode': mode})
            cmd = mod.build_train_cmd(spec, out_dir=f'/vol/test/{mode}')
            self.assertEqual(cmd[cmd.index('--weights-mode') + 1], mode)
            self.assertIn('--amp-bf16', cmd)
            cfg = elaunch.TrainConfig.from_args(etrain.build_arg_parser().parse_args(cmd[3:]), device_type='cuda')
            self.assertEqual(cfg.weights_mode, mode)
            self.assertTrue(cfg.amp_bf16)

    def test_masked_token_selection_is_forwarded_only_when_not_default_and_parses_in_the_trainer(self) -> None:
        import ettin_mdlm_launch as elaunch
        import ettin_mdlm_objective as eobj
        import ettin_mdlm_profile_modal as eprof_modal
        import ettin_mdlm_train as etrain

        self.assertEqual(mod.MASKED_TOKEN_SELECTIONS, eobj.MASKED_TOKEN_SELECTIONS)
        self.assertEqual(eprof_modal.MASKED_TOKEN_SELECTIONS, eobj.MASKED_TOKEN_SELECTIONS)
        with self.assertRaisesRegex(ValueError, 'masked_token_selection'):
            mod.spec_from_mapping({'run_name': 'typo', 'masked_token_selection': 'all-slots'})

        default_cmd = mod.build_train_cmd(mod.ModalRunSpec(run_name='arm_nonzero'), out_dir='/vol/test/nonzero')
        self.assertNotIn('--masked-token-selection', default_cmd)
        default_cfg = elaunch.TrainConfig.from_args(
            etrain.build_arg_parser().parse_args(default_cmd[3:]), device_type='cuda',
        )
        self.assertEqual(default_cfg.masked_token_selection, 'nonzero')
        for selection in ('all_slots', 'host_noise'):
            spec = mod.spec_from_mapping({'run_name': f'arm_{selection}', 'masked_token_selection': selection})
            cmd = mod.build_train_cmd(spec, out_dir=f'/vol/test/{selection}')
            self.assertEqual(cmd[cmd.index('--masked-token-selection') + 1], selection)
            cfg = elaunch.TrainConfig.from_args(etrain.build_arg_parser().parse_args(cmd[3:]), device_type='cuda')
            self.assertEqual(cfg.masked_token_selection, selection)


if __name__ == '__main__':
    unittest.main()
