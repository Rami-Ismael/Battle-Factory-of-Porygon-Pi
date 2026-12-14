"""CPU-only CI test suite for `code/src/team_codec.py` and its cross-module parity contracts."""
from __future__ import annotations

import json
import random
import sys
import tarfile
import tempfile
import unittest
from pydantic import ValidationError
from pathlib import Path
from types import MappingProxyType

import numpy as np

_SCRIPTS_DIR = str(Path(__file__).resolve().parent)
_SRC_DIR = str(Path(__file__).resolve().parents[1] / 'src')
for _d in (_SCRIPTS_DIR, _SRC_DIR):
    if _d not in sys.path:
        sys.path.insert(0, _d)

import build_ettin_colab_bundle as colab_bundle
import gpu_speed_probe_modal
import heldout
import inplace_prompt_fill_modal
import inplace_prompt_grid as ipg
import inplace_prompt_redraw_modal
import mask_paste
import masked_lora_modal
import masked_lora_trainer as lora_t
import matchup_cache_metrics as cache_metrics
import matchup_db as mdb
import olmo_sweep_521_benchmark as olmo_bench
import olmo_sweep_521_modal
import run_olmo_sweep_521_colab
import team_codec
from team_codec import PokemonSlot

CODE_DIR = Path(__file__).resolve().parents[1]
EXAMPLE_TEAM_FILE = CODE_DIR / 'data/inplace-example-team.json'
NATS_CHECK_FILE = CODE_DIR / 'data/nats_check_1024.npz'

# Independent golden digests recorded directly from pre-refactor HEAD (`matchup_db` + `heldout` + `corpus`)
# so a planted bug in `team_codec.py` cannot pass self-referential parity checks.
GOLDEN_PASTES: dict[str, dict[str, object]] = {
    'tera_ivs_nick_gender': {
        'paste': (
            'Big Cat (Incineroar) (M) @ Sitrus Berry\n'
            'Ability: Intimidate\n'
            'Level: 50\n'
            'Tera Type: Ghost\n'
            'EVs: 244 HP / 4 Atk / 76 Def / 156 SpD / 28 Spe\n'
            'Quirky Nature\n'
            'IVs: 0 SpA / 31 Spe\n'
            '- Fake Out\n'
            '- Flare Blitz\n'
            '- Parting Shot\n'
            '- Knock Off\n\n'
            'Amoonguss (F)\n'
            'Ability: Regenerator\n'
            'Level: 50\n'
            'EVs: 236 HP / 156 Def / 116 SpD\n'
            'Relaxed Nature\n'
            'IVs: 0 Atk / 0 Spe\n'
            '- Spore\n'
            '- Rage Powder\n'
            '- Pollen Puff\n'
            '- Protect\n'
        ),
        'canon_hash': 'fcfe900192a7277dad39e63111d486590ef6768a60ee319d5a943c5b834b66d3',
        'grid_hash': '8b78124a9515cad3ba960b9cc9c71ed267981a2f',
        'species_keys': ('amoonguss,incineroar', 'amoonguss,incineroar'),
    },
    'fake_nickname_parens': {
        'paste': (
            'Bob (the builder) @ Sitrus Berry\n'
            'Ability: Intimidate\n'
            'Level: 50\n'
            'EVs: 4 HP / 252 Atk\n'
            'Adamant Nature\n'
            '- Protect\n'
            '- Flare Blitz\n'
        ),
        'canon_hash': '617aac1d788152243c516e7cbeac1f76bacf5b50f88017f1b3d0c7b06112e151',
        'grid_hash': '712cf4d6cfc697578b08a9434c8aa241c7eee1ee',
        'species_keys': ('bobthebuilder', 'bobthebuilder'),
    },
    'no_blank_lines': {
        'paste': (
            'Incineroar @ Sitrus Berry\n'
            'Ability: Intimidate\n'
            'Level: 50\n'
            'EVs: 4 HP / 252 Atk\n'
            'Adamant Nature\n'
            '- Fake Out\n'
            '- Flare Blitz\n'
            'Amoonguss @ Rocky Helmet\n'
            'Ability: Regenerator\n'
            'Level: 50\n'
            'EVs: 252 HP / 252 Def\n'
            'Bold Nature\n'
            '- Spore\n'
            '- Protect\n'
        ),
        'canon_hash': '795aba31c5a4ed893fdc20fea91c75b4549a8b0a9a219d248f54c74a0bd57462',
        'grid_hash': '230d30fd8c608a3091ed8459136f1729958af0c5',
        'species_keys': ('amoonguss,incineroar', 'amoonguss,incineroar'),
    },
    'five_moves': {
        'paste': (
            'Incineroar @ Sitrus Berry\n'
            'Ability: Intimidate\n'
            'Level: 50\n'
            'Adamant Nature\n'
            '- Will-O-Wisp\n'
            '- Protect\n'
            '- Parting Shot\n'
            '- Knock Off\n'
            '- Fake Out\n'
        ),
        'canon_hash': '0a3b4a85b0e071382bc233e898884cd593b00167c0b90fba809faece0585f6ff',
        'grid_hash': '97a54440dcffb47947a96b141367218c63db53c4',
        'species_keys': ('incineroar', 'incineroar'),
    },
    'type_null': {
        'paste': (
            'Type: Null @ Eviolite\n'
            'Ability: Battle Armor\n'
            'Level: 50\n'
            'Adamant Nature\n'
            '- Protect\n'
            '- Return\n'
        ),
        'canon_hash': 'f359760fa8775d585b793c750ea7ef9f9a322a0fae5c92d2b70441e55e4f0e78',
        'grid_hash': '483b344b9bb5cc1f6e0c96a3e5008a180ae17758',
        'species_keys': ('typenull', 'typenull'),
    },
}


class TestIdentifierAndSlotModel(unittest.TestCase):
    def test_to_id_ascii_and_cross_module_wiring(self) -> None:
        cases = [
            ('Flabébé', 'flabb'),
            ('Farfetch’d-Galar', 'farfetchdgalar'),
            ('Chi-Yu', 'chiyu'),
            ('Porygon-Z', 'porygonz'),
            ('Type: Null', 'typenull'),
            ('  Mr. Mime-Galar  ', 'mrmimegalar'),
            ('', ''),
            (None, ''),
        ]
        for raw, expected in cases:
            self.assertEqual(team_codec.to_id(raw), expected)
            self.assertEqual(olmo_bench.to_id(raw), expected)
            self.assertEqual(heldout._norm(raw), expected)
            self.assertEqual(mdb._norm(raw), expected)
            self.assertEqual(lora_t._norm_field(raw), expected)
            if raw is not None:
                self.assertEqual(ipg.to_id(raw), expected)

    def test_normalize_nature_folds_all_five_neutrals(self) -> None:
        for neutral in ('Bashful', 'Docile', 'Hardy', 'Quirky', 'Serious', '  quirky  '):
            self.assertEqual(team_codec.normalize_nature(neutral), 'serious')
            self.assertEqual(team_codec.normalize_nature(neutral, display=True), 'Serious')
        self.assertEqual(team_codec.normalize_nature('Adamant'), 'adamant')
        self.assertEqual(team_codec.normalize_nature('  Timid '), 'timid')
        self.assertEqual(team_codec.normalize_nature('  Timid ', display=True), 'Timid')

    def test_pokemon_slot_is_frozen_hashable_defensive_and_normalizes_ivs(self) -> None:
        raw_stats = {'Atk': 4}
        proxy_stats = MappingProxyType(raw_stats)
        slot_a = PokemonSlot(
            species='Incineroar',
            item='Sitrus Berry',
            ability='Intimidate',
            nature='Careful',
            moves=('Fake Out', 'Flare Blitz'),
            stats=proxy_stats,
            ivs={'HP': 31, 'Atk': 31, 'Def': 31, 'SpA': 31, 'SpD': 31, 'Spe': 31},
            slot=1,
        )
        raw_stats['Atk'] = 252
        self.assertEqual(slot_a.stats['Atk'], 4)
        self.assertEqual(slot_a.stats['HP'], 0)
        self.assertEqual(list(slot_a.stats), list(team_codec.STATS))
        self.assertEqual(slot_a.stats, {'HP': 0, 'Atk': 4, 'Def': 0, 'SpA': 0, 'SpD': 0, 'Spe': 0})
        self.assertNotEqual(slot_a.stats, 'not-a-mapping')
        self.assertIn('FrozenIntMap', repr(slot_a.stats))
        self.assertEqual(slot_a.to_mask_lab_dict()['statPoints']['HP'], 0)

        slot_b = PokemonSlot(
            species='Incineroar',
            item='Sitrus Berry',
            ability='Intimidate',
            nature='Careful',
            moves=('Fake Out', 'Flare Blitz'),
            stats={'Atk': 4},
            ivs={},
            slot=6,
        )
        self.assertEqual(slot_a, slot_b)
        self.assertEqual(hash(slot_a), hash(slot_b))
        self.assertEqual(len({slot_a, slot_b}), 1)

        with self.assertRaises(ValidationError):
            slot_a.species = 'Rillaboom'  # type: ignore[misc]
        dumped = slot_a.model_dump()
        self.assertIsInstance(dumped['stats'], dict)
        self.assertIsInstance(dumped['ivs'], dict)
        self.assertEqual(json.loads(slot_a.model_dump_json())['stats']['Atk'], 4)
        with self.assertRaises(TypeError):
            slot_a.stats['HP'] = 99  # type: ignore[index]
        with self.assertRaises(TypeError):
            slot_a.ivs['SpA'] = 0  # type: ignore[index]
        with self.assertRaises(ValueError):
            PokemonSlot(species=None)  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            PokemonSlot(species='Incineroar', moves=(None,))  # type: ignore[arg-type]

    def test_pokemon_slot_rejects_none_required_fields_and_accepts_legacy_dicts(self) -> None:
        mask_lab_dict = {
            'slot': 2,
            'species': 'Incineroar',
            'item': 'Sitrus Berry',
            'ability': 'Intimidate',
            'nature': 'Careful',
            'moves': ['Fake Out', 'Flare Blitz', 'Parting Shot', 'Knock Off'],
            'statPoints': {'HP': 24, 'Atk': 4, 'Def': 12, 'SpA': 0, 'SpD': 20, 'Spe': 6},
            'ivs': {'HP': 31, 'Atk': 31, 'Def': 31, 'SpA': 0, 'SpD': 31, 'Spe': 31},
            'level': 50,
        }
        matchup_dict = {
            'species': 'Incineroar',
            'item': 'Sitrus Berry',
            'ability': 'Intimidate',
            'nature': 'Careful',
            'moves': ['Fake Out', 'Flare Blitz', 'Parting Shot', 'Knock Off'],
            'evs': {'HP': 24, 'Atk': 4, 'Def': 12, 'SpA': 0, 'SpD': 20, 'Spe': 6},
            'tera': 'Ghost',
            'ivs': {'SpA': 0},
        }
        olmo_dict = dict(matchup_dict, tera_type='Ghost')
        del olmo_dict['tera']

        s_mask = PokemonSlot.from_mapping(mask_lab_dict)
        s_mdb = PokemonSlot.from_mapping(matchup_dict)
        s_olmo = PokemonSlot.from_mapping(olmo_dict)

        self.assertIs(PokemonSlot.from_mapping(s_mask), s_mask)
        self.assertEqual(s_mdb, s_olmo)
        self.assertEqual(s_mask.to_mask_lab_dict()['statPoints']['SpD'], 20)
        self.assertEqual(s_mdb.to_matchup_dict()['tera'], 'Ghost')
        self.assertEqual(s_mdb.to_olmo_dict()['tera_type'], 'Ghost')
        # When any non-31 IV is present, to_olmo_dict expands all 6 stat keys defaulting to 31
        self.assertEqual(
            s_mdb.to_olmo_dict()['ivs'],
            {'HP': 31, 'Atk': 31, 'Def': 31, 'SpA': 0, 'SpD': 31, 'Spe': 31},
        )
        # Minimal dict omitting optional fields defaults stats to zero and OLMo ivs to {}
        s_min = PokemonSlot.from_mapping({'species': 'Incineroar'})
        self.assertEqual(s_min.stats['HP'], 0)
        self.assertEqual(s_min.to_olmo_dict()['ivs'], {})

        hidden = team_codec.blank_slot(1)
        with self.assertRaises(ValueError):
            PokemonSlot.from_mapping(hidden)
        with self.assertRaises(ValueError):
            team_codec.paste(hidden)
        with self.assertRaises(ValueError):
            PokemonSlot.from_mapping({})
        with self.assertRaises(ValueError):
            PokemonSlot.from_mapping({'species': 'Incineroar', 'statPoints': 'bad'})
        with self.assertRaises(ValueError):
            PokemonSlot.from_mapping({'species': 'Incineroar', 'statPoints': {'HP': None}})
        for bad_field, bad_val in (
            ('species', None),
            ('item', None),
            ('ability', None),
            ('nature', None),
            ('moves', ['Fake Out', None, 'Protect', 'Knock Off']),
            ('statPoints', None),
        ):
            broken = dict(mask_lab_dict, **{bad_field: bad_val})
            with self.assertRaises(ValueError, msg=f'expected ValueError for {bad_field}=None'):
                PokemonSlot.from_mapping(broken)


class TestShowdownPasteAndCompactJson(unittest.TestCase):
    def test_pre_refactor_golden_hashes_and_species_keys(self) -> None:
        for name, spec in GOLDEN_PASTES.items():
            paste_text = str(spec['paste'])
            self.assertEqual(team_codec.canonical_paste_sha256(paste_text), spec['canon_hash'], msg=name)
            self.assertEqual(team_codec.canonical_48_hash_from_paste(paste_text), spec['grid_hash'], msg=name)
            self.assertEqual(team_codec.species_keys(paste_text), spec['species_keys'], msg=name)

    def test_species_keys_resolves_base_species_from_repo_pokedex(self) -> None:
        forms_paste = (
            'Ogerpon-Hearthflame @ Hearthflame Mask\nAbility: Mold Breaker\nLevel: 50\nAdamant Nature\n- Ivy Cudgel\n\n'
            'Urshifu-Rapid-Strike @ Mystic Water\nAbility: Unseen Fist\nLevel: 50\nAdamant Nature\n- Surging Strikes\n\n'
            'Charizard-Mega-Y @ Charizardite Y\nAbility: Drought\nLevel: 50\nTimid Nature\n- Heat Wave\n'
        )
        full_key, base_key = team_codec.species_keys(forms_paste)
        self.assertEqual(full_key, 'charizardmegay,ogerponhearthflame,urshifurapidstrike')
        self.assertEqual(base_key, 'charizard,ogerpon,urshifu')
        self.assertEqual(mdb.species_keys(forms_paste), (full_key, base_key))

    def test_same_species_tiebreak_sorts_by_item_before_ability(self) -> None:
        slot_av = PokemonSlot(
            species='Incineroar', item='Assault Vest', ability='Intimidate', nature='Adamant', moves=('Fake Out',),
        )
        slot_sb = PokemonSlot(
            species='Incineroar', item='Sitrus Berry', ability='Blaze', nature='Adamant', moves=('Protect',),
        )
        # Item 'assaultvest' < 'sitrusberry', even though ability 'blaze' < 'intimidate'
        ordered = team_codec.canonical_slots([slot_sb, slot_av])
        self.assertEqual([s.item for s in ordered], ['Assault Vest', 'Sitrus Berry'])
        fields_48 = team_codec.canonical_48_fields([slot_sb, slot_av])
        self.assertEqual(fields_48[2], 'assaultvest')
        self.assertEqual(fields_48[10], 'sitrusberry')

    def test_parse_showdown_paste_edge_cases_and_level_50_pinning(self) -> None:
        self.assertEqual(team_codec.parse_showdown_paste(''), ())
        self.assertEqual(team_codec.parse_showdown_paste('Ability: Intimidate\n- Protect\n'), ())
        self.assertEqual(team_codec.parse_showdown_paste('- Protect\n'), ())
        self.assertEqual(team_codec.parse_showdown_paste('Unknown: Header\nAbility: Intimidate\n'), ())

        paste_text = (
            '### Leading heading\r\n\r\n'
            '=== Team A ===\r\n'
            'Big Cat (Incineroar) (M) @ Sitrus Berry\r\n'
            'Ability: Intimidate\r\n'
            'Level: 100\r\n'
            'Tera Type: Ghost\r\n'
            'EVs: 244 HP / 4 Atk / 76 Def / 156 SpD / 28 Spe\r\n'
            'Careful Nature\r\n'
            'IVs: 0 SpA / 31 Spe\r\n'
            '- Fake Out\r\n'
            '- Flare Blitz\r\n'
            '- Parting Shot\r\n'
            '- Knock Off\r\n\r\n'
            '### Trailing next team\r\n'
            'Flutter Mane @ Choice Specs\r\n'
            'Ability: Protosynthesis\r\n'
            '- Moonblast\r\n'
        )
        slots_stopped = team_codec.parse_showdown_paste(paste_text, stop_at_heading=True)
        self.assertEqual(len(slots_stopped), 1)
        self.assertEqual(slots_stopped[0].level, 100)
        self.assertIn('\nLevel: 50\n', team_codec.paste(slots_stopped[0]))
        self.assertIn('\nLevel: 50\n', team_codec.team_paste(slots_stopped))
        self.assertIn('\nLevel: 100\n', team_codec.format_slot_paste(slots_stopped[0]))

        slots_all = team_codec.parse_showdown_paste(paste_text, stop_at_heading=False)
        self.assertEqual(len(slots_all), 2)
        self.assertEqual(slots_all[1].species, 'Flutter Mane')

    def test_compact_json_round_trip_key_order_validation_and_mask_paste_reexports(self) -> None:
        example_team = json.loads(EXAMPLE_TEAM_FILE.read_text())['team']
        slots = tuple(PokemonSlot.from_mapping(mon) for mon in example_team)

        json_from_dicts = team_codec.team_json(example_team)
        json_from_slots = team_codec.team_json(slots)
        self.assertEqual(json_from_dicts, json_from_slots)
        self.assertEqual(mask_paste.team_json(example_team), json_from_dicts)
        self.assertEqual(mask_paste.team_paste(example_team), team_codec.team_paste(slots))

        decoded_dicts = team_codec.team_from_json(json_from_dicts)
        self.assertEqual(len(decoded_dicts), 6)
        self.assertEqual(team_codec.team_json(decoded_dicts), json_from_dicts)

        decoded_slots = team_codec.slots_from_json(json_from_slots)
        self.assertEqual(len(decoded_slots), 6)
        self.assertTrue(all(isinstance(s, PokemonSlot) for s in decoded_slots))
        self.assertEqual(team_codec.team_json(decoded_slots), json_from_slots)

        pieces = team_codec.json_pieces([None, *example_team[1:]])
        none_values = [p for p in pieces if isinstance(p, tuple) and p[0][0] == 0]
        self.assertTrue(all(p[1] is None for p in none_values))

        # Validation rejects non-6-mon lists, wrong key order, wrong statPoints order, wrong move count, bad values
        with self.assertRaises(ValueError):
            team_codec.slots_from_json('[]')
        with self.assertRaises(ValueError):
            team_codec.team_from_json(json.dumps([{'species': 'Incineroar'}] * 6))
        with self.assertRaises(ValueError):
            team_codec.value_text(True)
        with self.assertRaises(ValueError):
            team_codec.value_text(1.5)

        rows = json.loads(json_from_dicts)
        # Swap top-level key order (item before species) with identical key set
        swapped_keys = dict(rows[0])
        bad_key_order = [{'item': swapped_keys['item'], 'species': swapped_keys['species'],
                          'ability': swapped_keys['ability'], 'nature': swapped_keys['nature'],
                          'moves': swapped_keys['moves'], 'statPoints': swapped_keys['statPoints']}, *rows[1:]]
        with self.assertRaises(ValueError):
            team_codec.team_from_json(json.dumps(bad_key_order))

        # Swap statPoints key order (Atk before HP) with identical stat key set
        sp = rows[0]['statPoints']
        bad_sp_order = [dict(rows[0], statPoints={
            'Atk': sp['Atk'], 'HP': sp['HP'], 'Def': sp['Def'], 'SpA': sp['SpA'], 'SpD': sp['SpD'], 'Spe': sp['Spe'],
        }), *rows[1:]]
        with self.assertRaises(ValueError):
            team_codec.team_from_json(json.dumps(bad_sp_order))

        # Wrong move count (3 moves instead of 4)
        bad_moves = [dict(rows[0], moves=rows[0]['moves'][:3]), *rows[1:]]
        with self.assertRaises(ValueError):
            team_codec.team_from_json(json.dumps(bad_moves))

    def test_seeded_adversarial_paste_invariants(self) -> None:
        """Deterministic CI fuzz test checking parser/formatter/hash invariants across 200 adversarial pastes."""
        rng = random.Random(20261207)
        species_pool = [
            'Incineroar', 'Amoonguss', 'Urshifu-Rapid-Strike', 'Ogerpon-Hearthflame',
            'Flutter Mane', 'Rillaboom', 'Type: Null', 'Porygon-Z', 'Charizard-Mega-Y',
            'Bob (the builder)',
        ]
        items_pool = ['Sitrus Berry', 'Rocky Helmet', 'Choice Specs', 'Eviolite', '']
        abils_pool = ['Intimidate', 'Regenerator', 'Unseen Fist', 'Mold Breaker', 'Battle Armor']
        moves_pool = ['Protect', 'Fake Out', 'Flare Blitz', 'Parting Shot', 'Spore', 'Moonblast', 'Knock Off']
        natures_pool = ['Adamant', 'Careful', 'Bold', 'Timid', 'Quirky', 'Hardy', 'Docile', 'Bashful', 'Serious']
        teras_pool = ['', 'Ghost', 'Water', 'Fire']

        for _ in range(200):
            n_mons = rng.randint(1, 6)
            chosen_species = rng.sample(species_pool, n_mons)
            blocks = []
            for sp in chosen_species:
                if sp != 'Bob (the builder)' and rng.random() < 0.3:
                    sp = f'Nick ({sp})'
                if rng.random() < 0.3:
                    sp = f'{sp} ({rng.choice(["M", "F"])})'
                it = rng.choice(items_pool)
                head = f'{sp} @ {it}' if it else sp
                lines = [head, f'Ability: {rng.choice(abils_pool)}', f'Level: {rng.choice([50, 100])}']
                tera = rng.choice(teras_pool)
                if tera:
                    lines.append(f'Tera Type: {tera}')
                ev_parts = [f'{rng.choice([4, 12, 116, 252])} {st}' for st in rng.sample(team_codec.STATS, rng.randint(0, 4))]
                if ev_parts:
                    lines.append('EVs: ' + ' / '.join(ev_parts))
                lines.append(f'{rng.choice(natures_pool)} Nature')
                if rng.random() < 0.3:
                    iv_parts = [f'{rng.choice([0, 31])} {st}' for st in rng.sample(team_codec.STATS, rng.randint(1, 2))]
                    lines.append('IVs: ' + ' / '.join(iv_parts))
                for mv in rng.sample(moves_pool, rng.randint(1, 5)):
                    lines.append(f'- {mv}')
                blocks.append('\n'.join(lines))

            paste_text = blocks[0]
            for blk in blocks[1:]:
                sep = '\n' if (' @ ' in blk.splitlines()[0] and rng.random() < 0.3) else '\n\n'
                paste_text += sep + blk
            paste_text += '\n'

            slots = team_codec.parse_showdown_paste(paste_text)
            self.assertEqual(len(slots), n_mons)
            self.assertEqual(len({hash(s) for s in slots}), len(set(slots)))

            formatted = team_codec.format_team_paste(slots)
            self.assertEqual(team_codec.canonical_paste_sha256(paste_text), team_codec.canonical_paste_sha256(formatted))
            self.assertEqual(team_codec.canonical_48_hash_from_paste(paste_text), team_codec.canonical_48_hash(slots))

            # Slot-order and move-order invariance
            reordered = [
                PokemonSlot(
                    species=s.species, item=s.item, ability=s.ability, nature=s.nature,
                    moves=tuple(reversed(s.moves)), stats=s.stats, tera=s.tera, ivs=s.ivs, level=s.level,
                )
                for s in reversed(slots)
            ]
            self.assertEqual(team_codec.canonical_paste_sha256(slots), team_codec.canonical_paste_sha256(reordered))
            self.assertEqual(team_codec.canonical_48_hash(slots), team_codec.canonical_48_hash(reordered))


class TestVocabIdentitiesAndBundlers(unittest.TestCase):
    def test_npz_row_decode_and_canonical_key_parity(self) -> None:
        vocab = team_codec.load_regmb_vocab()
        self.assertGreater(len(vocab.itos['species']), 100)
        empty_id = team_codec.empty_move_token_id(vocab)
        self.assertGreaterEqual(empty_id, 0)
        self.assertEqual(team_codec.display_name(vocab, 'move', empty_id), '')
        self.assertEqual(team_codec.empty_move_token_id(team_codec.RegMBVocab(itos={'move': ['[MASK]', 'protect']}, names={})), 0)
        self.assertEqual(team_codec.canonical_lineups_from_npz(np.empty((0, 84), dtype=np.int64), vocab), set())

        with self.assertRaises(ValueError):
            team_codec.canonical_team_key_from_team([None])
        with self.assertRaises(ValueError):
            team_codec.canonical_lineup_from_team([None])

        with np.load(NATS_CHECK_FILE) as data:
            rows = data['rows'][:12]

        npz_team_keys = team_codec.canonical_team_keys_from_npz(rows, vocab)
        npz_lineups = team_codec.canonical_lineups_from_npz(rows, vocab)

        for row in rows:
            slots = team_codec.decode_slots_84(row, vocab)
            dicts = team_codec.decode_team_84(row, vocab)
            self.assertEqual(len(slots), 6)
            self.assertTrue(all(isinstance(s, PokemonSlot) for s in slots))

            k_row_48 = team_codec.row_48_key(row, vocab)
            self.assertEqual(k_row_48, team_codec.canonical_48_hash(slots))
            self.assertEqual(k_row_48, team_codec.canonical_48_hash(dicts))
            self.assertEqual(k_row_48, team_codec.canonical_48_hash_from_paste(team_codec.team_paste(slots)))

            self.assertIn(team_codec.canonical_team_key_from_team(slots), npz_team_keys)
            self.assertIn(team_codec.canonical_team_key_from_team(dicts), npz_team_keys)
            self.assertIn(team_codec.canonical_lineup_from_team(slots), npz_lineups)
            self.assertIn(team_codec.canonical_lineup_from_team(dicts), npz_lineups)

            perm_row = row.copy()
            perm_row[0:8], perm_row[8:16] = row[8:16].copy(), row[0:8].copy()
            perm_row[48:54], perm_row[54:60] = row[54:60].copy(), row[48:54].copy()
            perm_row[3:7] = perm_row[3:7][::-1]
            self.assertEqual(team_codec.canonical_team_key_84(row), team_codec.canonical_team_key_84(perm_row))

    def test_excluded_groups_and_empty_move_48_hash_invariance(self) -> None:
        groups = team_codec.load_excluded_groups()
        self.assertEqual(len(groups['top50']), 49)
        self.assertEqual(len(groups['ranks51_100']), 50)
        self.assertEqual(len(groups['heldout_grid']), 5)
        self.assertEqual(team_codec.load_heldout_48_keys(), groups['ranks51_100'])
        self.assertTrue(groups['heldout_grid'].issubset(groups['ranks51_100']))

        example_team = json.loads(EXAMPLE_TEAM_FILE.read_text())['team']
        k_codec = team_codec.canonical_48_hash(example_team)
        self.assertIn(k_codec, groups['top50'])
        self.assertNotIn(k_codec, groups['ranks51_100'])

        s_padded = PokemonSlot(
            species='Incineroar', item='Sitrus Berry', ability='Intimidate', nature='Hardy',
            moves=('Protect', 'Fake Out', 'Flare Blitz', ''),
        )
        s_short = PokemonSlot(
            species='Incineroar', item='Sitrus Berry', ability='Intimidate', nature='Quirky',
            moves=('Flare Blitz', 'Protect', 'Fake Out'),
        )
        self.assertEqual(team_codec.canonical_48_hash([s_padded]), team_codec.canonical_48_hash([s_short]))

    def test_canonical_paste_invariance_and_cache_metrics_wiring(self) -> None:
        paste_a = str(GOLDEN_PASTES['tera_ivs_nick_gender']['paste'])
        slots = team_codec.parse_showdown_paste(paste_a)
        reordered = (slots[1], slots[0])
        self.assertEqual(team_codec.canonical_paste_sha256(paste_a), team_codec.canonical_paste_sha256(reordered))
        self.assertEqual(
            team_codec.canonical_paste_sha256(paste_a),
            cache_metrics.canonical_hash_from_slots(slots),
        )

    def test_all_colab_and_modal_bundlers_package_team_codec(self) -> None:
        ettin_arcs = {arc for _, arc in colab_bundle.bundle_items()}
        self.assertIn('repo/code/src/team_codec.py', ettin_arcs)
        self.assertNotIn('repo/code/scripts/masked_lora_trainer.py', ettin_arcs)

        for mod in (
            masked_lora_modal,
            inplace_prompt_fill_modal,
            inplace_prompt_redraw_modal,
            gpu_speed_probe_modal,
        ):
            self.assertIn('src/team_codec.py', mod.PACKAGED_FILES, msg=mod.__name__)

        with tempfile.TemporaryDirectory() as td:
            td_path = Path(td)
            bench = td_path / 'benchmark_521.json'
            bench.write_text('{}')
            out_tar = td_path / 'olmo_bundle.tar.gz'
            run_olmo_sweep_521_colab.build_bundle(benchmark_path=bench, out_path=out_tar)
            with tarfile.open(out_tar, 'r:gz') as tf:
                names = set(tf.getnames())
            self.assertIn('code/src/team_codec.py', names)
            self.assertIn('code/data/pokedex.json', names)

        modal_src = Path(olmo_sweep_521_modal.__file__).read_text()
        self.assertIn('team_codec.py', modal_src)
        self.assertIn('pokedex.json', modal_src)


if __name__ == '__main__':
    unittest.main()
