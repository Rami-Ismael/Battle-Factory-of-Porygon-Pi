"""Unit tests for the issue #489 mismatched held-item diagnostic.

    /tmp/vgc-pilot/.venv/bin/python code/scripts/test_diagnose_mismatched_items_489.py
"""
import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import diagnose_mismatched_items_489 as DIAG
import item_mismatch_audit as IMA


def _slot(species, item, moves, ability="", nature="Serious"):
    return dict(species=species, item=item, moves=list(moves), ability=ability, nature=nature, evs={})


class TestItemMismatchClassifier(unittest.TestCase):
    def test_issue_489_examples_flagged_as_primary_dead(self):
        whimsicott = _slot("Whimsicott", "Mystic Water", ["Tailwind", "Moonblast", "Encore", "Protect"], "Prankster")
        r_whim = IMA.classify_slot_item(whimsicott)
        self.assertTrue(r_whim["type_boost_dead"])
        self.assertFalse(r_whim["resist_berry_dead"])
        self.assertTrue(r_whim["primary_dead"])

        garchomp_chople = _slot("Garchomp", "Chople Berry", ["Earthquake", "Dragon Claw", "Protect", "Swords Dance"], "Rough Skin")
        r_gar = IMA.classify_slot_item(garchomp_chople)
        self.assertFalse(r_gar["type_boost_dead"])
        self.assertTrue(r_gar["resist_berry_dead"])
        self.assertTrue(r_gar["primary_dead"])

        basc_bg = _slot("Basculegion", "Black Glasses", ["Wave Crash", "Aqua Jet", "Last Respects", "Protect"], "Swift Swim")
        r_basc_bg = IMA.classify_slot_item(basc_bg)
        self.assertTrue(r_basc_bg["type_boost_dead"])
        self.assertTrue(r_basc_bg["primary_dead"])

        basc_chople = _slot("Basculegion", "Chople Berry", ["Wave Crash", "Aqua Jet", "Last Respects", "Protect"], "Swift Swim")
        r_basc_ch = IMA.classify_slot_item(basc_chople)
        self.assertTrue(r_basc_ch["resist_berry_dead"])
        self.assertTrue(r_basc_ch["primary_dead"])

    def test_valid_type_boost_and_resist_berry_not_flagged(self):
        kingambit = _slot("Kingambit", "Black Glasses", ["Kowtow Cleave", "Sucker Punch", "Iron Head", "Protect"], "Defiant")
        self.assertFalse(IMA.classify_slot_item(kingambit)["primary_dead"])

        basc = _slot("Basculegion", "Mystic Water", ["Wave Crash", "Aqua Jet", "Last Respects", "Protect"], "Adaptability")
        self.assertFalse(IMA.classify_slot_item(basc)["primary_dead"])

        incin = _slot("Incineroar", "Chople Berry", ["Fake Out", "Flare Blitz", "Knock Off", "Parting Shot"], "Intimidate")
        self.assertFalse(IMA.classify_slot_item(incin)["primary_dead"])

        garchomp_yache = _slot("Garchomp", "Yache Berry", ["Earthquake", "Dragon Claw", "Protect", "Rock Slide"], "Rough Skin")
        self.assertFalse(IMA.classify_slot_item(garchomp_yache)["primary_dead"])

    def test_status_move_does_not_save_type_boost_item(self):
        whims_taunt = _slot("Whimsicott", "Black Glasses", ["Taunt", "Tailwind", "Moonblast", "Protect"], "Prankster")
        res = IMA.classify_slot_item(whims_taunt)
        self.assertTrue(res["type_boost_dead"])
        self.assertTrue(res["primary_dead"])

    def test_ate_ability_and_ability_immunity_handled(self):
        sylveon = _slot("Sylveon", "Fairy Feather", ["Hyper Voice", "Quick Attack", "Protect", "Calm Mind"], "Pixilate")
        self.assertFalse(IMA.classify_slot_item(sylveon)["primary_dead"])

        rotom_heat = _slot("Rotom-Heat", "Shuca Berry", ["Overheat", "Thunderbolt", "Protect", "Will-O-Wisp"], "Levitate")
        self.assertTrue(IMA.classify_slot_item(rotom_heat)["resist_berry_dead"])

        ghost_chilan = _slot("Gengar", "Chilan Berry", ["Shadow Ball", "Sludge Bomb", "Protect", "Icy Wind"], "Cursed Body")
        self.assertTrue(IMA.classify_slot_item(ghost_chilan)["resist_berry_dead"])

        non_ghost_chilan = _slot("Snorlax", "Chilan Berry", ["Body Slam", "Protect", "Belly Drum", "High Horsepower"], "Gluttony")
        self.assertFalse(IMA.classify_slot_item(non_ghost_chilan)["resist_berry_dead"])

    def test_mega_stone_and_general_items_not_flagged(self):
        charizard = _slot("Charizard", "Charizardite Y", ["Heat Wave", "Solar Beam", "Air Slash", "Protect"], "Blaze")
        r_ch = IMA.classify_slot_item(charizard)
        self.assertTrue(r_ch["is_mega_stone"])
        self.assertFalse(r_ch["primary_dead"])

        sash = _slot("Whimsicott", "Focus Sash", ["Tailwind", "Moonblast", "Encore", "Protect"], "Prankster")
        self.assertFalse(IMA.classify_slot_item(sash)["primary_dead"])
        self.assertIsNone(IMA.classify_slot_item(sash)["extended_dead_reason"])

    def test_extended_dead_items(self):
        phys_wise = _slot("Garchomp", "Wise Glasses", ["Earthquake", "Dragon Claw", "Protect", "Rock Slide"], "Rough Skin")
        self.assertEqual(IMA.classify_slot_item(phys_wise)["extended_dead_reason"], "wise_glasses_no_special")
        self.assertFalse(IMA.classify_slot_item(phys_wise)["primary_dead"])

        non_pika = _slot("Raichu", "Light Ball", ["Fake Out", "Volt Switch", "Encore", "Protect"], "Lightning Rod")
        self.assertEqual(IMA.classify_slot_item(non_pika)["extended_dead_reason"], "light_ball_non_pikachu")

        pika = _slot("Pikachu", "Light Ball", ["Fake Out", "Volt Tackle", "Protect", "Feint"], "Lightning Rod")
        self.assertIsNone(IMA.classify_slot_item(pika)["extended_dead_reason"])

    def test_audit_teams_aggregates_and_slot_positions(self):
        team_ok = [
            _slot("Charizard", "Charizardite Y", ["Heat Wave", "Solar Beam", "Air Slash", "Protect"], "Blaze"),
            _slot("Kingambit", "Black Glasses", ["Kowtow Cleave", "Sucker Punch", "Iron Head", "Protect"], "Defiant"),
            _slot("Basculegion", "Mystic Water", ["Wave Crash", "Aqua Jet", "Last Respects", "Protect"], "Swift Swim"),
            _slot("Whimsicott", "Focus Sash", ["Tailwind", "Moonblast", "Encore", "Protect"], "Prankster"),
            _slot("Incineroar", "Sitrus Berry", ["Fake Out", "Flare Blitz", "Knock Off", "Parting Shot"], "Intimidate"),
            _slot("Garchomp", "Life Orb", ["Earthquake", "Dragon Claw", "Rock Slide", "Protect"], "Rough Skin"),
        ]
        team_bad = [
            _slot("Charizard", "Charizardite Y", ["Heat Wave", "Solar Beam", "Air Slash", "Protect"], "Blaze"),
            _slot("Kingambit", "Focus Sash", ["Kowtow Cleave", "Sucker Punch", "Iron Head", "Protect"], "Defiant"),
            _slot("Basculegion", "Black Glasses", ["Wave Crash", "Aqua Jet", "Last Respects", "Protect"], "Swift Swim"),
            _slot("Whimsicott", "Mystic Water", ["Tailwind", "Moonblast", "Encore", "Protect"], "Prankster"),
            _slot("Incineroar", "Sitrus Berry", ["Fake Out", "Flare Blitz", "Knock Off", "Parting Shot"], "Intimidate"),
            _slot("Garchomp", "Chople Berry", ["Earthquake", "Dragon Claw", "Rock Slide", "Protect"], "Rough Skin"),
        ]
        summary = IMA.audit_teams([team_ok, team_bad])
        self.assertEqual(summary["n_teams"], 2)
        self.assertEqual(summary["n_slots"], 12)
        self.assertEqual(summary["n_non_mega_slots"], 10)
        self.assertEqual(summary["primary_dead_slots"], 3)
        self.assertEqual(summary["type_boost_dead_slots"], 2)
        self.assertEqual(summary["resist_berry_dead_slots"], 1)
        self.assertEqual(summary["teams_with_primary_dead"], 1)
        self.assertAlmostEqual(summary["primary_dead_slot_rate"], 3 / 12)
        self.assertAlmostEqual(summary["primary_dead_non_mega_rate"], 3 / 10)
        self.assertEqual(summary["by_slot_pos"][0]["primary_dead_slots"], 0)
        self.assertEqual(summary["by_slot_pos"][2]["primary_dead_slots"], 1)
        self.assertEqual(summary["by_slot_pos"][3]["primary_dead_slots"], 1)
        self.assertEqual(summary["by_slot_pos"][5]["primary_dead_slots"], 1)


class TestFastRowAuditParity(unittest.TestCase):
    def test_fast_84_row_audit_matches_slot_audit(self):
        reg_path = Path(__file__).resolve().parents[1] / "data" / "regmb-vocabulary.json"
        import json

        reg = json.loads(reg_path.read_text())
        values = reg["values"]
        idx = {k: {v: i + 1 for i, v in enumerate(vals)} for k, vals in values.items()}

        def encode_team(slots):
            row = np.zeros(84, dtype=np.int16)
            for s, sl in enumerate(slots):
                off = s * 8
                row[off + 0] = idx["species"][IMA.norm(sl["species"])]
                row[off + 1] = idx["ability"][IMA.norm(sl["ability"])]
                row[off + 2] = idx["item"][IMA.norm(sl["item"])]
                for m_i, mv in enumerate(sl["moves"][:4]):
                    row[off + 3 + m_i] = idx["move"][IMA.norm(mv)]
                row[off + 7] = idx["nature"][IMA.norm(sl["nature"])]
            return row

        teams = [
            [
                _slot("Charizard", "Charizardite Y", ["Heat Wave", "Solar Beam", "Air Slash", "Protect"], "Blaze"),
                _slot("Kingambit", "Black Glasses", ["Kowtow Cleave", "Sucker Punch", "Iron Head", "Protect"], "Defiant"),
                _slot("Basculegion", "Black Glasses", ["Wave Crash", "Aqua Jet", "Last Respects", "Protect"], "Swift Swim"),
                _slot("Whimsicott", "Mystic Water", ["Tailwind", "Moonblast", "Encore", "Protect"], "Prankster"),
                _slot("Sylveon", "Fairy Feather", ["Hyper Voice", "Quick Attack", "Protect", "Calm Mind"], "Pixilate"),
                _slot("Garchomp", "Chople Berry", ["Earthquake", "Dragon Claw", "Rock Slide", "Protect"], "Rough Skin"),
            ],
            [
                _slot("Gengar", "Chilan Berry", ["Shadow Ball", "Sludge Bomb", "Protect", "Icy Wind"], "Cursed Body"),
                _slot("Rotom-Heat", "Shuca Berry", ["Overheat", "Thunderbolt", "Protect", "Will-O-Wisp"], "Levitate"),
                _slot("Incineroar", "Chople Berry", ["Fake Out", "Flare Blitz", "Knock Off", "Parting Shot"], "Intimidate"),
                _slot("Whimsicott", "Black Glasses", ["Taunt", "Tailwind", "Moonblast", "Protect"], "Prankster"),
                _slot("Raichu", "Light Ball", ["Fake Out", "Volt Switch", "Encore", "Protect"], "Lightning Rod"),
                _slot("Garchomp", "Wise Glasses", ["Earthquake", "Dragon Claw", "Protect", "Rock Slide"], "Rough Skin"),
            ],
        ]
        rows = np.stack([encode_team(t) for t in teams])
        slow = IMA.audit_teams(teams)
        fast = IMA.audit_rows_84(rows, values)

        for key in (
            "n_teams",
            "n_slots",
            "n_non_mega_slots",
            "primary_dead_slots",
            "type_boost_dead_slots",
            "resist_berry_dead_slots",
            "teams_with_primary_dead",
            "extended_dead_slots",
        ):
            self.assertEqual(fast[key], slow[key], f"Mismatch on {key}: fast={fast[key]} vs slow={slow[key]}")


class TestDiagnosticHelpers(unittest.TestCase):
    def test_rotate_non_mega_items_preserves_mega_stone_and_rotates_rest(self):
        orig, _ = DIAG._canonical_swap_pair()
        rotated = DIAG.rotate_non_mega_items(orig)
        self.assertIsNotNone(rotated)
        self.assertEqual(rotated[0]["item"], "Charizardite Y")
        orig_non_mega = [s["item"] for s in orig[1:]]
        rot_non_mega = [s["item"] for s in rotated[1:]]
        self.assertEqual(sorted(orig_non_mega), sorted(rot_non_mega))
        self.assertNotEqual(orig_non_mega, rot_non_mega)

    def test_canonical_swap_pair_introduces_two_dead_items(self):
        orig, swapped = DIAG._canonical_swap_pair()
        self.assertEqual(sum(IMA.classify_slot_item(s)["primary_dead"] for s in orig), 0)
        self.assertEqual(sum(IMA.classify_slot_item(s)["primary_dead"] for s in swapped), 2)

    def test_item_match_flags(self):
        self.assertTrue(DIAG._item_match_flags("Kingambit", "blackglasses"))
        self.assertFalse(DIAG._item_match_flags("Basculegion", "blackglasses"))
        self.assertTrue(DIAG._item_match_flags("Basculegion", "mysticwater"))
        self.assertFalse(DIAG._item_match_flags("Whimsicott", "mysticwater"))
        self.assertTrue(DIAG._item_match_flags("Kingambit", "chopleberry"))
        self.assertFalse(DIAG._item_match_flags("Basculegion", "chopleberry"))
        self.assertFalse(DIAG._item_match_flags("Garchomp", "chopleberry"))


if __name__ == "__main__":
    unittest.main()
