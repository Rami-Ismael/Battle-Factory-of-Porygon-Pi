"""Unit tests for tables-off decoding orders in sampler84.py (issue #511).

Covers every audit item from #510 and #511 on a fast synthetic Model84 double (zero disk or checkpoint I/O):
  - Zero legal-construction table calls when tables=False across all 14 candidate modes.
  - Strict 1-field-per-pass unmasking, carry-over invariance, and zero [MASK] left at pass 84.
  - Lookahead guard: tables=False defaults lookahead=False and rejects lookahead=True with ValueError.
  - Exact score-rule math on synthetic logits: margin vs confidence, norm_entropy vs entropy, surest_draw
    committing pre-drawn winners (and matching confidence as temperature -> 0), tempered_confidence_t1 limits
    (T_pos -> 0 matches confidence, T_pos -> inf spreads across columns while drawing values at T=1.0),
    entropy_init_t1 pass-1 argmax entropy at T=1.0, and vectorized vs column-by-column parity.
  - Deterministic reproducibility at a fixed seed for every candidate mode.

    /tmp/vgc-pilot/.venv/bin/python scripts/test_tables_off_orders84.py   (from code/)
"""
import itertools
import math
import unittest
from types import SimpleNamespace
from unittest import mock

import torch

import repo_paths  # noqa: F401  (src/ first on sys.path)
import diffusion84 as M
import lossdown as L
import sampler84 as S
import stat_points as SP

_ORIG_DEV = M.DEV


def setUpModule():
    M.DEV = torch.device("cpu")


def tearDownModule():
    M.DEV = _ORIG_DEV

STRICT_MODES = (
    "species_first",
    "pokemon_by_pokemon",
    "reverse_species_last",
    "random_perm",
    "species_then_random_perm",
    "confidence",
    "margin",
    "entropy",
    "norm_entropy",
    "tempered_confidence_t1",
    "surest_draw",
    "species_then_confidence",
    "entropy_init_t1",
)
ALL_MODES = (*STRICT_MODES, "rand_plain")

VOCAB_SIZES = {"species": 348, "ability": 201, "item": 150, "move": 498, "nature": 27}
GROUP_COUNTS = {"species": 6, "ability": 6, "item": 6, "move": 24, "nature": 6, "stat": 36}


class ForbiddenTables:
    """Any touch to legal construction tables raises AssertionError."""

    def allowed(self, *args, **kwargs):
        raise AssertionError("tables.allowed must never be called when tables=False")


class FakeModel84:
    """Fast synthetic stand-in for Model84 with exact 84-field shapes and configurable logits."""

    def __init__(self, logit_fn=None):
        self.V = SimpleNamespace(sizes=dict(VOCAB_SIZES))
        self.tables = ForbiddenTables()
        self.nets = ()
        self.info = {}
        self.seen_x = []
        self.seen_tables = []
        self._logit_fn = logit_fn

    def _base_logits(self, x, t, w):
        n, dev = len(x), x.device
        out = {}
        state_shift = (x.float().sum(1, keepdim=True) * 0.01).unsqueeze(-1)
        cond_shift = torch.where(w.isfinite(), w, torch.zeros_like(w)).view(n, 1, 1) * 0.2
        time_shift = t.view(n, 1, 1) * 0.1
        for k, count in GROUP_COUNTS.items():
            v = SP.NVALUES if k == "stat" else VOCAB_SIZES[k]
            col_idx = torch.arange(count, device=dev, dtype=torch.float32).view(1, count, 1)
            tok_idx = torch.arange(v, device=dev, dtype=torch.float32).view(1, 1, v)
            raw = -0.15 * ((tok_idx - (col_idx % 5 + 1)) ** 2) + cond_shift + time_shift + 0.01 * state_shift
            out[k] = torch.log_softmax(raw, dim=-1)
        return out

    def _logprobs(self, x, t, w, loops=None, state=None, keep=None, tables=True, al=None):
        self.seen_x.append(x.detach().clone())
        self.seen_tables.append(tables)
        if not tables and al is not None:
            raise ValueError("al cannot be combined with tables=False")
        if self._logit_fn is not None:
            return self._logit_fn(x, t, w)
        return self._base_logits(x, t, w)

    def _column(self, lp, c):
        if c >= M.STAT0:
            return lp["stat"][:, c - M.STAT0]
        k = L.KEY_OF_COL[c]
        return lp[k][:, L.COLS_BY_KEY[k].index(c)]

    def _unmasked_parts(self, x, c):
        k = "stat" if c >= M.STAT0 else L.KEY_OF_COL[c]
        o = torch.ones(len(x), SP.NVALUES if c >= M.STAT0 else self.V.sizes[k], dtype=torch.bool, device=x.device)
        if c < M.STAT0:
            o[:, 0] = False
        return o, o, o, torch.zeros(len(x), dtype=torch.bool, device=x.device)

    def _legal_parts(self, *args, **kwargs):
        raise AssertionError("_legal_parts must never be called when tables=False")


def _uniform_group_logits(n, dev):
    out = {}
    for k, count in GROUP_COUNTS.items():
        v = SP.NVALUES if k == "stat" else VOCAB_SIZES[k]
        out[k] = torch.zeros(n, count, v, device=dev)
    return out


def _set_col_probs(lp, c, probs):
    """Set exact log-probabilities on column c (for categorical c < 48, probs covers non-mask indices 1..V-1)."""
    n, dev = lp["stat"].shape[0], lp["stat"].device
    p = torch.as_tensor(probs, dtype=torch.float32, device=dev)
    if c >= M.STAT0:
        lp["stat"][:, c - M.STAT0] = torch.log(p.clamp_min(1e-30)).expand(n, -1)
    else:
        k = L.KEY_OF_COL[c]
        idx = L.COLS_BY_KEY[k].index(c)
        full = torch.full((VOCAB_SIZES[k],), -1e9, device=dev)
        full[1:] = torch.log(p.clamp_min(1e-30))
        lp[k][:, idx] = full.expand(n, -1)


def _uniform_over_k(vocab_size, k):
    """Probability vector of length vocab_size putting 1/k on the first k entries."""
    p = torch.zeros(vocab_size, dtype=torch.float32)
    p[:k] = 1.0 / k
    return p


class TablesOffInvariants(unittest.TestCase):
    def test_zero_table_calls_and_strict_one_field_per_pass_for_all_modes(self):
        def forbid_sp(*args, **kwargs):
            raise AssertionError("SP.allowed_stat_points must never be called when tables=False")

        with mock.patch.object(SP, "allowed_stat_points", side_effect=forbid_sp):
            for mode in ALL_MODES:
                model = FakeModel84()
                arm = S.Sampler84(model, mode, tables=False)
                self.assertFalse(arm.lookahead, f"{mode} defaulted lookahead=True with tables=False")
                x = arm.sample(6, ask=0.5, guidance=2.0, seed=11)
                self.assertTrue(all(t is False for t in model.seen_tables), f"{mode} called _logprobs with tables=True")
                self.assertFalse(bool((x == 0).any()), f"{mode} left [MASK] tokens at pass 84")
                for rec in arm.last_refusals:
                    self.assertEqual(sorted(rec["fill_order"]), list(range(M.COLS)), f"{mode} fill_order not a permutation")
                if mode in STRICT_MODES:
                    self.assertEqual(len(model.seen_x), 2 * M.COLS, f"{mode} did not run 84 guided passes")
                    passes = [*model.seen_x[::2], x]
                    for step, (before, after) in enumerate(itertools.pairwise(passes)):
                        filled = (before == 0) & (after != 0)
                        self.assertTrue(bool((filled.sum(1) == 1).all()), f"{mode} pass {step} did not fill exactly 1 field")
                        kept = before != 0
                        self.assertTrue(bool((before[kept] == after[kept]).all()), f"{mode} pass {step} overwrote a field")

    def test_fixed_and_staged_orders_match_expected_columns(self):
        model = FakeModel84()
        arm_poke = S.Sampler84(model, "pokemon_by_pokemon", tables=False)
        arm_poke.sample(4, ask=0.5, guidance=2.0, seed=1)
        for rec in arm_poke.last_refusals:
            self.assertEqual(rec["fill_order"], S.POKEMON_ORDER)
            self.assertEqual([rec["fill_order"].index(c) for c in S.SPECIES], [0, 14, 28, 42, 56, 70])

        arm_rev = S.Sampler84(model, "reverse_species_last", tables=False)
        arm_rev.sample(4, ask=0.5, guidance=2.0, seed=1)
        for rec in arm_rev.last_refusals:
            self.assertEqual(rec["fill_order"], S.REVERSE_ORDER)
            self.assertEqual(sorted(rec["fill_order"][-6:]), sorted(S.SPECIES))

        for staged in ("species_then_random_perm", "species_then_confidence"):
            arm = S.Sampler84(model, staged, tables=False)
            arm.sample(6, ask=0.5, guidance=2.0, seed=2)
            for rec in arm.last_refusals:
                self.assertEqual(set(rec["fill_order"][:6]), set(S.SPECIES), f"{staged} did not fill all 6 species first")

    def test_lookahead_guard_rejects_tables_off_with_lookahead_on(self):
        model = FakeModel84()
        for mode in ALL_MODES:
            with self.assertRaises(ValueError, msg=f"{mode} allowed tables=False with lookahead=True"):
                S.Sampler84(model, mode, tables=False, lookahead=True)
        self.assertTrue(S.Sampler84(model, "confidence", tables=True).lookahead)
        self.assertTrue(S.Sampler84(model, "entropy_init", tables=True).lookahead)
        self.assertFalse(S.Sampler84(model, "confidence", tables=False).lookahead)
        self.assertFalse(S.Sampler84(model, "entropy_init", tables=False).lookahead)
        with self.assertRaises(ValueError):
            S.sample_confidence(model, 2, tables=False, lookahead=True)
        with self.assertRaises(ValueError):
            S.sample_random(model, 2, 0.5, tables=False, lookahead=True)
        with self.assertRaises(ValueError):
            S.sample_random_perm(model, 2, 0.5, tables=False, lookahead=True)
        with self.assertRaises(ValueError):
            S.sample_remask(model, 2, 0.5, None, tables=False, lookahead=True)

    def test_determinism_for_every_mode_at_fixed_seed(self):
        model = FakeModel84()
        for mode in ALL_MODES:
            a_arm = S.Sampler84(model, mode, tables=False)
            b_arm = S.Sampler84(model, mode, tables=False)
            a = a_arm.sample(6, ask=0.5, guidance=2.0, seed=17)
            b = b_arm.sample(6, ask=0.5, guidance=2.0, seed=17)
            self.assertTrue(torch.equal(a, b), f"{mode} is not deterministic at fixed seed")
            self.assertEqual([r["fill_order"] for r in a_arm.last_refusals],
                             [r["fill_order"] for r in b_arm.last_refusals], f"{mode} fill_order is not deterministic")


class SyntheticScoreRules(unittest.TestCase):
    def test_margin_defers_bimodal_tie_behind_unimodal_column(self):
        def logits(x, t, w):
            lp = _uniform_group_logits(len(x), x.device)
            bimodal = torch.full((SP.NVALUES,), 0.03 / (SP.NVALUES - 2))
            bimodal[0], bimodal[32] = 0.49, 0.48
            unimodal = torch.full((VOCAB_SIZES["species"] - 1,), 0.50 / (VOCAB_SIZES["species"] - 3))
            unimodal[0], unimodal[1] = 0.45, 0.05
            _set_col_probs(lp, M.STAT0, bimodal)     # col 48: max=0.49, margin=0.01
            _set_col_probs(lp, 0, unimodal)          # col 0:  max=0.45, margin=0.40
            return lp

        model = FakeModel84(logits)
        _, ord_conf, _ = S.sample_confidence(model, 4, tables=False, score_rule="confidence", passes=1)
        _, ord_marg, _ = S.sample_confidence(model, 4, tables=False, score_rule="margin", passes=1)
        self.assertEqual(set(ord_conf[:, 0].tolist()), {M.STAT0})
        self.assertEqual(set(ord_marg[:, 0].tolist()), {0})

    def test_norm_entropy_prefers_species_over_low_vocab_stat_point(self):
        # Species |V|=347, k=15 -> H=log(15)=2.708, H/log(347)=0.463
        # Stat Pt |V|=33,  k=13 -> H=log(13)=2.565, H/log(33) =0.734
        def logits(x, t, w):
            lp = _uniform_group_logits(len(x), x.device)
            _set_col_probs(lp, 0, _uniform_over_k(VOCAB_SIZES["species"] - 1, 15))
            _set_col_probs(lp, M.STAT0, _uniform_over_k(SP.NVALUES, 13))
            return lp

        self.assertLess(math.log(13), math.log(15))
        self.assertLess(math.log(15) / math.log(347), math.log(13) / math.log(33))
        model = FakeModel84(logits)
        _, ord_ent, _ = S.sample_confidence(model, 4, tables=False, score_rule="entropy", passes=1)
        _, ord_norm, _ = S.sample_confidence(model, 4, tables=False, score_rule="norm_entropy", passes=1)
        self.assertEqual(set(ord_ent[:, 0].tolist()), {M.STAT0})
        self.assertEqual(set(ord_norm[:, 0].tolist()), {0})

    def test_surest_draw_commits_exact_predrawn_winner_and_matches_confidence_at_low_temp(self):
        def logits(x, t, w):
            lp = _uniform_group_logits(len(x), x.device)
            # Two sharp columns: col 48 has p=[0.70, 0.30, ...], col 0 has p=[0.60, 0.40, ...]
            p_stat = torch.full((SP.NVALUES,), 1e-6)
            p_stat[0], p_stat[1] = 0.70, 0.30
            p_stat /= p_stat.sum()
            p_sp = torch.full((VOCAB_SIZES["species"] - 1,), 1e-6)
            p_sp[0], p_sp[1] = 0.60, 0.40
            p_sp /= p_sp.sum()
            _set_col_probs(lp, M.STAT0, p_stat)
            _set_col_probs(lp, 0, p_sp)
            return lp

        model = FakeModel84(logits)
        torch.manual_seed(0)
        x, order, _ = S.sample_confidence(model, 200, tables=False, score_rule="surest_draw", passes=1)
        # Whenever col 48 wins, if it drew 0 (prob 0.70) it beat col 0; if col 0 won with prob 0.60, col 48 drew 1 (0.30)
        won_sp = order[:, 0] == 0
        won_stat = order[:, 0] == M.STAT0
        self.assertTrue(bool(won_sp.any()) and bool(won_stat.any()))
        # When col 0 wins over col 48 (which always has drawn prob >= 0.30), col 0 must have committed index 1 (tok 1, p=0.60) or 2 (tok 2, p=0.40)
        sp_vals = x[won_sp, 0]
        self.assertTrue(bool(((sp_vals == 1) | (sp_vals == 2)).all()))
        # At near-zero temperature, surest_draw collapses to deterministic confidence order
        torch.manual_seed(3)
        _, ord_sd, _ = S.sample_confidence(model, 4, temperature=1e-3, tables=False, score_rule="surest_draw", passes=2)
        torch.manual_seed(3)
        _, ord_cf, _ = S.sample_confidence(model, 4, temperature=1e-3, tables=False, score_rule="confidence", passes=2)
        self.assertTrue(torch.equal(ord_sd, ord_cf))

    def test_tempered_confidence_limits_and_value_temperature_one(self):
        def logits(x, t, w):
            lp = _uniform_group_logits(len(x), x.device)
            p0 = torch.full((SP.NVALUES,), 0.40 / (SP.NVALUES - 1))
            p0[0] = 0.60
            p1 = torch.full((SP.NVALUES,), 0.60 / (SP.NVALUES - 1))
            p1[0] = 0.40
            _set_col_probs(lp, M.STAT0, p0)
            _set_col_probs(lp, M.STAT0 + 1, p1)
            return lp

        model = FakeModel84(logits)
        torch.manual_seed(5)
        x_low, ord_low, _ = S.sample_confidence(model, 256, tables=False, score_rule="confidence",
                                                position_temperature=1e-4, passes=1)
        self.assertEqual(set(ord_low[:, 0].tolist()), {M.STAT0})
        # Value draw still happens at value temperature 1.0 (p[0] = 0.60, not greedy 1.0)
        top_share = float((x_low[:, M.STAT0] == 1).float().mean())
        self.assertLess(abs(top_share - 0.60), 0.12)

        torch.manual_seed(5)
        _, ord_high, _ = S.sample_confidence(model, 256, tables=False, score_rule="confidence",
                                             position_temperature=1e4, passes=1)
        self.assertGreater(len(set(ord_high[:, 0].tolist())), 20)

    def test_entropy_init_t1_picks_max_entropy_at_temperature_one(self):
        model = FakeModel84()
        seen_probs = []
        real_multinomial = torch.multinomial

        def spy(p, k, *a, **kw):
            seen_probs.append(p.detach().clone())
            return real_multinomial(p, k, *a, **kw)

        with mock.patch.object(torch, "multinomial", side_effect=spy):
            arm = S.Sampler84(model, "entropy_init_t1", tables=False)
            arm.sample(4, ask=0.5, guidance=2.0, seed=7)
        c0 = arm.last_refusals[0]["fill_order"][0]
        # Verify pass 0 picked argmax entropy and drew at temperature 1.0
        lp_ask = model._base_logits(torch.zeros(4, M.COLS, dtype=torch.long, device=M.DEV),
                                    torch.ones(4, device=M.DEV), torch.full((4,), 0.5, device=M.DEV))
        lp_null = model._base_logits(torch.zeros(4, M.COLS, dtype=torch.long, device=M.DEV),
                                     torch.ones(4, device=M.DEV), torch.full((4,), M.NAN, device=M.DEV))
        entropies = []
        for c in range(M.COLS):
            lc = 2.0 * model._column(lp_ask, c) - model._column(lp_null, c)
            legal = model._unmasked_parts(torch.zeros(4, M.COLS, dtype=torch.long, device=M.DEV), c)[0]
            p = torch.softmax(lc.masked_fill(~legal, -float("inf")), -1)
            entropies.append(float(torch.special.entr(p).sum(-1)[0]))
        self.assertEqual(c0, int(torch.tensor(entropies).argmax()))
        lc0 = 2.0 * model._column(lp_ask, c0) - model._column(lp_null, c0)
        legal0 = model._unmasked_parts(torch.zeros(4, M.COLS, dtype=torch.long, device=M.DEV), c0)[0]
        want_p = torch.softmax(lc0.masked_fill(~legal0, -float("inf")), -1)
        self.assertTrue(torch.allclose(seen_probs[0], want_p, atol=1e-5))

    def test_vectorized_tables_off_scores_match_column_loop(self):
        model = FakeModel84()
        x = torch.zeros(4, M.COLS, dtype=torch.long, device=M.DEV)
        x[:, [0, 10, 48, 70]] = 2
        t = torch.full((4,), 0.8, device=M.DEV)
        lp = model._logprobs(x, t, torch.full((4,), 0.5, device=M.DEV), tables=False)
        lpn = model._logprobs(x, t, torch.full((4,), M.NAN, device=M.DEV), tables=False)
        masked = x == 0
        cols = masked.any(0).nonzero().flatten().tolist()
        for rule in ("confidence", "margin", "entropy", "norm_entropy"):
            s_vec, _, _ = S._score_adaptive_tables_off(lp, lpn, masked, 2.0, True, (1.0, 1.0), (1.0, 1.0), rule, None)
            s_col, _ = S._score_confidence_pass(model, x, lp, lpn, None, masked, cols, 2.0, True, (1.0, 1.0), (1.0, 1.0),
                                                False, False, None, tables=False, score_rule=rule)
            self.assertTrue(torch.allclose(s_vec[masked], s_col[masked], atol=1e-5), f"{rule} vectorized mismatch")
            self.assertTrue(bool(torch.isneginf(s_vec[~masked]).all()))
            self.assertTrue(bool(torch.isneginf(s_col[~masked]).all()))

    def test_decoupled_guidance_matches_exact_per_group_math_and_scalar_parity(self):
        def logits(x, t, w):
            n, dev = len(x), x.device
            lp = _uniform_group_logits(n, dev)
            is_cond = w.isfinite().view(n, 1, 1)
            # Species col 0: conditional favors tok 1, unconditional favors tok 2
            p_sp_cond = torch.full((VOCAB_SIZES["species"] - 1,), 0.05 / (VOCAB_SIZES["species"] - 3))
            p_sp_cond[0], p_sp_cond[1] = 0.70, 0.25
            p_sp_null = torch.full((VOCAB_SIZES["species"] - 1,), 0.05 / (VOCAB_SIZES["species"] - 3))
            p_sp_null[0], p_sp_null[1] = 0.25, 0.70
            # Stat col 48: conditional favors val 0, unconditional favors val 1
            p_st_cond = torch.full((SP.NVALUES,), 0.05 / (SP.NVALUES - 2))
            p_st_cond[0], p_st_cond[1] = 0.70, 0.25
            p_st_null = torch.full((SP.NVALUES,), 0.05 / (SP.NVALUES - 2))
            p_st_null[0], p_st_null[1] = 0.25, 0.70
            lp_c, lp_u = _uniform_group_logits(n, dev), _uniform_group_logits(n, dev)
            _set_col_probs(lp_c, 0, p_sp_cond)
            _set_col_probs(lp_u, 0, p_sp_null)
            _set_col_probs(lp_c, M.STAT0, p_st_cond)
            _set_col_probs(lp_u, M.STAT0, p_st_null)
            for k in GROUP_COUNTS:
                lp[k] = torch.where(is_cond, lp_c[k], lp_u[k])
            return lp

        model = FakeModel84(logits)
        x = torch.zeros(4, M.COLS, dtype=torch.long, device=M.DEV)
        t = torch.ones(4, device=M.DEV)
        lp = model._logprobs(x, t, torch.full((4,), 0.5, device=M.DEV), tables=False)
        lpn = model._logprobs(x, t, torch.full((4,), M.NAN, device=M.DEV), tables=False)
        masked = x == 0
        cols = list(range(M.COLS))

        # Vectorized vs column-loop parity for decoupled guidance=(1.0, 2.0) and (0.0, 2.0)
        for g_pair in ((1.0, 2.0), (1.25, 2.0), (0.0, 2.0), (0.0, 0.0)):
            s_vec, g_parts, _ = S._score_adaptive_tables_off(
                lp, lpn, masked, g_pair, True, (1.25, 0.75), (1.0, 1.0), "confidence", None
            )
            s_col, c_parts = S._score_confidence_pass(
                model, x, lp, lpn, None, masked, cols, g_pair, True, (1.25, 0.75), (1.0, 1.0),
                False, False, None, tables=False, score_rule="confidence"
            )
            self.assertTrue(torch.allclose(s_vec, s_col, atol=1e-5), f"vectorized/column mismatch for guidance={g_pair}")
            # Check exact guided logits on species col 0 vs stat col 48
            want_sp = g_pair[0] * lp["species"][:, 0] + (1.0 - g_pair[0]) * lpn["species"][:, 0]
            want_st = g_pair[1] * lp["stat"][:, 0] + (1.0 - g_pair[1]) * lpn["stat"][:, 0]
            self.assertTrue(torch.allclose(g_parts["species"][0][:, 0], want_sp, atol=1e-5))
            self.assertTrue(torch.allclose(g_parts["stat"][0][:, 0], want_st, atol=1e-5))
            self.assertTrue(torch.allclose(c_parts[0][0], want_sp, atol=1e-5))
            self.assertTrue(torch.allclose(c_parts[M.STAT0][0], want_st, atol=1e-5))

        # Tuple (g, g) gives bit-identical draws to scalar g across modes
        for mode in ("confidence", "species_then_confidence", "species_first", "random_perm"):
            a = S.Sampler84(model, mode, tables=False, guidance=2.0).sample(6, ask=0.5, seed=13)
            b = S.Sampler84(model, mode, tables=False, guidance=(2.0, 2.0)).sample(6, ask=0.5, seed=13)
            self.assertTrue(torch.equal(a, b), f"{mode} tuple (2.0, 2.0) differed from scalar 2.0")

        # Sampler84.sample(..., guidance=(1.0, 2.0)) override works and rejects invalid tuple length
        out = S.Sampler84(model, "confidence", tables=False).sample(4, ask=0.5, guidance=(1.0, 2.0), temperature=(1.25, 0.75), seed=5)
        self.assertFalse(bool((out == 0).any()))
        with self.assertRaises(ValueError):
            S.Sampler84(model, "confidence", tables=False, guidance=(1.0, 2.0, 3.0))

    def test_zero_guidance_matches_unconditional_prior_without_nan(self):
        def logits_with_neginf(x, t, w):
            lp = FakeModel84()._base_logits(x, t, w)
            # Put -inf on an impossible token in conditional logits to verify 0 * (-inf) never produces NaN
            if bool(w.isfinite().any()):
                lp["species"][:, :, -1] = -float("inf")
            return lp

        model = FakeModel84(logits_with_neginf)
        for mode in ("confidence", "species_then_confidence", "species_first"):
            x_g0 = S.Sampler84(model, mode, tables=False, guidance=0.0).sample(6, ask=0.5, seed=21)
            x_uncond = S.Sampler84(model, mode, tables=False, guidance=1.0).sample(6, ask=None, seed=21)
            self.assertTrue(torch.equal(x_g0, x_uncond), f"{mode} guidance=0.0 did not match unconditional ask=None")

    def test_carried_state_advances_both_streams_under_decoupled_guidance(self):
        class CarryFakeModel(FakeModel84):
            def __init__(self):
                super().__init__()
                self.nets = [(SimpleNamespace(carry=True), 1.0)]
                self.stream_calls = {"ask": 0, "none": 0}

            def _logprobs(self, x, t, w, loops=None, state=None, keep=None, tables=True, al=None):
                key = "ask" if bool(w.isfinite().any()) else "none"
                self.stream_calls[key] += 1
                if keep is not None:
                    keep.append(self.stream_calls[key])
                return self._base_logits(x, t, w)

        model_sf = CarryFakeModel()
        S.Sampler84(model_sf, "species_first", tables=False, guidance=(1.0, 2.0)).sample(4, ask=0.5, seed=3)
        self.assertEqual(model_sf.stream_calls, {"ask": M.COLS, "none": M.COLS})

        model_rp = CarryFakeModel()
        S.Sampler84(model_rp, "random_perm", tables=False, guidance=(1.0, 2.0)).sample(4, ask=0.5, seed=3)
        self.assertEqual(model_rp.stream_calls, {"ask": M.COLS, "none": M.COLS})


class ProbeDiagnostics(unittest.TestCase):
    def test_species_pass_timing_and_cross_edit_distance(self):
        import numpy as np
        import tables_off_orders_probe84 as P

        sf = P._species_and_field_timing(np.array([M.ORDER, M.ORDER], dtype=np.int16))
        self.assertEqual((sf["first_species_pass"], sf["sixth_species_pass"]), (1.0, 6.0))
        pk = P._species_and_field_timing(np.array([S.POKEMON_ORDER], dtype=np.int16))
        self.assertEqual((pk["first_species_pass"], pk["sixth_species_pass"]), (1.0, 71.0))
        rv = P._species_and_field_timing(np.array([S.REVERSE_ORDER], dtype=np.int16))
        self.assertEqual((rv["first_species_pass"], rv["sixth_species_pass"]), (79.0, 84.0))

        self.assertEqual(P._cross_edit_distance([M.ORDER], [M.ORDER]), 0.0)
        self.assertGreater(P._cross_edit_distance([M.ORDER], [S.REVERSE_ORDER]), 0.9)

    def test_balanced_orders_span_all_seeds_and_arm_precedence_preserved(self):
        import numpy as np
        import tables_off_orders_probe84 as P

        cells = [
            dict(numerator=4, first_orders=np.full((64, 84), seed, dtype=np.int16))
            for seed in (1, 2, 3)
        ]
        sampled = P._balanced_orders_by_ask(cells, 18)[4]
        self.assertEqual(set(sampled[:, 0].tolist()), {1, 2, 3})

        model = FakeModel84()
        # Preserves original precedence: a mode with a resolved arm keeps its resolved arm
        self.assertEqual(S.Sampler84(model, decoder="random", arm="rand_remask_conf", tables=True).arm, "rand_plain")
        self.assertEqual(S.Sampler84(model, "rand_remask_conf", tables=True).arm, "rand_remask_conf")

    def test_new_modes_work_with_tables_true_on_permissive_model(self):
        class PermissiveModel(FakeModel84):
            def _legal_parts(self, x, c, lookahead=False, al=None):
                return self._unmasked_parts(x, c)

        model = PermissiveModel()
        with mock.patch.object(M, "allowed", return_value={}):
            for mode in ("margin", "norm_entropy", "surest_draw", "random_perm"):
                x = S.Sampler84(model, mode, tables=True, lookahead=False).sample(3, ask=0.5, guidance=2.0, seed=4)
                self.assertFalse(bool((x == 0).any()), f"{mode} left [MASK] with tables=True")


if __name__ == "__main__":
    unittest.main()
