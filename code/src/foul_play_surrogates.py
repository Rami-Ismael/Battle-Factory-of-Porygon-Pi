"""Slot-order-invariant Foul Play surrogate models for MAP-Elites (issue #507, map #497).

Four pre-registered team-only surrogate families predicting both 49-opponent weighted
Foul Play deterministic argmax win rate (`wr49`) and mean battle length in turns (`turns49`):

  surr_ridge_bag49          Bag-of-fields ridge (49-opponent baseline; #419 FeatureMap)
  surr_ridge_species_bound  Species-bound ridge (+ species-item/ability/alignment, per-species SP, functional indicators)
  surr_xgb_species_bound    Species-bound XGBoost (official xgboost over the species-bound feature matrix)
  surr_deepsets_mlp         Deep Sets 3-MLP ensemble (shared per-Pokemon encoder -> symmetric pooling -> joint head)

Plus control (`surr_train_mean`) and raw ablations (`use_functional_indicators=False`).
Every surrogate is strictly fold-local (zero test-fold vocab/scaler leakage) and bit-for-bit
slot-order invariant (`max_abs_diff == 0.0` under arbitrary 6-slot permutations).
"""
from __future__ import annotations

import atexit
import itertools
import json
import math
import multiprocessing as mp
import sys
import time
from collections import Counter
from pydantic import BaseModel, ConfigDict
from typing import Any

import numpy as np

import foul_play_matchup_predictor as MP
import item_mismatch_audit as IMA

STATS = MP.STATS
LAM_GRID = MP.LAM_GRID
PAIR_MULT = MP.PAIR_MULT
BOUND_MULTS = (1.0, 3.0)
FUNC_LAM_GRID = (1.0, 3.0, 10.0, 30.0)
MIN_PAIR = MP.MIN_PAIR
MIN_BOUND = 2
MIN_SP_SPECIES = 5

TERRAIN_EXTENDER_TRIGGERS = frozenset(
    {
        "electricterrain", "grassyterrain", "mistyterrain", "psychicterrain",
        "electricsurge", "grassysurge", "mistysurge", "psychicsurge",
        "hadronengine", "seedsower",
    }
)
FUNCTIONAL_FEATURE_NAMES = (
    "func:dead_wrong_mega_stone",
    "func:dead_type_boost",
    "func:dead_resist_berry",
    "func:dead_stat_boost",
    "func:dead_utility",
    "func:empty_item",
    "func:active_mega_stone",
    "func:active_type_boost",
    "func:active_resist_berry",
    "func:wasted_atk_sp",
    "func:wasted_spa_sp",
    "func:ob_ratio_mean",
    "func:ob_ratio_sd",
)
N_DISCRETE_FUNC_COUNTS = 9


def _load_mega_stone_users() -> dict[str, frozenset[str]]:
    raw = json.loads((IMA.DATA_DIR / "items.json").read_text())
    items = {}
    if all(k.isdigit() for k in raw):
        for g in sorted(raw, key=int):
            items.update(raw[g])
    else:
        items = raw
    users: dict[str, frozenset[str]] = {}
    for k, v in items.items():
        ms = v.get("megaStone")
        if isinstance(ms, dict) and ms:
            allowed = frozenset({IMA.norm(sp) for sp in ms.keys()} | {IMA.norm(sp) for sp in ms.values()})
            users[IMA.norm(k)] = allowed
            if v.get("name"):
                users[IMA.norm(v["name"])] = allowed
    return users


ATTACK_ONLY_BOOST_ITEMS = frozenset({"lifeorb", "expertbelt", "shellbell", "scopelens", "metronome", "kingsrock"})
MEGA_STONE_USERS = _load_mega_stone_users()
SOUND_MOVES = frozenset(IMA.norm(k) for k, v in IMA._MOVES.items() if (v.get("flags") or {}).get("sound"))
MULTIHIT_MOVES = frozenset(IMA.norm(k) for k, v in IMA._MOVES.items() if v.get("multihit"))
IMPERFECT_ACCURACY_MOVES = frozenset(
    IMA.norm(k)
    for k, v in IMA._MOVES.items()
    if isinstance(v.get("accuracy"), (int, float)) and not isinstance(v.get("accuracy"), bool) and v["accuracy"] < 100
)

NATURE_MODS = {
    "adamant": ("Atk", "SpA"), "bold": ("Def", "Atk"), "brave": ("Atk", "Spe"),
    "calm": ("SpD", "Atk"), "careful": ("SpD", "SpA"), "gentle": ("SpD", "Def"),
    "hasty": ("Spe", "Def"), "impish": ("Def", "SpA"), "jolly": ("Spe", "SpA"),
    "lax": ("Def", "SpD"), "lonely": ("Atk", "Def"), "mild": ("SpA", "Def"),
    "modest": ("SpA", "Atk"), "naive": ("Spe", "SpD"), "naughty": ("Atk", "SpD"),
    "quiet": ("SpA", "Spe"), "rash": ("SpA", "SpD"), "relaxed": ("Def", "Spe"),
    "sassy": ("SpD", "Spe"), "timid": ("Spe", "Atk"),
}
STAT_TO_DEX = {"HP": "hp", "Atk": "atk", "Def": "def", "SpA": "spa", "SpD": "spd", "Spe": "spe"}


def _norm(text: str | None) -> str:
    return MP._norm(text)


def slot_canonical_key(slot: dict[str, Any]) -> tuple[Any, ...]:
    """Deterministic canonical key for sorting a team's 6 slots without losing information."""
    evs = slot.get("evs") or {}
    return (
        _norm(slot.get("species")),
        _norm(slot.get("item")),
        _norm(slot.get("ability")),
        _norm(slot.get("nature")),
        tuple(sorted(_norm(m) for m in slot.get("moves", ()))),
        tuple(int(evs.get(st, 0)) for st in STATS),
    )


def canonicalize_team(team: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Sort the 6 slots of a team into canonical order for exact IEEE-754 set invariance."""
    return sorted(team, key=slot_canonical_key)


def slot_ob_ratio(slot: dict[str, Any]) -> float:
    """Level-50 Champions static offense/bulk ratio for one slot (0.0 fallback for unknown species)."""
    entry = IMA._DEX.get(_norm(slot.get("species")))
    if not entry or "baseStats" not in entry:
        return 0.0
    base = entry["baseStats"]
    up, dn = NATURE_MODS.get(_norm(slot.get("nature")), (None, None))
    evs = slot.get("evs") or {}
    st = {}
    for k in STATS:
        sp = int(evs.get(k, 0))
        b = int(base[STAT_TO_DEX[k]])
        if k == "HP":
            st[k] = b + sp + 75
        else:
            mult = 1.1 if k == up else (0.9 if k == dn else 1.0)
            st[k] = math.floor((b + sp + 20) * mult)
    return float(math.log(max(st["Atk"], st["SpA"], 1)) - 0.5 * math.log(max(st["HP"] * (st["Def"] + st["SpD"]) / 2.0, 1.0)))


def slot_move_categories(slot: dict[str, Any]) -> tuple[bool, bool]:
    """Return (has_physical_move, has_special_move) from deterministic move metadata."""
    has_phys = False
    has_spec = False
    for mv_name in slot.get("moves", ()):
        mv = IMA._MOVES.get(_norm(mv_name))
        if not mv:
            continue
        cat = mv.get("category")
        if cat == "Physical":
            has_phys = True
        elif cat == "Special":
            has_spec = True
    return has_phys, has_spec


def _is_dead_stat_boost(item_id: str, species_id: str, ability_id: str, has_phys: bool, has_spec: bool, n_status: int) -> bool:
    dex_entry = IMA._DEX.get(species_id) or {}
    checks = (
        item_id in ("muscleband", "choiceband") and not has_phys,
        item_id in ("wiseglasses", "choicespecs") and not has_spec,
        item_id in ATTACK_ONLY_BOOST_ITEMS and not (has_phys or has_spec),
        item_id == "lightball" and not species_id.startswith("pikachu"),
        item_id == "eviolite" and not dex_entry.get("evos"),
        item_id == "boosterenergy" and ability_id not in ("protosynthesis", "quarkdrive"),
        item_id == "assaultvest" and n_status >= 2,
    )
    return any(checks)


def _is_dead_utility(item_id: str, ability_id: str, move_ids: set[str]) -> bool:
    checks = (
        item_id == "lightclay" and not (move_ids & IMA.SCREEN_MOVES),
        item_id in IMA.WEATHER_ROCKS and not ((move_ids | {ability_id}) & set(IMA.WEATHER_ROCKS[item_id])),
        item_id == "terrainextender" and not ((move_ids | {ability_id}) & TERRAIN_EXTENDER_TRIGGERS),
        item_id == "bigroot" and not (move_ids & IMA.DRAIN_MOVES),
        item_id == "throatspray" and not (move_ids & SOUND_MOVES),
        item_id == "roomservice" and "trickroom" not in move_ids,
        item_id == "loadeddice" and not (move_ids & MULTIHIT_MOVES),
        item_id in ("widelens", "zoomlens") and not (move_ids & IMPERFECT_ACCURACY_MOVES),
    )
    return any(checks)


def classify_slot_item_category(slot: dict[str, Any]) -> str:
    """Classify one slot into an orthogonal functional item category (zero label leakage)."""
    info = IMA.classify_slot_item(slot)
    item_id = info["item_id"]
    if item_id == "":
        return "empty_item"
    species_id = info["species_id"]
    if item_id in MEGA_STONE_USERS:
        return "active_mega_stone" if species_id in MEGA_STONE_USERS[item_id] else "dead_wrong_mega_stone"
    if info["type_boost_dead"]:
        return "dead_type_boost"
    if item_id in IMA.TYPE_BOOST_ITEMS:
        return "active_type_boost"
    if info["resist_berry_dead"]:
        return "dead_resist_berry"
    if item_id in IMA.SE_RESIST_BERRIES or item_id == "chilanberry":
        return "active_resist_berry"
    ability_id = _norm(slot.get("ability"))
    move_ids = {_norm(m) for m in slot.get("moves", ()) if m}
    has_phys, has_spec = slot_move_categories(slot)
    n_status = sum(1 for m in slot.get("moves", ()) if (IMA._MOVES.get(_norm(m)) or {}).get("category") == "Status")
    if _is_dead_stat_boost(item_id, species_id, ability_id, has_phys, has_spec, n_status):
        return "dead_stat_boost"
    if _is_dead_utility(item_id, ability_id, move_ids):
        return "dead_utility"
    return "active_other"


def slot_functional_features(slot: dict[str, Any]) -> np.ndarray:
    """11 orthogonal deterministic game-rule synergy indicators for one slot (zero label leakage)."""
    cat = classify_slot_item_category(slot)
    evs = slot.get("evs") or {}
    has_phys, has_spec = slot_move_categories(slot)
    wasted_atk = float(evs.get("Atk", 0)) if not has_phys else 0.0
    wasted_spa = float(evs.get("SpA", 0)) if not has_spec else 0.0
    return np.array(
        [
            float(cat == "dead_wrong_mega_stone"),
            float(cat == "dead_type_boost"),
            float(cat == "dead_resist_berry"),
            float(cat == "dead_stat_boost"),
            float(cat == "dead_utility"),
            float(cat == "empty_item"),
            float(cat == "active_mega_stone"),
            float(cat == "active_type_boost"),
            float(cat == "active_resist_berry"),
            wasted_atk,
            wasted_spa,
        ],
        dtype=np.float64,
    )


def _team_functional_summary(team: list[dict[str, Any]]) -> np.ndarray:
    """13 permutation-invariant deterministic team synergy & offense/bulk summaries."""
    mat = np.stack([slot_functional_features(s) for s in team])
    ob = np.array([slot_ob_ratio(s) for s in team], dtype=np.float64)
    return np.concatenate([mat.sum(axis=0), [float(ob.mean()), float(ob.std())]])


def _slot_sp_vector(slot: dict[str, Any]) -> np.ndarray:
    """8 per-slot Stat Point descriptors: 6 stats, total SP, offense minus bulk SP."""
    evs = slot.get("evs") or {}
    v = np.array([float(evs.get(st, 0)) for st in STATS], dtype=np.float64)
    total = float(v.sum())
    off_minus_bulk = float(max(v[1], v[3]) + v[5] - (v[0] + v[2] + v[4]))
    return np.concatenate([v, [total, off_minus_bulk]])


# ---------------------------------------------------------------- species-bound feature map
def _collect_species_bound_vocab(teams: list[list[dict[str, Any]]]) -> tuple[Counter, Counter, Counter, Counter]:
    sp_item: Counter = Counter()
    sp_abil: Counter = Counter()
    sp_nat: Counter = Counter()
    sp_count: Counter = Counter()
    for team in teams:
        for slot in team:
            sp = _norm(slot.get("species"))
            if not sp:
                continue
            sp_count[sp] += 1
            it = _norm(slot.get("item"))
            ab = _norm(slot.get("ability"))
            na = _norm(slot.get("nature"))
            if it:
                sp_item[(sp, it)] += 1
            if ab:
                sp_abil[(sp, ab)] += 1
            if na:
                sp_nat[(sp, na)] += 1
    return sp_item, sp_abil, sp_nat, sp_count


class SpeciesBoundFeatureMap(BaseModel):
    """Slot-order-invariant encoder combining bag-of-fields with within-Pokemon species-bound features."""

    model_config = ConfigDict(extra='forbid', arbitrary_types_allowed=True)

    base_map: MP.FeatureMap
    bound_idx: dict[tuple[str, str, str], int]
    species_stat_idx: dict[str, int]
    sp_mean: np.ndarray
    sp_sd: np.ndarray
    func_mean: np.ndarray
    func_sd: np.ndarray
    use_functional_indicators: bool

    @property
    def n_base(self) -> int:
        return self.base_map.dim

    @property
    def n_bound(self) -> int:
        return len(self.bound_idx)

    @property
    def n_sp_block(self) -> int:
        return len(self.species_stat_idx) * 8

    @property
    def n_func(self) -> int:
        return len(self.func_mean) if self.use_functional_indicators else 0

    @property
    def dim(self) -> int:
        return self.n_base + self.n_bound + self.n_sp_block + self.n_func

    @property
    def feature_names(self) -> list[str]:
        names = list(self.base_map.feature_names)
        bound_names = [""] * self.n_bound
        for (kind, sp, val), i in self.bound_idx.items():
            bound_names[i] = f"bound_{kind}:{sp}@{val}"
        names.extend(bound_names)
        sp_suffix = (*STATS, "total", "off_bulk")
        for sp in sorted(self.species_stat_idx, key=lambda s: self.species_stat_idx[s]):
            names.extend(f"sp_{sp}:{suf}" for suf in sp_suffix)
        if self.use_functional_indicators:
            names.extend(FUNCTIONAL_FEATURE_NAMES)
        return names

    @classmethod
    def fit(
        cls,
        teams: list[list[dict[str, Any]]],
        *,
        min_pair: int = MIN_PAIR,
        min_bound: int = MIN_BOUND,
        min_sp_species: int = MIN_SP_SPECIES,
        use_functional_indicators: bool = True,
    ) -> SpeciesBoundFeatureMap:
        base_map = MP.FeatureMap.fit(teams, min_pair=min_pair)
        sp_item, sp_abil, sp_nat, sp_count = _collect_species_bound_vocab(teams)
        bound_idx: dict[tuple[str, str, str], int] = {}
        off = 0
        for kind, counter in (("item", sp_item), ("ability", sp_abil), ("nature", sp_nat)):
            for sp, val in sorted(k for k, c in counter.items() if c >= min_bound):
                bound_idx[(kind, sp, val)] = off
                off += 1
        kept_sp = sorted(sp for sp, c in sp_count.items() if c >= min_sp_species)
        species_stat_idx = {sp: i for i, sp in enumerate(kept_sp)}
        all_slot_sp = np.stack([_slot_sp_vector(s) for t in teams for s in t])
        sp_mean = all_slot_sp.mean(axis=0)
        sp_sd = np.where(all_slot_sp.std(axis=0) > 1e-8, all_slot_sp.std(axis=0), 1.0)
        func_mat = np.stack([_team_functional_summary(t) for t in teams])
        func_mean = func_mat.mean(axis=0)
        raw_sd = func_mat.std(axis=0)
        func_sd = np.where(raw_sd > 1e-8, raw_sd, 1.0)
        # Floor SD of discrete dead/active item counts at 0.5 so rare categories (e.g. wrong Mega Stone) never amplify noise.
        func_sd[:N_DISCRETE_FUNC_COUNTS] = np.maximum(func_sd[:N_DISCRETE_FUNC_COUNTS], 0.5)
        return cls(
            base_map=base_map,
            bound_idx=bound_idx,
            species_stat_idx=species_stat_idx,
            sp_mean=sp_mean,
            sp_sd=sp_sd,
            func_mean=func_mean,
            func_sd=func_sd,
            use_functional_indicators=use_functional_indicators,
        )

    def _encode_one(self, team: list[dict[str, Any]]) -> np.ndarray:
        canon = canonicalize_team(team)
        x = np.zeros(self.dim, dtype=np.float64)
        x[: self.n_base] = self.base_map._encode_one(canon)
        b_off = self.n_base
        s_off = b_off + self.n_bound
        for slot in canon:
            sp = _norm(slot.get("species"))
            for kind in ("item", "ability", "nature"):
                idx = self.bound_idx.get((kind, sp, _norm(slot.get(kind))))
                if idx is not None:
                    x[b_off + idx] += 1.0
            sp_i = self.species_stat_idx.get(sp)
            if sp_i is not None:
                z = (_slot_sp_vector(slot) - self.sp_mean) / self.sp_sd
                x[s_off + sp_i * 8 : s_off + (sp_i + 1) * 8] += z
        if self.use_functional_indicators:
            f_off = s_off + self.n_sp_block
            x[f_off:] = (_team_functional_summary(canon) - self.func_mean) / self.func_sd
        return x

    def transform(self, teams: list[list[dict[str, Any]]]) -> np.ndarray:
        return np.stack([self._encode_one(t) for t in teams])

    def penalty_vector(self, lam_s: float, lam_p: float, lam_b: float, lam_f: float | None = None) -> np.ndarray:
        parts = [
            self.base_map.penalty_vector(lam_s, lam_p),
            np.full(self.n_bound + self.n_sp_block, float(lam_b), dtype=np.float64),
        ]
        if self.use_functional_indicators:
            lf = float(lam_s if lam_f is None else lam_f)
            parts.append(np.full(self.n_func, lf, dtype=np.float64))
        return np.concatenate(parts)


# ---------------------------------------------------------------- ridge heads (with posterior SD)
class _DualTargetRidgeHead(BaseModel):
    model_config = ConfigDict(extra='forbid', arbitrary_types_allowed=True)

    w_unpen: np.ndarray
    w_pen: np.ndarray
    lam_s: float
    lam_b: float
    lam_f: float
    loocv_mse: float
    cov_factor: np.ndarray
    sigma_resid: float

    def predict(self, X_pen: np.ndarray) -> np.ndarray:
        U = np.ones((len(X_pen), 1), dtype=np.float64)
        return U @ self.w_unpen + X_pen @ self.w_pen

    def predict_with_std(self, X_pen: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        U = np.ones((len(X_pen), 1), dtype=np.float64)
        X = np.hstack([U, X_pen])
        pred = self.predict(X_pen)
        proj = X @ self.cov_factor
        std = self.sigma_resid * np.sqrt(1.0 + np.sum(proj * proj, axis=1))
        return pred, std


def _fit_ridge_head(X_pen: np.ndarray, y: np.ndarray, pen_fn, grid: list[tuple[float, float, float]]) -> _DualTargetRidgeHead:
    n = len(y)
    U = np.ones((n, 1), dtype=np.float64)
    best = None
    for lam_s, lam_b, lam_f in grid:
        pen = pen_fn(lam_s, lam_b, lam_f)
        mse, w_u, w_p = MP.solve_ridge_with_loocv(U, X_pen, y, pen)
        if best is None or mse < best[0]:
            best = (mse, lam_s, lam_b, lam_f, w_u, w_p, pen)
    mse, lam_s, lam_b, lam_f, w_u, w_p, pen = best
    X = np.hstack([U, X_pen])
    full_pen = np.concatenate([np.zeros(1, dtype=np.float64), pen])
    A = X.T @ X + np.diag(full_pen)
    L_a = np.linalg.cholesky(A)
    cov_factor = np.linalg.solve(L_a, np.eye(A.shape[0], dtype=np.float64)).T
    h_proj = X @ cov_factor
    df = float(np.sum(h_proj * h_proj))
    w = np.concatenate([w_u, w_p])
    resid = y - X @ w
    sigma_resid = float(np.sqrt(np.sum(resid**2) / max(n - df, 1.0)))
    return _DualTargetRidgeHead(
        w_unpen=w_u,
        w_pen=w_p,
        lam_s=lam_s,
        lam_b=lam_b,
        lam_f=lam_f,
        loocv_mse=mse,
        cov_factor=cov_factor,
        sigma_resid=sigma_resid,
    )


class TrainMeanSurrogate(BaseModel):
    """Zero-information control predicting training-fold means."""

    model_config = ConfigDict(extra='forbid')

    mean_wr: float
    mean_turns: float
    sd_wr: float
    sd_turns: float
    fit_seconds: float
    meta: dict[str, Any]

    @classmethod
    def fit(cls, teams: list[list[dict[str, Any]]], wr: np.ndarray, turns: np.ndarray, *, seed: int = 419) -> TrainMeanSurrogate:
        _ = (teams, seed)
        t0 = time.perf_counter()
        w, tu = np.asarray(wr, dtype=np.float64), np.asarray(turns, dtype=np.float64)
        return cls(
            mean_wr=float(w.mean()),
            mean_turns=float(tu.mean()),
            sd_wr=float(w.std()),
            sd_turns=float(tu.std()),
            fit_seconds=time.perf_counter() - t0,
            meta={"family": "train_mean"},
        )

    def predict(self, teams: list[list[dict[str, Any]]]) -> tuple[np.ndarray, np.ndarray]:
        n = len(teams)
        return np.full(n, self.mean_wr, dtype=np.float64), np.full(n, self.mean_turns, dtype=np.float64)

    def predict_with_std(self, teams: list[list[dict[str, Any]]]) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        p_w, p_t = self.predict(teams)
        return p_w, np.full(len(teams), self.sd_wr, dtype=np.float64), p_t, np.full(len(teams), self.sd_turns, dtype=np.float64)


class _RidgeSurrogateMixin:
    fmap: Any
    wr_head: _DualTargetRidgeHead
    turns_head: _DualTargetRidgeHead

    def predict(self, teams: list[list[dict[str, Any]]]) -> tuple[np.ndarray, np.ndarray]:
        X = self.fmap.transform(teams)
        return np.clip(self.wr_head.predict(X), 0.0, 1.0), np.maximum(self.turns_head.predict(X), 1.0)

    def predict_with_std(self, teams: list[list[dict[str, Any]]]) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        X = self.fmap.transform(teams)
        p_wr, s_wr = self.wr_head.predict_with_std(X)
        p_tu, s_tu = self.turns_head.predict_with_std(X)
        return np.clip(p_wr, 0.0, 1.0), s_wr, np.maximum(p_tu, 1.0), s_tu


class BagOfFieldsRidgeSurrogate(_RidgeSurrogateMixin, BaseModel):
    """Baseline #419 bag-of-fields ridge refit on 49-opponent win rate and mean battle turns."""

    model_config = ConfigDict(extra='forbid')

    fmap: MP.FeatureMap
    wr_head: _DualTargetRidgeHead
    turns_head: _DualTargetRidgeHead
    fit_seconds: float
    meta: dict[str, Any]

    @classmethod
    def fit(
        cls,
        teams: list[list[dict[str, Any]]],
        wr: np.ndarray,
        turns: np.ndarray,
        *,
        seed: int = 419,
        min_pair: int = MIN_PAIR,
        lam_grid: tuple[float, ...] = LAM_GRID,
    ) -> BagOfFieldsRidgeSurrogate:
        _ = seed
        t0 = time.perf_counter()
        fmap = MP.FeatureMap.fit(teams, min_pair=min_pair)
        X = fmap.transform(teams)
        grid = [(lam, lam * PAIR_MULT, lam) for lam in lam_grid]
        pen_fn = lambda ls, lp, _lf: fmap.penalty_vector(ls, lp)
        wr_head = _fit_ridge_head(X, np.asarray(wr, dtype=np.float64), pen_fn, grid)
        turns_head = _fit_ridge_head(X, np.asarray(turns, dtype=np.float64), pen_fn, grid)
        dt = time.perf_counter() - t0
        meta = {
            "family": "ridge_bag49",
            "n_features": fmap.dim,
            "wr_lam_s": wr_head.lam_s,
            "turns_lam_s": turns_head.lam_s,
            "wr_loocv_rmse": float(np.sqrt(wr_head.loocv_mse)),
            "turns_loocv_rmse": float(np.sqrt(turns_head.loocv_mse)),
        }
        return cls(fmap=fmap, wr_head=wr_head, turns_head=turns_head, fit_seconds=dt, meta=meta)


class SpeciesBoundRidgeSurrogate(_RidgeSurrogateMixin, BaseModel):
    """Slot-order-invariant species-bound ridge surrogate (exact LOOCV tuned)."""

    model_config = ConfigDict(extra='forbid')

    fmap: SpeciesBoundFeatureMap
    wr_head: _DualTargetRidgeHead
    turns_head: _DualTargetRidgeHead
    fit_seconds: float
    meta: dict[str, Any]

    @classmethod
    def fit(
        cls,
        teams: list[list[dict[str, Any]]],
        wr: np.ndarray,
        turns: np.ndarray,
        *,
        seed: int = 419,
        min_pair: int = MIN_PAIR,
        min_bound: int = MIN_BOUND,
        min_sp_species: int = MIN_SP_SPECIES,
        use_functional_indicators: bool = True,
        func_lam_grid: tuple[float, ...] = FUNC_LAM_GRID,
        lam_grid: tuple[float, ...] = LAM_GRID,
    ) -> SpeciesBoundRidgeSurrogate:
        _ = seed
        t0 = time.perf_counter()
        fmap = SpeciesBoundFeatureMap.fit(
            teams,
            min_pair=min_pair,
            min_bound=min_bound,
            min_sp_species=min_sp_species,
            use_functional_indicators=use_functional_indicators,
        )
        X = fmap.transform(teams)
        f_opts = func_lam_grid if use_functional_indicators else (1.0,)
        grid = [(ls, ls * bm, lf) for ls in lam_grid for bm in BOUND_MULTS for lf in f_opts if not use_functional_indicators or lf <= ls]
        pen_fn = lambda ls, lb, lf: fmap.penalty_vector(ls, ls * PAIR_MULT, lb, lf)
        wr_head = _fit_ridge_head(X, np.asarray(wr, dtype=np.float64), pen_fn, grid)
        turns_head = _fit_ridge_head(X, np.asarray(turns, dtype=np.float64), pen_fn, grid)
        dt = time.perf_counter() - t0
        meta = {
            "family": "ridge_species_bound",
            "use_functional_indicators": use_functional_indicators,
            "n_features": fmap.dim,
            "n_bound": fmap.n_bound,
            "n_sp_block": fmap.n_sp_block,
            "n_func": fmap.n_func,
            "wr_lam_s": wr_head.lam_s,
            "wr_lam_b": wr_head.lam_b,
            "wr_lam_f": wr_head.lam_f,
            "turns_lam_s": turns_head.lam_s,
            "turns_lam_b": turns_head.lam_b,
            "turns_lam_f": turns_head.lam_f,
            "wr_loocv_rmse": float(np.sqrt(wr_head.loocv_mse)),
            "turns_loocv_rmse": float(np.sqrt(turns_head.loocv_mse)),
        }
        return cls(fmap=fmap, wr_head=wr_head, turns_head=turns_head, fit_seconds=dt, meta=meta)


# ---------------------------------------------------------------- species-bound XGBoost
XGB_GRID = tuple(
    (depth, reg_lambda, colsample)
    for depth, reg_lambda, colsample in itertools.product((2, 3, 4), (5.0, 20.0), (0.3, 0.6))
)


def _xgb_params(depth: int, reg_lam: float, colsample: float, seed: int) -> dict[str, Any]:
    return {
        "objective": "reg:squarederror",
        "eval_metric": "rmse",
        "eta": 0.05,
        "max_depth": depth,
        "min_child_weight": 5.0,
        "subsample": 0.8,
        "colsample_bytree": colsample,
        "lambda": reg_lam,
        "alpha": 0.1,
        "tree_method": "hist",
        "seed": seed,
        "nthread": 1,
        "verbosity": 0,
    }


def _xgb_fit_local(
    X: np.ndarray,
    y: np.ndarray,
    seed: int,
    grid: tuple[tuple[int, float, float], ...],
    n_inner_folds: int,
    n_bag: int,
) -> tuple[list[bytes], dict[str, Any]]:
    import xgboost as xgb

    rng = np.random.default_rng(seed)
    n = len(y)
    perm = rng.permutation(n)
    k = min(n_inner_folds, max(2, n // 5))
    inner_folds = [perm[i::k] for i in range(k)]

    best = None
    for depth, reg_lam, colsample in grid:
        oof = np.zeros(n, dtype=np.float64)
        best_iters = []
        for fi, va_idx in enumerate(inner_folds):
            tr_mask = np.ones(n, dtype=bool)
            tr_mask[va_idx] = False
            dtr = xgb.DMatrix(X[tr_mask], label=y[tr_mask])
            dva = xgb.DMatrix(X[va_idx], label=y[va_idx])
            booster = xgb.train(
                _xgb_params(depth, reg_lam, colsample, seed + fi),
                dtr,
                num_boost_round=400,
                evals=[(dva, "val")],
                early_stopping_rounds=25,
                verbose_eval=False,
            )
            best_n = int(getattr(booster, "best_iteration", 99)) + 1
            oof[va_idx] = booster.predict(dva, iteration_range=(0, best_n))
            best_iters.append(best_n)
        mse = float(np.mean((oof - y) ** 2))
        if best is None or mse < best[0]:
            best = (mse, depth, reg_lam, colsample, round(float(np.mean(best_iters))))

    mse, depth, reg_lam, colsample, n_est = best
    n_est = max(25, n_est)
    dall = xgb.DMatrix(X, label=y)
    raw_models = [
        bytes(xgb.train(_xgb_params(depth, reg_lam, colsample, seed + 100 + b), dall, num_boost_round=n_est, verbose_eval=False).save_raw("ubj"))
        for b in range(n_bag)
    ]
    info = {
        "max_depth": depth,
        "reg_lambda": reg_lam,
        "colsample_bytree": colsample,
        "n_estimators": n_est,
        "inner_cv_rmse": float(np.sqrt(mse)),
    }
    return raw_models, info


def _xgb_predict_local(raw_models: list[bytes], X: np.ndarray) -> np.ndarray:
    import xgboost as xgb

    dmat = xgb.DMatrix(X)
    preds = []
    for raw in raw_models:
        b = xgb.Booster()
        b.load_model(bytearray(raw))
        preds.append(b.predict(dmat).astype(np.float64))
    return np.stack(preds, axis=0)


def _xgb_worker_main(conn) -> None:
    """Isolated macOS worker process so xgboost's libomp never collides with torch's bundled libomp."""
    while True:
        try:
            msg = conn.recv()
        except EOFError:
            break
        if msg is None:
            break
        cmd = msg[0]
        if cmd == "fit":
            _, X, y, seed, grid, n_inner_folds, n_bag = msg
            t0 = time.perf_counter()
            res = _xgb_fit_local(X, y, seed, grid, n_inner_folds, n_bag)
            conn.send((res, time.perf_counter() - t0))
        elif cmd == "predict":
            _, raw_models, X = msg
            conn.send(_xgb_predict_local(raw_models, X))


_XGB_WORKER: tuple[Any, Any] | None = None


def _get_xgb_worker():
    global _XGB_WORKER
    if _XGB_WORKER is not None and _XGB_WORKER[0].is_alive():
        return _XGB_WORKER[1]
    ctx = mp.get_context("spawn")
    parent_conn, child_conn = ctx.Pipe()
    proc = ctx.Process(target=_xgb_worker_main, args=(child_conn,), daemon=True)
    proc.start()
    child_conn.close()
    _XGB_WORKER = (proc, parent_conn)
    atexit.register(_stop_xgb_worker)
    return parent_conn


def _stop_xgb_worker() -> None:
    global _XGB_WORKER
    if _XGB_WORKER is None:
        return
    proc, conn = _XGB_WORKER
    _XGB_WORKER = None
    try:
        conn.send(None)
        conn.close()
    except Exception:
        pass
    proc.join(timeout=2.0)


def _fit_xgb_single_target(
    X: np.ndarray,
    y: np.ndarray,
    *,
    seed: int,
    grid: tuple[tuple[int, float, float], ...] = XGB_GRID,
    n_inner_folds: int = 4,
    n_bag: int = 3,
) -> tuple[list[bytes], dict[str, Any], float]:
    if sys.platform == "darwin":
        conn = _get_xgb_worker()
        conn.send(("fit", X, y, seed, grid, n_inner_folds, n_bag))
        (raw_models, info), dt = conn.recv()
        return raw_models, info, float(dt)
    t0 = time.perf_counter()
    raw_models, info = _xgb_fit_local(X, y, seed, grid, n_inner_folds, n_bag)
    return raw_models, info, time.perf_counter() - t0


def _predict_xgb_models(raw_models: list[bytes], X: np.ndarray) -> np.ndarray:
    if sys.platform == "darwin":
        conn = _get_xgb_worker()
        conn.send(("predict", raw_models, X))
        return conn.recv()
    return _xgb_predict_local(raw_models, X)


class SpeciesBoundXGBSurrogate(BaseModel):
    """Official xgboost gradient-boosted trees over the slot-order-invariant species-bound feature set."""

    model_config = ConfigDict(extra='forbid')

    fmap: SpeciesBoundFeatureMap
    wr_models: list[bytes]
    turns_models: list[bytes]
    fit_seconds: float
    meta: dict[str, Any]

    @classmethod
    def fit(
        cls,
        teams: list[list[dict[str, Any]]],
        wr: np.ndarray,
        turns: np.ndarray,
        *,
        seed: int = 419,
        min_pair: int = MIN_PAIR,
        min_bound: int = MIN_BOUND,
        min_sp_species: int = MIN_SP_SPECIES,
        use_functional_indicators: bool = True,
        grid: tuple[tuple[int, float, float], ...] = XGB_GRID,
        n_bag: int = 3,
    ) -> SpeciesBoundXGBSurrogate:
        t_feat0 = time.perf_counter()
        fmap = SpeciesBoundFeatureMap.fit(
            teams,
            min_pair=min_pair,
            min_bound=min_bound,
            min_sp_species=min_sp_species,
            use_functional_indicators=use_functional_indicators,
        )
        X = fmap.transform(teams).astype(np.float32)
        t_feat = time.perf_counter() - t_feat0
        wr_models, wr_info, dt_wr = _fit_xgb_single_target(
            X, np.asarray(wr, dtype=np.float64), seed=seed, grid=grid, n_bag=n_bag
        )
        turns_models, turns_info, dt_tu = _fit_xgb_single_target(
            X, np.asarray(turns, dtype=np.float64), seed=seed + 1000, grid=grid, n_bag=n_bag
        )
        dt = t_feat + dt_wr + dt_tu
        meta = {
            "family": "xgb_species_bound",
            "use_functional_indicators": use_functional_indicators,
            "n_features": fmap.dim,
            "n_bag": n_bag,
            "wr": wr_info,
            "turns": turns_info,
        }
        return cls(fmap=fmap, wr_models=wr_models, turns_models=turns_models, fit_seconds=dt, meta=meta)

    def predict_with_std(self, teams: list[list[dict[str, Any]]]) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        X = self.fmap.transform(teams).astype(np.float32)
        wr_stack = _predict_xgb_models(self.wr_models, X)
        tu_stack = _predict_xgb_models(self.turns_models, X)
        return (
            np.clip(wr_stack.mean(axis=0), 0.0, 1.0),
            wr_stack.std(axis=0),
            np.maximum(tu_stack.mean(axis=0), 1.0),
            tu_stack.std(axis=0),
        )

    def predict(self, teams: list[list[dict[str, Any]]]) -> tuple[np.ndarray, np.ndarray]:
        p_wr, _, p_tu, _ = self.predict_with_std(teams)
        return p_wr, p_tu


# ---------------------------------------------------------------- Deep Sets 3-MLP ensemble
def _slot_continuous(slot: dict[str, Any], use_functional_indicators: bool) -> np.ndarray:
    sp_vec = _slot_sp_vector(slot)
    ob = np.array([slot_ob_ratio(slot)], dtype=np.float64)
    if not use_functional_indicators:
        return np.concatenate([sp_vec, ob])
    return np.concatenate([sp_vec, ob, slot_functional_features(slot)])


class DeepSetsEncoder(BaseModel):
    """Fold-local token & continuous feature encoder for 6-slot Deep Sets teams."""

    model_config = ConfigDict(extra='forbid', arbitrary_types_allowed=True)

    species_vocab: dict[str, int]
    ability_vocab: dict[str, int]
    item_vocab: dict[str, int]
    nature_vocab: dict[str, int]
    move_vocab: dict[str, int]
    cont_mean: np.ndarray
    cont_sd: np.ndarray
    use_functional_indicators: bool

    @classmethod
    def fit(cls, teams: list[list[dict[str, Any]]], *, use_functional_indicators: bool = True) -> DeepSetsEncoder:
        sets = {k: set() for k in ("species", "ability", "item", "nature", "move")}
        cont_rows = []
        for team in teams:
            for slot in team:
                for key in ("species", "ability", "item", "nature"):
                    v = _norm(slot.get(key))
                    if v:
                        sets[key].add(v)
                for mv in slot.get("moves", ()):
                    v = _norm(mv)
                    if v:
                        sets["move"].add(v)
                cont_rows.append(_slot_continuous(slot, use_functional_indicators))
        vocabs = {k: {val: i + 1 for i, val in enumerate(sorted(vals))} for k, vals in sets.items()}
        mat = np.stack(cont_rows)
        mean = mat.mean(axis=0)
        sd = np.where(mat.std(axis=0) > 1e-8, mat.std(axis=0), 1.0)
        return cls(
            species_vocab=vocabs["species"],
            ability_vocab=vocabs["ability"],
            item_vocab=vocabs["item"],
            nature_vocab=vocabs["nature"],
            move_vocab=vocabs["move"],
            cont_mean=mean,
            cont_sd=sd,
            use_functional_indicators=use_functional_indicators,
        )

    def encode_batch(self, teams: list[list[dict[str, Any]]], *, canonicalize: bool = True) -> dict[str, np.ndarray]:
        n = len(teams)
        sp_id = np.zeros((n, 6), dtype=np.int64)
        ab_id = np.zeros((n, 6), dtype=np.int64)
        it_id = np.zeros((n, 6), dtype=np.int64)
        na_id = np.zeros((n, 6), dtype=np.int64)
        mv_id = np.zeros((n, 6, 4), dtype=np.int64)
        cont = np.zeros((n, 6, len(self.cont_mean)), dtype=np.float32)
        for bi, team in enumerate(teams):
            slots = canonicalize_team(team) if canonicalize else team
            for si, slot in enumerate(slots[:6]):
                sp_id[bi, si] = self.species_vocab.get(_norm(slot.get("species")), 0)
                ab_id[bi, si] = self.ability_vocab.get(_norm(slot.get("ability")), 0)
                it_id[bi, si] = self.item_vocab.get(_norm(slot.get("item")), 0)
                na_id[bi, si] = self.nature_vocab.get(_norm(slot.get("nature")), 0)
                mvs = sorted(_norm(m) for m in slot.get("moves", ()))[:4] if canonicalize else [_norm(m) for m in slot.get("moves", ())[:4]]
                for mi, mv in enumerate(mvs):
                    mv_id[bi, si, mi] = self.move_vocab.get(mv, 0)
                raw = _slot_continuous(slot, self.use_functional_indicators)
                cont[bi, si] = ((raw - self.cont_mean) / self.cont_sd).astype(np.float32)
        return {"sp": sp_id, "ab": ab_id, "it": it_id, "na": na_id, "mv": mv_id, "cont": cont}


def _build_deepsets_net(enc: DeepSetsEncoder, hidden: int = 96, embed_out: int = 64, dropout: float = 0.25):
    import torch
    import torch.nn as nn

    class _DeepSetsNet(nn.Module):
        def __init__(self):
            super().__init__()
            self.sp_emb = nn.Embedding(len(enc.species_vocab) + 1, 16, padding_idx=0)
            self.ab_emb = nn.Embedding(len(enc.ability_vocab) + 1, 8, padding_idx=0)
            self.it_emb = nn.Embedding(len(enc.item_vocab) + 1, 12, padding_idx=0)
            self.na_emb = nn.Embedding(len(enc.nature_vocab) + 1, 6, padding_idx=0)
            self.mv_emb = nn.Embedding(len(enc.move_vocab) + 1, 16, padding_idx=0)
            in_dim = 16 + 8 + 12 + 6 + 16 + len(enc.cont_mean)
            self.phi = nn.Sequential(
                nn.Linear(in_dim, hidden),
                nn.LayerNorm(hidden),
                nn.SiLU(),
                nn.Dropout(dropout),
                nn.Linear(hidden, embed_out),
                nn.LayerNorm(embed_out),
                nn.SiLU(),
            )
            self.rho = nn.Sequential(
                nn.Linear(embed_out * 2, 64),
                nn.LayerNorm(64),
                nn.SiLU(),
                nn.Dropout(dropout),
                nn.Linear(64, 2),
            )

        def forward(self, sp, ab, it, na, mv, cont):
            mv_sum = self.mv_emb(mv).sum(dim=2)
            slot_x = torch.cat(
                [self.sp_emb(sp), self.ab_emb(ab), self.it_emb(it), self.na_emb(na), mv_sum, cont],
                dim=-1,
            )
            h = self.phi(slot_x)
            pooled = torch.cat([h.mean(dim=1), h.max(dim=1).values], dim=-1)
            return self.rho(pooled)

    return _DeepSetsNet()


def _to_tensors(batch: dict[str, np.ndarray], idx: np.ndarray | None = None):
    import torch

    sl = (lambda a: a[idx]) if idx is not None else (lambda a: a)
    return (
        torch.from_numpy(sl(batch["sp"])),
        torch.from_numpy(sl(batch["ab"])),
        torch.from_numpy(sl(batch["it"])),
        torch.from_numpy(sl(batch["na"])),
        torch.from_numpy(sl(batch["mv"])),
        torch.from_numpy(sl(batch["cont"])),
    )


def _train_deepsets_member(
    enc: DeepSetsEncoder,
    batch: dict[str, np.ndarray],
    y_norm: np.ndarray,
    tr_idx: np.ndarray,
    va_idx: np.ndarray,
    *,
    seed: int,
    max_epochs: int = 220,
    patience: int = 30,
    batch_size: int = 64,
    lr: float = 2e-3,
    weight_decay: float = 3e-2,
):
    import torch

    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    net = _build_deepsets_net(enc)
    opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=weight_decay)
    yv = torch.from_numpy(y_norm[va_idx].astype(np.float32))
    va_tensors = _to_tensors(batch, va_idx)

    best_loss, best_state, best_ep, stale = float("inf"), None, 0, 0
    for ep in range(1, max_epochs + 1):
        net.train()
        order = rng.permutation(tr_idx)
        for start in range(0, len(order), batch_size):
            mb = order[start : start + batch_size]
            opt.zero_grad()
            pred = net(*_to_tensors(batch, mb))
            yt = torch.from_numpy(y_norm[mb].astype(np.float32))
            loss = torch.mean((pred - yt) ** 2)
            loss.backward()
            opt.step()
        net.eval()
        with torch.no_grad():
            vloss = float(torch.mean((net(*va_tensors) - yv) ** 2))
        if vloss < best_loss - 1e-6:
            best_loss = vloss
            best_ep = ep
            best_state = {k: v.detach().clone() for k, v in net.state_dict().items()}
            stale = 0
        else:
            stale += 1
            if stale >= patience:
                break
    net.load_state_dict(best_state)
    net.eval()
    return net, {"best_epoch": best_ep, "best_val_mse": best_loss}


class DeepSetsSurrogate(BaseModel):
    """3-MLP Deep Sets ensemble (Zaheer et al., 2017) jointly predicting (wr49, turns49)."""

    model_config = ConfigDict(extra='forbid', arbitrary_types_allowed=True)

    encoder: DeepSetsEncoder
    members: list[Any]
    y_mean: np.ndarray
    y_sd: np.ndarray
    fit_seconds: float
    meta: dict[str, Any]

    @classmethod
    def fit(
        cls,
        teams: list[list[dict[str, Any]]],
        wr: np.ndarray,
        turns: np.ndarray,
        *,
        seed: int = 419,
        n_members: int = 3,
        use_functional_indicators: bool = True,
        max_epochs: int = 220,
        patience: int = 30,
    ) -> DeepSetsSurrogate:
        t0 = time.perf_counter()
        enc = DeepSetsEncoder.fit(teams, use_functional_indicators=use_functional_indicators)
        batch = enc.encode_batch(teams, canonicalize=True)
        Y = np.column_stack([np.asarray(wr, dtype=np.float64), np.asarray(turns, dtype=np.float64)])
        y_mean = Y.mean(axis=0)
        y_sd = np.where(Y.std(axis=0) > 1e-8, Y.std(axis=0), 1.0)
        y_norm = (Y - y_mean) / y_sd

        n = len(teams)
        rng = np.random.default_rng(seed)
        perm = rng.permutation(n)
        k_val = max(3, min(5, n // 4)) if n >= 12 else 2
        val_slices = [perm[i::k_val] for i in range(k_val)]

        members, member_meta = [], []
        for mi in range(n_members):
            va_idx = val_slices[mi % len(val_slices)]
            tr_mask = np.ones(n, dtype=bool)
            tr_mask[va_idx] = False
            tr_idx = np.where(tr_mask)[0]
            net, info = _train_deepsets_member(
                enc,
                batch,
                y_norm,
                tr_idx,
                va_idx,
                seed=seed + mi * 31,
                max_epochs=max_epochs,
                patience=patience,
            )
            members.append(net)
            member_meta.append(info)
        dt = time.perf_counter() - t0
        n_params = sum(p.numel() for p in members[0].parameters())
        meta = {
            "family": "deepsets_mlp",
            "use_functional_indicators": use_functional_indicators,
            "n_members": n_members,
            "params_per_member": int(n_params),
            "members": member_meta,
        }
        return cls(encoder=enc, members=members, y_mean=y_mean, y_sd=y_sd, fit_seconds=dt, meta=meta)

    def _predict_raw(self, teams: list[list[dict[str, Any]]], *, canonicalize: bool = True) -> np.ndarray:
        import torch

        batch = self.encoder.encode_batch(teams, canonicalize=canonicalize)
        tensors = _to_tensors(batch)
        outs = []
        with torch.no_grad():
            for net in self.members:
                net.eval()
                pred_norm = net(*tensors).numpy().astype(np.float64)
                outs.append(pred_norm * self.y_sd[None, :] + self.y_mean[None, :])
        return np.stack(outs, axis=0)

    def predict_with_std(
        self, teams: list[list[dict[str, Any]]], *, canonicalize: bool = True
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        stack = self._predict_raw(teams, canonicalize=canonicalize)
        mean = stack.mean(axis=0)
        sd = stack.std(axis=0)
        return np.clip(mean[:, 0], 0.0, 1.0), sd[:, 0], np.maximum(mean[:, 1], 1.0), sd[:, 1]

    def predict(self, teams: list[list[dict[str, Any]]], *, canonicalize: bool = True) -> tuple[np.ndarray, np.ndarray]:
        p_wr, _, p_tu, _ = self.predict_with_std(teams, canonicalize=canonicalize)
        return p_wr, p_tu


# ---------------------------------------------------------------- registry
class ArmSpec(BaseModel):
    model_config = ConfigDict(frozen=True, extra='forbid', protected_namespaces=())

    reader_name: str
    short_label: str
    color: str
    model_cls: Any
    kwargs: dict[str, Any]
    map_elites_name: str = ""


ARM_SPECS: dict[str, ArmSpec] = {
    "surr_ridge_bag49": ArmSpec(
        reader_name="Bag-of-fields ridge (49-opponent baseline)",
        short_label="Bag-of-fields ridge",
        color="#8a8984",
        model_cls=BagOfFieldsRidgeSurrogate,
        kwargs={},
        map_elites_name="Bag-of-Fields Linear-Surrogate MAP-Elites",
    ),
    "surr_ridge_species_bound": ArmSpec(
        reader_name="Species-bound ridge",
        short_label="Species-bound ridge",
        color="#2a6fdb",
        model_cls=SpeciesBoundRidgeSurrogate,
        kwargs={"use_functional_indicators": True},
        map_elites_name="Linear-Surrogate MAP-Elites",
    ),
    "surr_xgb_species_bound": ArmSpec(
        reader_name="Species-bound XGBoost",
        short_label="Species-bound XGBoost",
        color="#0f766e",
        model_cls=SpeciesBoundXGBSurrogate,
        kwargs={"use_functional_indicators": True},
        map_elites_name="Tree-Surrogate MAP-Elites",
    ),
    "surr_deepsets_mlp": ArmSpec(
        reader_name="Deep Sets 3-MLP ensemble",
        short_label="Deep Sets 3-MLP",
        color="#c2410c",
        model_cls=DeepSetsSurrogate,
        kwargs={"use_functional_indicators": True},
        map_elites_name="Deep Surrogate-Assisted MAP-Elites",
    ),
    "surr_train_mean": ArmSpec(
        reader_name="No features, training-fold mean",
        short_label="Training-fold mean",
        color="#a8a29e",
        model_cls=TrainMeanSurrogate,
        kwargs={},
    ),
    "surr_ridge_species_bound_raw": ArmSpec(
        reader_name="No functional indicators, species-bound ridge",
        short_label="No indicators, species-bound ridge",
        color="#60a5fa",
        model_cls=SpeciesBoundRidgeSurrogate,
        kwargs={"use_functional_indicators": False},
    ),
    "surr_xgb_species_bound_raw": ArmSpec(
        reader_name="No functional indicators, species-bound XGBoost",
        short_label="No indicators, species-bound XGBoost",
        color="#14b8a6",
        model_cls=SpeciesBoundXGBSurrogate,
        kwargs={"use_functional_indicators": False},
    ),
    "surr_deepsets_mlp_raw": ArmSpec(
        reader_name="No functional indicators, Deep Sets 3-MLP ensemble",
        short_label="No indicators, Deep Sets 3-MLP",
        color="#fb923c",
        model_cls=DeepSetsSurrogate,
        kwargs={"use_functional_indicators": False},
    ),
}
PRIMARY_ARMS = ("surr_ridge_bag49", "surr_ridge_species_bound", "surr_xgb_species_bound", "surr_deepsets_mlp")
ABLATION_ARMS = ("surr_ridge_species_bound_raw", "surr_xgb_species_bound_raw", "surr_deepsets_mlp_raw")


def fit_surrogate(arm_id: str, teams: list[list[dict[str, Any]]], wr: np.ndarray, turns: np.ndarray, *, seed: int = 419):
    """Fit a registered surrogate arm by code ID."""
    spec = ARM_SPECS[arm_id]
    return spec.model_cls.fit(teams, wr, turns, seed=seed, **spec.kwargs)
