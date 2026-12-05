"""First-try legality during training (issue #248): after an epoch, the model as it stands draws a small batch of teams
at one ask, Showdown's validator checks each, and the epoch's log entry gains the illegal share, the curve the check
exists for (owner, 2026-11-11: it should fall over training). The first-try legal share is 1 minus it.

The draw is the ask grid's (ask_grid84.draw): guidance 2, temperature 1, species-first order, Stat Alignment repaired
to match the moves before the validator. The ask is the elite cut, 0.531, and every epoch draws from the same seed,
so the curve moves only when the model does. The draw runs in a forked random state, so training's own batches,
masks and times are the same with the check on or off.

tables=False draws without the legal Pokémon construction tables and the Stat Point budget (issue #361): any value but
[MASK] can be drawn, so the illegal share shows what the network learned. With them, the share is 0 by construction.
Showdown's validator rejects a Pokémon over the 66 Stat Point budget itself, so no second check is needed.

Drawn without the tables, a team usually breaks several rules at once (2026-11-16: the default model's epoch-80 weights
drew 32 of 32 teams illegal), so the whole-team share can sit at 1 while the network improves. errors_per_team, the mean
count of the validator's errors over all teams drawn (0 for a legal team), keeps moving then. rejection_reasons counts
each kind of error once per team that has it.

rule_shares (owner, 2026-11-17: "more measurement than just legality"): for each rule in RULES, the share of drawn
teams that break it, read off the tokens with the tables' compatibility data rather than the validator's wording. A
team breaking several rules counts once under each.

known=team_keys(training rows) adds copied_share: the share of drawn teams identical to a training team, with slot order
and move order ignored. An exact copy is always legal, so a falling illegal share needs this beside it.

    check = EpochLegality(teams=64)        # teams=0: no check, no fields; tables=False: draw without the tables
    entry.update(check(model))             # illegal_share, errors_per_team, legality_teams, rejection_reasons, rule_shares, legality_seconds
    check.close()
"""
import math
import re
import time
from collections import Counter

import numpy as np
import torch

from corpus import MEGA_STONE_OF, norm
from hps_generate import Validator

TEAMS = 64                                  # standard error about ±0.06 on the share (owner, 2026-11-08)
ASK = 0.531                                 # the elite cut
GUIDANCE = 2.0                              # the ask grid's default guidance
TEMPERATURE = 1.0
SEED = 12345                                # every epoch draws the same random numbers, like the validation loss
TOP_REASONS = 5


VERB = re.compile(r"\b(can't|cannot|has|is|must|needs|transforms)\b")
NAMED = re.compile(r"\b(can't have|can't learn|can't hold|multiple copies of|transforms in-battle with) [^.,;]+")


FIELDS, SLOTS, STAT_POINTS = 8, 6, 6                 # fields per Pokémon in the 48-field block, Pokémon, Stat Points per Pokémon
MOVES = slice(3, 7)
STAT0 = FIELDS * SLOTS                               # first Stat Point column
MAX_TOTAL = 66                                       # Stat Points per Pokémon (stat_points.MAX_TOTAL)
RULES = ("item used more than once", "wrong Mega Stone", "other item the species can't hold", "species used more than once",
         "ability the species can't have", "move the species can't learn", "same move twice on one Pokémon", "Stat Points over 66")


def is_mega_stone(name):
    return norm(name) in MEGA_STONE_OF


def _repeated(v, ignore):
    """[B] whether a row of v [B, n] holds a value twice, values in ignore aside."""
    s = v.sort(1).values; dup = s[:, 1:] == s[:, :-1]
    for i in ignore:
        if i is not None: dup &= s[:, 1:] != i
    return dup.any(1)


@torch.no_grad()
def rule_breaks(model, rows):
    """{rule: bool array [teams]}, one entry per rule in RULES, for full rows (no [MASK])."""
    t = model.tables; dev = t.AB.device
    x = torch.as_tensor(np.asarray(rows), device=dev).long()
    f = x[:, :STAT0].view(-1, SLOTS, FIELDS); sp, ab, it, mv = f[..., 0], f[..., 1], f[..., 2], f[..., MOVES]
    stone = torch.tensor([is_mega_stone(n) for n in model.V.itos["item"]], device=dev)
    held = (it != 0) & (it != (t.EIT if t.EIT is not None else -1))
    item_ok = t.IT[sp, it]; real_move = (mv != 0) & (mv != (t.EMV if t.EMV is not None else -1))
    out = {
        "item used more than once": _repeated(it, [0, t.EIT]),
        "wrong Mega Stone": (held & stone[it] & ~item_ok).any(1),
        "other item the species can't hold": (held & ~stone[it] & ~item_ok).any(1),
        "species used more than once": _repeated(t.BASE[sp], [0]),
        "ability the species can't have": ((ab != 0) & ~t.AB[sp, ab]).any(1),
        "move the species can't learn": (real_move & ~t.MV[sp.unsqueeze(-1), mv]).any(2).any(1),
        "same move twice on one Pokémon": _repeated(mv.reshape(-1, 4), [0, t.EMV]).view(-1, SLOTS).any(1),
        "Stat Points over 66": ((x[:, STAT0:].view(-1, SLOTS, STAT_POINTS) - 1).clamp(min=0).sum(-1) > MAX_TOTAL).any(1),
    }
    return {k: v.cpu().numpy() for k, v in out.items()}


def rule_shares(model, rows):
    """{rule: share of teams breaking it}."""
    return {k: float(v.mean()) for k, v in rule_breaks(model, rows).items()}


def team_key(row):
    """A team's identity with slot order and move order ignored: the sorted tuple of its six Pokémon."""
    row = [int(v) for v in row]; stat0 = FIELDS * SLOTS
    pokemon = []
    for s in range(SLOTS):
        f = row[s * FIELDS:(s + 1) * FIELDS]
        pokemon.append((*f[:3], *sorted(f[MOVES]), *f[7:], *row[stat0 + s * STAT_POINTS:stat0 + (s + 1) * STAT_POINTS]))
    return tuple(sorted(pokemon))


def team_keys(rows):
    return {team_key(r) for r in np.asarray(rows)}


def lineup_key(row):
    """A team's six-species line-up with slot order ignored: the sorted tuple of its six species token IDs."""
    return tuple(sorted(int(row[s * FIELDS]) for s in range(SLOTS)))


def lineup_keys(rows):
    arr = np.asarray(rows)
    if len(arr) == 0:
        return set()
    sp = np.sort(arr[:, 0:STAT0:FIELDS], axis=1)
    return {tuple(int(v) for v in r) for r in np.unique(sp, axis=0)}


def _effective_count(counts):
    total = sum(counts.values())
    if total <= 0:
        return 0.0
    entropy = -sum((c / total) * math.log(c / total) for c in counts.values() if c > 0)
    return float(math.exp(entropy))


def diversity_and_novelty(rows, legal_mask, dup_species_mask, known_lineups=None):
    """Species/line-up diversity and novel line-up counts/shares on a batch of 84-field drawn rows."""
    n = len(rows)
    all_lineups = [lineup_key(r) for r in rows]
    lineup_counts_all = Counter(all_lineups)
    species_all = Counter(sp for lu in all_lineups for sp in lu)
    legal_lineups = [lu for lu, ok in zip(all_lineups, legal_mask, strict=True) if ok]
    lineup_counts_legal = Counter(legal_lineups)
    species_legal = Counter(sp for lu in legal_lineups for sp in lu)
    if n > 0 and species_all:
        top_sp = species_all.most_common(1)[0][0]
        top_species_share = sum(1 for lu in all_lineups if top_sp in lu) / n
        top_lineup_share = lineup_counts_all.most_common(1)[0][1] / n
    else:
        top_species_share = 0.0
        top_lineup_share = 0.0
    out = dict(
        distinct_lineups=len(lineup_counts_all),
        distinct_species=len(species_all),
        effective_species=_effective_count(species_all),
        effective_lineups=_effective_count(lineup_counts_all),
        top_species_share=float(top_species_share),
        top_lineup_share=float(top_lineup_share),
        distinct_lineups_legal=len(lineup_counts_legal),
        distinct_species_legal=len(species_legal),
        effective_species_legal=_effective_count(species_legal),
        effective_lineups_legal=_effective_count(lineup_counts_legal),
    )
    if known_lineups is not None:
        valid_six = [
            lu for lu, dup in zip(all_lineups, dup_species_mask, strict=True)
            if (not bool(dup)) and (0 not in lu) and (len(set(lu)) == SLOTS)
        ]
        novel_valid = [lu for lu in valid_six if lu not in known_lineups]
        novel_legal = [lu for lu in legal_lineups if lu not in known_lineups]
        n_valid, n_legal = len(valid_six), len(legal_lineups)
        out.update(
            valid_six_species_count=n_valid,
            novel_lineup_count=len(novel_valid),
            novel_lineup_share=(len(novel_valid) / n_valid) if n_valid > 0 else None,
            distinct_novel_lineups=len(set(novel_valid)),
            novel_legal_lineup_count=len(novel_legal),
            novel_legal_lineup_share=(len(novel_legal) / n_legal) if n_legal > 0 else None,
            novel_legal_team_share=(len(novel_legal) / n) if n > 0 else 0.0,
            distinct_novel_lineups_legal=len(set(novel_legal)),
        )
    return out


def errors(err):
    """The validator's separate errors in one rejection (it joins them with "; ")."""
    return [e.strip() for e in str(err).split("\n")[0].split("; ") if e.strip()]


def kind(error):
    """One error with its Pokémon, move, ability and item names and its numbers removed, so counts group by kind:
    Milotic can't learn Heat Wave. -> can't learn ..."""
    verb = VERB.search(error)
    text = error[verb.start():] if verb else error
    return re.sub(r"\.$", "", re.sub(r"\s+", " ", re.sub(r"\d+", "N", NAMED.sub(r"\1 ...", text))).strip())[:80]


def reason(err):
    """The kind of a rejection's first error."""
    found = errors(err)
    return kind(found[0]) if found else ""


class EpochLegality:
    """Checks one model per call. The validator process starts at the first call and stays up until close()."""

    def __init__(self, teams=TEAMS, ask=ASK, guidance=GUIDANCE, temperature=TEMPERATURE, seed=SEED, tables=True, known=None, known_lineups=None):
        self.teams, self.ask, self.guidance, self.temperature, self.seed = teams, ask, guidance, temperature, seed
        self.tables, self.known = tables, known
        if known_lineups is None and known is not None:
            known_lineups = {tuple(sorted(int(mon[0]) for mon in key)) for key in known if key}
        self.known_lineups = known_lineups
        self.validator = None

    def __call__(self, model):
        """The legality, diversity, and novel line-up fields for model (a Model84); {} when teams is 0."""
        if not self.teams: return {}
        t0 = time.perf_counter()
        if self.validator is None: self.validator = Validator()
        rows = self._draw(model)
        reasons, rejected, count, legal_mask = Counter(), 0, 0, []
        for row in rows:
            err = self.validator(model.to_paste(row, repair=True)[0])
            if err is None:
                legal_mask.append(True)
                continue
            legal_mask.append(False)
            found = errors(err); rejected += 1; count += len(found)
            reasons.update({kind(e) for e in found})
        copies = {} if self.known is None else dict(copied_share=sum(team_key(r) in self.known for r in rows) / len(rows))
        rb = rule_breaks(model, rows)
        r_shares = {k: float(v.mean()) for k, v in rb.items()}
        div_nov = diversity_and_novelty(rows, legal_mask, rb["species used more than once"], known_lineups=self.known_lineups)
        return dict(illegal_share=rejected / len(rows), errors_per_team=count / len(rows), **copies, legality_teams=len(rows),
                    rejection_reasons=[[r, n] for r, n in reasons.most_common(TOP_REASONS)], rule_shares=r_shares,
                    **div_nov, legality_seconds=round(time.perf_counter() - t0, 3))

    def _draw(self, model):
        device = next(model.nets[0][0].parameters()).device.type
        with torch.random.fork_rng(devices=[] if device == "cpu" else [0], device_type=device):
            return model.sample(self.teams, ask=self.ask, guidance=self.guidance, temperature=self.temperature,
                                seed=self.seed, tables=self.tables).cpu().numpy()

    def close(self):
        if self.validator is not None: self.validator.close(); self.validator = None
