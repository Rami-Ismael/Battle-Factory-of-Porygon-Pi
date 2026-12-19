---
created_at: 2026-12-19
updated_at: 2026-12-19
tags:
  - vocabulary
---
Old terms, kept only for reading old results. `GLOSSARY.md` has the current ones.

## Search-loop terms

Dropped 2026-11-30 with the Cross-Entropy Method: no published work combines it with diffusion models, so the project moved to retraining, refitting and continual learning.

**Cumulative elite rule**:
Elites are the battled teams from every earlier generation, plus the anchor teams, that clear the elite cut, topped up to the elite floor.

**Top-fraction elite rule**:
Elites are the best elite fraction of the previous generation's battled teams, ranked by win rate. No anchor teams, nothing carried over.

**Elite floor**:
The smallest number of elites kept under the cumulative elite rule, 64. When fewer teams clear the elite cut, the best 64 are kept anyway, so some elites can sit below 0.531.
_Avoid_: fallback cut

**Elite fraction**:
The share of one generation's teams, ranked by win rate, that become elites, such as the top 20%. It is a rank rule, unlike the fixed elite cut.
_Avoid_: top x, elite cut (for this meaning)

**Anchor team**:
A top-50 meta team, with its measured win rate, that the loop can keep as an elite, so search-found teams always compete with real ones.
_Avoid_: anchor (alone), reference team

## Training-mix terms

Dropped because the tests failed: balancing by win rate didn't help (2026-10-30), and both species quotas failed in the search loop (2026-11-02 and 2026-11-03).

**Training-mix retrain**:
The discrete diffusion model fine-tuned again with one change to which training teams it sees each epoch, in as many steps as its same-labels retrain. Named by its quota.
_Avoid_: balancing, rebalanced dataset

**Same-labels retrain**:
The control for a training-mix retrain: the same model fine-tuned for the same number of steps on its unchanged training teams.
_Avoid_: control (alone)

**Quota**:
The most training teams one group may give a training-mix retrain in one epoch. A group under its quota gives all its teams.
_Avoid_: cap, bucket size

**Win-rate quota**:
A training-mix retrain whose groups are 0.1-wide win-rate bands. Each band's quota is the 0.5–0.6 band's size.
_Avoid_: balanced buckets

**Species quota K**:
A training-mix retrain whose groups are species. A team is kept only while none of its six species is already in K kept teams that epoch. Example: species quota 800.
_Avoid_: Pokémon bucket, species cap

## Model names

Replaced by **From-scratch discrete diffusion model trained only on valid Pokémon teams** and **Pretrained text diffusion model fine-tuned on pastes**.

**48-field model**:
*Retired 2026-11-07. The project uses only the 84-field discrete diffusion model.*
The earlier from-scratch discrete diffusion model, which generated every field except Stat Points and copied each Pokémon's Stat Points from a random corpus team of the same species. It is never a default, an arm or a baseline.
_Avoid_: copied mixture, deployed mixture

**Team writer**:
*Retired 2026-10-28 — neither model is called a writer any more. Use **From-scratch discrete diffusion model trained only on valid Pokémon teams** or **Pretrained text diffusion model fine-tuned on pastes**.*
A model that writes whole teams. The scratch team writer learned only from this project's teams; the text team writer is a pretrained text diffusion model fine-tuned on pastes.
_Avoid_: generator (alone)

## Measures

Replaced 2026-11-05 by **Ask-versus-got error**.

**Ask-versus-got slope**:
The slope of the straight line fitted to got against ask across a model's asks. At 1, got rises by as much as the ask does; got can still sit above or below the ask. Dropped 2026-11-05: never reported, not even second; the ask-versus-got error judges a model.
_Avoid_: calibration

## Old definitions of current terms

Replaced 2026-11-27, when Foul Play became the battle policy for every score. Its matchup ICC is 0.176, against 0.063 for behaviour cloning, so its results carry less battle luck. The elite cut changed on 2026-11-29.

**Elite cut**:
The win rate a battled team must reach to be kept as training data for the next round: 0.531, the mean win rate of a top-50 meta team against the other 49.
_Avoid_: threshold, cutoff

**Win rate**:
The share of battles a team wins against the meta, with the behaviour-cloning policy on both sides and the Pokémon order shuffled every battle, stated with its battle count. Only shuffled-slot battles count; listed-order battles are biased (set 2026-11-07). A real meta team scores about 0.47–0.49.
_Avoid_: score (alone)

**Got**:
The mean win rate of the teams generated at one ask, from battles against the top-50 meta teams with the behaviour-cloning policy on both sides.
_Avoid_: achieved, delivered

Replaced 2026-12-16, when training, sampling and evaluation began running without the legal Pokémon construction tables by default.

**Legal Pokémon construction filter**:
Before each draw, the sampler gives zero odds to every value the legal Pokémon construction tables forbid next to the fields already on the team: abilities, items and moves the species can't have, Species Clause, Item Clause, the Stat Points budget. The loss applies it too, as a logit of −10,000.
_Avoid_: rule mask, rule masks on, rule-table filter
