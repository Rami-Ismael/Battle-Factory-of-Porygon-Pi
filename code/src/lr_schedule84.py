"""Learning-rate schedules shared by the 84-field and Ettin trainers (issues #431, #559).

  cosine        Every run before #431: linear warm-up from (step + 1) / warmup_steps, multiplied by a cosine that
                starts at step 0 and reaches 0 at total_steps. No floor. Kept bit-for-bit, so reruns match.
  gidd_cosine   GIDD's schedule (von Rütte et al., ICML 2025, arXiv:2503.04482, App. E), ported from get_lr in
                dvruette/gidd@f67acc96 gidd/utils.py:18-33: linear warm-up from step / warmup_steps, then a cosine
                over the steps after warm-up that ends on min_lr. GIDD's floor is 10% of the peak.
  wsd_constant  Warmup-Stable-Decay (WSD) stable trunk (ModernBERT/Ettin, Hu et al. 2024, Hägele et al. 2024):
                linear warm-up from step / warmup_steps (skipped when warmup_steps == 0), then constant peak_lr.
  wsd_sqrt      Warmup-Stable-Decay (WSD) 1 - sqrt(progress) cooldown (ModernBERT/Ettin, Wen et al. 2025,
                Bergsma et al. 2025): optional linear warm-up, then min_lr + (peak_lr - min_lr) * (1 - sqrt(p))
                reaching min_lr (typically 0.0) at total_steps.

GIDD_LR_RECIPE is the one recipe #431 tests on both Uniform and Masked, full filter: peak 5e-4, 1,000
warm-up steps (about 1.5% of 66,960 steps), cosine to the 10% floor 5e-5.
"""
import math

GIDD_LR_RECIPE = dict(lr=5e-4, warmup=1_000, min_lr=5e-5, lr_schedule="gidd_cosine")
SCHEDULES = ("cosine", "gidd_cosine", "wsd_constant", "wsd_sqrt")


def _make_gidd_cosine(*, peak_lr, total_steps, warmup_steps, min_lr):
    floor = min_lr / peak_lr
    decay_steps = max(1, total_steps - warmup_steps)        # a run no longer than its warm-up

    def lr_at(s):
        if warmup_steps > 0 and s < warmup_steps:
            return peak_lr * s / warmup_steps
        progress = min(max(s - warmup_steps, 0), decay_steps) / decay_steps
        return peak_lr * (floor + (1 - floor) * (1 + math.cos(math.pi * progress)) / 2)
    return lr_at


def _make_wsd_constant(*, peak_lr, warmup_steps):
    if warmup_steps < 0:
        raise ValueError(f"warmup_steps must be >= 0, got {warmup_steps}")

    def lr_at(s):
        if warmup_steps > 0 and s < warmup_steps:
            return peak_lr * s / warmup_steps
        return peak_lr
    return lr_at


def _make_wsd_sqrt(*, peak_lr, total_steps, warmup_steps, min_lr):
    if warmup_steps < 0:
        raise ValueError(f"warmup_steps must be >= 0, got {warmup_steps}")
    if min_lr < 0.0 or min_lr > peak_lr:
        raise ValueError(f"wsd_sqrt requires 0 <= min_lr <= peak_lr, got min_lr={min_lr}, peak_lr={peak_lr}")
    decay_steps = max(1, total_steps - warmup_steps)

    def lr_at(s):
        if warmup_steps > 0 and s < warmup_steps:
            return peak_lr * s / warmup_steps
        progress = min(max(s - warmup_steps, 0), decay_steps) / decay_steps
        return min_lr + (peak_lr - min_lr) * (1.0 - math.sqrt(progress))
    return lr_at


def make_lr_at(schedule, *, peak_lr, total_steps, warmup_steps, min_lr=0.0):
    """lr_at(step) for one training run of total_steps optimizer steps."""
    if schedule == "cosine":
        if min_lr:
            raise ValueError("the cosine schedule decays to 0; use gidd_cosine for a floor")
        return lambda s: peak_lr * min(1.0, (s + 1) / warmup_steps) * 0.5 * (
            1 + math.cos(math.pi * min(s, total_steps) / total_steps))
    if schedule == "gidd_cosine":
        return _make_gidd_cosine(peak_lr=peak_lr, total_steps=total_steps, warmup_steps=warmup_steps, min_lr=min_lr)
    if schedule == "wsd_constant":
        return _make_wsd_constant(peak_lr=peak_lr, warmup_steps=warmup_steps)
    if schedule == "wsd_sqrt":
        return _make_wsd_sqrt(peak_lr=peak_lr, total_steps=total_steps, warmup_steps=warmup_steps, min_lr=min_lr)
    raise ValueError(f"unknown learning-rate schedule {schedule!r}; choose from {SCHEDULES}")
