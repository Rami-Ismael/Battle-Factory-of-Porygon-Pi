# How stable is ty's baseline, and how do we upgrade ty safely?

**Answer (2026-12-10, ty 1.3.0):** the baseline file format is *not* promised stable. ty's docs say "The file format may change during preview", and if ty can't read the baseline after an upgrade, regenerate it with `--update-baseline`. Upgrade ty only in its own pull request that bumps the pin and regenerates the baseline, and review the baseline diff there.

| Question | Answer | Source |
|---|---|---|
| Is the format stable? | No. Preview; "may change between ty releases" | [suppression docs](https://docs.astral.sh/ty/suppression/#baselines), [configuration reference](https://docs.astral.sh/ty/reference/configuration/) |
| How are entries matched? | Per file, by rule name and source range (start column, end column, line count), no line numbers. Edits above a violation don't break the match | Our `ty-baseline.json` (`"version": 0`); [ty#4912](https://github.com/astral-sh/ty/issues/4912) |
| File renames? | The violation reappears; update the baseline | [suppression docs, "When to update the baseline"](https://docs.astral.sh/ty/suppression/#when-to-update-the-baseline) |
| Rule renames? | ty translates old rule names when reading, but a bug missed one of two diagnostics sharing a range ([ty#4912](https://github.com/astral-sh/ty/issues/4912), closed) | ty#4912 |
| Stale entries? | ty doesn't fail on entries for errors that no longer exist. A stale entry can hide a new error with the same rule and columns. A flag for this is requested, not built | [ty#4982](https://github.com/astral-sh/ty/issues/4982) (open) |
| Known crash | `--update-baseline` panicked on sort order once | [ty#4839](https://github.com/astral-sh/ty/issues/4839) (closed) |

## What can fail CI on an upgrade with no code change

1. A format change: ty can't read the baseline (docs).
2. New or renamed rules, or better inference: diagnostics that weren't in the baseline appear.
3. Library updates (our requirements float `torch>=2.0` etc.): new stubs change diagnostics. Not ty-specific, same fix.

## Upgrade procedure

1. One pull request per ty upgrade: change `ty==` in `code/requirements.txt`.
2. Run `code/.venv/bin/ty check --python code/.venv` first and read the new diagnostics. Real bugs get fixed, not baselined.
3. Run `ty check --python code/.venv --update-baseline`, commit the regenerated `ty-baseline.json` in the same PR.
4. Review: the error count in the baseline should not rise except by the new diagnostics read in step 2.
5. Mark `/ty-baseline.json linguist-generated=true` in `.gitattributes` so GitHub collapses its diff (docs recommendation).
6. Regenerate the baseline whenever errors are fixed, so stale entries can't hide new errors (no ty flag enforces this yet).

Not checked: Astral's general versioning policy for ty 1.x beyond these pages.
