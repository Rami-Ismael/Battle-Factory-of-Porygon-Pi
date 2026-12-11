# Can DSPy's lm15 engine reach every model without LiteLLM?

Research for ticket #675 (map #673), 2026-12-11. Read from the published wheels `dspy-3.5.0` and `lm15-2.4.0`, downloaded with `--no-deps` and inspected without running them.

## Answer

| Case | Reachable without LiteLLM? | Probability per option? |
|---|---|---|
| Typesafe Jev | **yes**: lm15 has a native `typesafe` provider that speaks Jev's decision API | **yes**: Jev's own probabilities, up to 255 choice keys |
| OpenRouter (any model) | **yes**: `openrouter` preset on the Chat Completions dialect | **no**: lm15 says this route "returns a pick only" |
| Local vLLM or SGLang server | **yes**: keyless presets `vllm` and `sglang` | **yes, on vLLM ≥ 0.29**, which scores the named option tokens (`logprob_token_ids`). vLLM 0.25.1 silently omits them; lm15 catches that when it reads the response |
| Local Ollama server | **yes**: keyless `ollama` preset | no |
| Other decision-model APIs (OpenAI decisions, Gemini decisions, Liquid, Perplexity, Baseten, Cloudflare Workers AI) | **no native provider found**. Only the Chat Completions route (OpenRouter, or the maker's chat endpoint) is available | no (pick only) |

**Plain `pip install dspy` pulls in no LiteLLM.** `dspy 3.5.0` lists `litellm` only under the optional `litellm` extra. DSPy bundles lm15 inside itself (`dspy/_vendor/lm15`, public names in `dspy.lm15`), so no separate `lm15` install is needed.

## The one trap: always pass `engine="lm15"`

`dspy.LM(..., engine="auto")` is the default. When the native engine cannot map a provider option, `auto` silently falls back to LiteLLM (`dspy/clients/backend_selection.py`, around lines 66–96). With `engine="lm15"`, the same case raises `UnsupportedFeatureError` instead. The benchmark should pin `engine="lm15"` and should not install the `litellm` extra, so a fallback has nothing to load.

## How lm15 asks a choice question

lm15 calls a choice question a **judgment**: a `json_schema` response format whose property is a string `enum`. Its sugar functions `choice`, `yes_no` and `score` write the schema (`lm15/judgments.py`). `config.probabilities` takes one of three values:

- `"required"`: refuse before sending if the route cannot measure a distribution;
- `"if_available"`: send anyway, and record that the probabilities were dropped;
- `"off"`.

The limit of 255 choice keys is Jev's (`MAX_CHOICE_KEYS = 255`), and the Typesafe provider enforces it.

## What this means for the benchmark

- **Calibration (the top pick's probability) can be measured for Jev, and for any open-weight model served on vLLM ≥ 0.29.** Of the eight decision models, Mammoth 1 and Clef have open weights (see the decision-model roster research, ticket #676).
- **Over OpenRouter, lm15 gets only the pick**, even from decision models whose own API returns probabilities. Measuring their calibration needs either each maker's decision endpoint (a new lm15 provider, or a thin client per maker) or a decision that calibration is measured only where available.
- Run every model with `probabilities="required"` wherever calibration is part of the test, so a route that drops probabilities fails loudly.

## Smallest calls (from the source; not run)

```python
import dspy
from dspy.lm15 import register_provider  # declare a provider for this process when needed
jev    = dspy.LM("typesafe/jev-1.14.0", engine="lm15")              # key from the environment
router = dspy.LM("openrouter/perplexity/pplx-decider-v1.2", engine="lm15")  # OPENROUTER_API_KEY
local  = dspy.LM("vllm/<served-model>", engine="lm15", api_base="http://localhost:8000/v1")
```

The model-string prefixes follow lm15's registry ids. Check the exact Jev and vLLM strings with one smoke call before a run.

## Checked on 2026-12-11, after the owner moved the Inkling DSPy arm to lm15

The OpenRouter route was run with `dspy 3.5.0` installed alone (no LiteLLM in the environment), against a local server that records each request instead of OpenRouter. No paid call was made.

- **`extra_body` is refused.** `dspy.LM(..., engine="lm15", extra_body={...})` raises `LMUnsupportedFeatureError`: "The native lm15 engine has no mapping for these provider options: ['extra_body']". Under `engine="auto"` this would have gone to LiteLLM.
- **lm15's own fields replace it.** `reasoning={"effort": "medium"}` reaches the body as `"reasoning": {"effort": "medium"}`. OpenRouter's provider pin goes in as the request option `provider` and reaches the body as `"provider": {"order": [...], "allow_fallbacks": false}`. Set it on `lm.kwargs["provider"]` after construction, because `dspy.LM`'s own `provider` argument names a fine-tuning provider. `reasoning={"enabled": True}` is sent as `{"effort": "medium"}`.
- **Adapters return a `Prompt`.** DSPy 3.5's `ChatAdapter.format` returns a `Prompt` object, not a list of chat messages. `dspy.adapters.base.prompt_to_openai_messages` converts it back. With that conversion, DSPy 3.4.1 and 3.5.0 write byte-identical prompts for the frozen mercury-dspy GEPA program on the unit-test tasks.

## Sources

- `dspy-3.5.0` wheel: `METADATA` (dependencies and extras), `dspy/lm15.py`, `dspy/clients/backend_selection.py`, `dspy/clients/lm.py` line 171 (`engine: "auto" | "lm15" | "litellm"`).
- `lm15-2.4.0` wheel (same code that DSPy bundles): `lm15/registry.py` (presets `openrouter`, `ollama`, `vllm`, `sglang`, `typesafe`), `lm15/judgments.py` (the rule for which routes can measure a distribution), `lm15/compat.py` lines 434–438 and 750–760 (vLLM `logprob_token_ids`), `lm15/providers/typesafe.py`.
- lm15 project: https://github.com/lm15-dev/lm15-python , docs https://lm15.dev/docs/
