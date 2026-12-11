# How to reach the eight decision models

Research for ticket #676 (map #673), 2026-12-11. All eight are reached through an API. Six are listed on OpenRouter. Two have open weights that can run locally: Mammoth 1 (MIT licence) and Clef (Apache 2.0). Only Jev and PPLX Decider have a stated limit of 255 options per question. The other six have no option limit in any source found, so a smoke call has to measure it.

Source quality: the bench page and the makers' pages are primary sources. Many of the prices, context windows and option limits below come from aggregators (OpenRouter, Vercel, Inworld, pydantic.dev, llmreference) and are marked as such. Check each one against the maker's documentation before a paid run.

| Model | Maker | How to reach it | Options per question | Probability per option | Context (tokens) | Input price per million tokens (output is free) | Clash Royale Bench, $ per match |
|---|---|---|---|---|---|---|---|
| Liquid d1.3 Ultra | Liquid AI | Liquid API; OpenRouter `liquid/d1.3-ultra`; Inworld Decisions API | not found | yes, according to aggregators | 65,536 (aggregators) | $0.042 (aggregators) | 0.0218 |
| Mammoth 1 | Base Labs / Baseten | Baseten `POST inference.baseten.co/v1/systemone`, model `decision-models/baseten-mammoth-27b-latest`; Vercel `baseten/mammoth-1`; **local weights** on Hugging Face `baselabs/mammoth-1` (MIT, Qwen3.5-27B fine-tune) | not found | yes (Baseten page) | not found | not found | 0.0939 |
| Cloudflare Clef | Cloudflare | Workers AI `env.AI.run()` or REST `/ai/run`; AI Gateway; **local weights** (Apache 2.0) | not found | yes (decision model) | 65,536 (Cloudflare model page) | input-token rate only, number not found | 0.2633 |
| GPT-6 Luna | OpenAI | Decisions API `POST /v1/decisions`, model `gpt-6-luna`; OpenRouter `openai/gpt-6-luna-decisions` | not found ("caps not verified") | yes | conflicting: 66K vs 1.1M | $0.10 (aggregators) | 0.0769 |
| Gemini Decision 1 | Google | Google AI Studio `gemini-decision-1`; OpenRouter `google/gemini-decision-1` | not found (up to 1,000 questions per request) | yes | 256K | $0.10 | 0.1349 |
| MS Decision 1.1 | Microsoft | Microsoft Foundry; OpenRouter; Vercel `microsoft/microsoft-decision-1` | not found | confidence scores (aggregators) | not found | not found | 0.0214 |
| Typesafe Jev 1.14 | TypeSafe AI | `typesafe-sdk` (key in Keychain item `typesafe`) | **255** (docs.typesafe.ai) | yes | 32K per question | $0.042 | 0.0147 |
| PPLX Decider v1.2 | Perplexity | Perplexity Decisions API `pplx-decider-v1.2`; OpenRouter `perplexity/pplx-decider-v1.2` | **255** (aggregators) | yes | about 262K | about $0.02 | 0.0051 |

## What this means for the benchmark

- **OpenRouter reaches six of the eight** (all but Mammoth 1 and Clef), but returns the top choice only, never the per-option probabilities. The lm15 research (ticket #675, `research/lm15-without-litellm.md`) settled this after this file was written. The "Probability per option" column above describes each maker's own API, not the OpenRouter route. Per the owner (2026-12-11), top-pick calibration is measured and stored only for models reached on a route that returns probabilities.
- **Local models:** Mammoth 1 and Clef have open weights. They are the two that can be run locally, at no cost per call.
- **Option limit:** at least two models accept 255 options. The other six need a smoke call that offers 255 options and records any refusal. A model with a lower limit could use the species tournament from the Jev baseline (random groups, then a final).
- **Clash Royale Bench** names the eight models and their per-match cost. It does not say which route it used for each, what option limits applied, or how probabilities were used. It presented each model the simulator's exact legal options, so an illegal move was impossible, the same design as the Jev baseline.

## Sources

- Clash Royale Bench: https://www.markovstudios.com/research/clash-royale-bench
- Liquid d1.3 Ultra: https://openrouter.ai/liquid/d1.3-ultra , https://inworld.ai/models/liquid-d1-3-ultra
- Mammoth 1: https://www.baseten.co/library/mammoth-1/ , https://vercel.com/ai-gateway/models/mammoth-1
- Clef: https://developers.cloudflare.com/workers-ai/models/clef , https://blog.cloudflare.com/clef-decision-models/
- GPT-6 Luna: https://developers.openai.com/api/reference/resources/decisions , https://developers.openai.com/docs/models/gpt-6-luna , https://openrouter.ai/openai/gpt-6-luna-decisions/providers
- Gemini Decision 1: https://openrouter.ai/google/gemini-decision-1 , https://vercel.com/ai-gateway/models/google/gemini-decision-1
- MS Decision 1.1: https://www.segmind.com/models/microsoft-decision-1.1 , https://vercel.com/i/what-is-microsoft-decision-1
- Jev: https://docs.typesafe.ai
- PPLX Decider v1.2: https://openrouter.ai/perplexity/pplx-decider-v1.2 , https://pydantic.dev/models/list/pplx-decider-v1.2/
