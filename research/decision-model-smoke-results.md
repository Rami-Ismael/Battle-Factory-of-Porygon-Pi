# Decision-model smoke results under the $0 cap

Run on 2026-12-12 UTC. The owner approved free routes only. Clef returned fresh model answers. Mammoth's pinned request validator ran locally. Jev's figures come from existing model answers. For the remaining five models, the designated OpenRouter provider charged for input. An unavailable route leaves both limits unknown. [Preregistration](decision-model-smoke-preregistration.md) · [OpenRouter Decisions catalog](https://openrouter.ai/api/v1/models?output_modalities=decisions)

| Model and route | Largest complete input observed | Options observed | First failure or reason the measurement stopped |
|---|---:|---:|---|
| Cloudflare Clef, Hugging Face ZeroGPU demo, returned ID `clef` | 16,384 tokens | 745 with short labels | 746 raised a remote `ValueError`. The local encoder reported `schema requires 16396 tokens before state; maximum is 16384`. With two choices, an additional state token was silently dropped. |
| Mammoth 1, local reference validator for `baselabs/mammoth-1` | Unknown | 255 passed validation | 256 raised `choice question has 256 options, maximum is 255`. No inference endpoint was running locally. The 54.7 GB published weights exceed the machine's 24 GiB memory and 36 GiB available disk. |
| TypeSafe Jev 1.14, native SDK, returned ID `jev-1.14.0` on 2026-10-27 | ≥30,680 tokens with 114 species | ≥148 on a separate item question | No historical boundary error established. Native input costs $0.042 per million tokens. |
| Liquid d1.3 Ultra, `liquid/d1.3-ultra` | Unknown | Unknown | Liquid via OpenRouter, $0.042 per million input tokens. |
| GPT-6 Luna, `openai/gpt-6-luna-decisions` | Unknown | Unknown | OpenAI via OpenRouter, $0.10 per million input tokens. |
| Gemini Decision 1, `google/gemini-decision-1` | Unknown | Unknown | Google AI Studio via OpenRouter, $0.10 per million input tokens. |
| Microsoft Decision 1.1, `microsoft/microsoft-decision-1.1` | Unknown | Unknown | Azure via OpenRouter, $0.042 per million input tokens. |
| PPLX Decider v1.2, `perplexity/pplx-decider-v1.2` | Unknown | Unknown | Perplexity via OpenRouter, $0.02 per million input tokens. The versioned free listing was for v1.3. |

## Clef's option and context boundaries

The free demo uses Cloudflare's published weights and decision head. It returns the number of tokens passed to the model. Its response identifies the model as `clef` without a revision. The inspected demo revision was `c2875972e59c00bd676098c69cfd3b27dd80486d`. Local counts used Cloudflare's tokenizer and encoder at `171287b2571042abec9e7b99752aee58216b0ed0`. These results apply to the demo's default encoder configuration. The planned local lm15 deployment remains untested. [Demo source](https://huggingface.co/spaces/hugging-apps/clef-decision-model/blob/c2875972e59c00bd676098c69cfd3b27dd80486d/app.py) · [Pinned encoder](https://huggingface.co/Cloudflare/clef/blob/171287b2571042abec9e7b99752aee58216b0ed0/joint_schema_model.py)

The option probe used the state and instruction `Pick the first option.`, field `pick`, sequential keys starting at `o0000`, and description `x` for every option. The model answered at 2, 50, 100, 255, 256 and 745 options, using 137, 1,138, 2,189, 5,599, 5,621 and 16,379 input tokens respectively. Each successful response selected an offered key and returned a probability for every option. Probabilities were finite, between zero and one, and summed to one within four-decimal rounding precision. At 746 options, the schema alone exceeded the encoder budget. Longer descriptions can reach that boundary with fewer choices.

With two choices held fixed, the exact-boundary state used repeated ` x` tokens. The adjacent inputs encoded to 16,384 and 16,385 tokens before clipping. The real-question probe reconstructed the question with the highest reported Jev input usage among 35,987 single-question calls across the held-out, meta and random baseline logs. The source was held-out log line 2465, field `team[5].species`. We restored the 114 species descriptions with the baseline builder. Its canonical JSON SHA-256 (sorted keys, Unicode unescaped, Python default separators) was `36525c4bbecba027e791e2ef4aeb4bf3e0092f8425730c81aad9a956f1f9d90d`. The encoder preserves the question and options and trims the end of the state. The dataset named “top 50” contains 48 valid teams. Its import rejected one team with a missing nature and one with an incomplete move list. The replay uses exactly those 48 teams. [Opponent dataset](../notes/team_completion_pipeline/data/top50-meta.json) · [Species descriptions](../code/scripts/jev_species.py)

The other sources are the [pinned Mammoth request validator](https://github.com/OmniJev/OneJev/blob/81ce62f1597c91e46767d4d02d6ac2e18534fe94/qev/schema.py), [Mammoth weights](https://huggingface.co/baselabs/mammoth-1/tree/858aab610d4d124315ebf72d2f36c5e7341f758f), [TypeSafe pricing](https://help.typesafe.ai/articles/5187202169-how-much-does-jev-cost) and the provider endpoint links in the preregistration.

Both adjacent context calls returned a decision and reported 16,384 input tokens. The reconstructed baseline question required 26,772 Clef tokens. The demo answered all 114 options and reported 16,384 tokens, so the encoder discarded 10,388 state tokens. The anonymous demo initially hit its usage quota. The completed sweep ran within the account's included ZeroGPU quota, checked before each call. The final quota receipt showed zero over-quota usage. [ZeroGPU quota and billing](https://huggingface.co/docs/hub/spaces-zerogpu)

## Website follow-up, 2026-12-12

Two makers publish option limits that the preregistration left open. OpenAI's Decisions API permits **2–255 unique choices**. Its GPT-6 Luna model page lists a **1,050,000-token** context window. The Decisions schema also limits structured JSON input to 256 KiB of compact UTF-8 JSON, 10,000 values and 32 levels of nesting. Those restrictions matter when a team state is sent as structured JSON. [OpenAI Decisions request schema](https://developers.openai.com/api/reference/resources/decisions/methods/create.md) · [GPT-6 Luna model](https://developers.openai.com/api/docs/models/gpt-6-luna)

Google's Gemini Decision 1 supports **2–255 options per single-select question**, **262,144 input tokens**, and up to 1,000 independent questions per request. Google lists free-tier input at no charge on its native API. The linked Decisions Playground showed “Access restricted” in this session, so the website review adds a documented free route and no new inference result. [Google model, pricing and playground link](https://ai.google.dev/gemini-api/docs/models/gemini-decision-1)

Liquid publishes **65,536 tokens and 250,000 text bytes per question**. Its 128-question allowance applies to a request. I found no numeric per-choice cap in its hosted model guide or in Microsoft's Foundry guide for Microsoft Decision 1.1. OpenRouter lists **32,768 tokens** for Microsoft's route. [Liquid guide](https://docs.liquid.ai/lfm/models/d1.md) · [Microsoft guide](https://learn.microsoft.com/en-us/azure/foundry/foundry-models/how-to/use-foundry-models-microsoft-decision) · [Microsoft endpoint metadata](https://openrouter.ai/api/v1/models/microsoft/microsoft-decision-1.1/endpoints)

Cloudflare Workers AI lists a **65,536-token hosted window** and documents truncating text state to the remaining space. The **16,384-token** empirical result above applies to the Hugging Face demo. [Cloudflare Clef on Workers AI](https://developers.cloudflare.com/workers-ai/models/clef/)

TypeSafe publishes **64k tokens per request and 32k per question** (state plus any one question) for Jev 1.14, and **up to 255 options** per Choice question. The October lower bound of 30,680 tokens sits just under that 32k per-question limit. [TypeSafe models](https://docs.typesafe.ai/models) · [TypeSafe Choice](https://docs.typesafe.ai/primitives/choice)

Perplexity publishes **1–255 options** per Choice question for PPLX Decider v1.2, because its answer codes are single tokens and its readout head has 255 rows. `max_length` defaults to **262,144 tokens**, but training used sequences up to about 32k, and Perplexity advises validating beyond that. Inputs are never truncated: an oversized request is split by question, and a single question that does not fit raises `pplx_decider.LengthError`. Schema violations raise `pplx_decider.RequestError`. The hosted API lists the same 1–255 option range. [PPLX Decider v1.2 card, Limits](https://huggingface.co/perplexity-ai/pplx-decider-v1.2#limits) · [Perplexity Decisions API](https://docs.perplexity.ai/docs/decisions/decisions)

Base Labs publishes a **16,384-token maximum sequence length** for Mammoth 1 and states that longer requests are refused, not truncated. Its free week on Baseten Model APIs ended on 2026-10-27, so no free hosted route remains. The 255-option cap matches its validator result above. [Mammoth 1 model card](https://huggingface.co/baselabs/mammoth-1)

Microsoft's Foundry guide for Microsoft Decision 1.1 gives no numeric option or context limit, and its quickstart uses TypeSafe's SDK. OpenRouter's 32,768-token listing is the only published context figure found.

### Published limits beside measured ones

| Model | Published context | Published options | Behavior past the context limit | Measured here |
|---|---:|---:|---|---|
| Cloudflare Clef | 65,536 (Workers AI) | Not stated | State truncated to fit | Demo kept 16,384 tokens and silently trimmed; 745 short options passed, 746 failed |
| Mammoth 1 | 16,384 | 255 | Refused | Validator 255 pass, 256 fail |
| TypeSafe Jev 1.14 | 32k per question, 64k per request | 255 | Not stated | ≥30,680 tokens, ≥148 options (October) |
| Liquid d1.3 Ultra | 65,536 per question | Not stated | Not stated | None |
| GPT-6 Luna | 1,050,000 | 2–255 | Not stated | None |
| Gemini Decision 1 | 262,144 | 2–255 | Not stated | None |
| Microsoft Decision 1.1 | 32,768 (OpenRouter) | Not stated | Not stated | None |
| PPLX Decider v1.2 | 262,144 (trained to ~32k) | 1–255 | Split by question; one oversized question raises `LengthError` | None |

The longest Jev baseline question needed 26,772 Clef tokens. On published figures it fits every model except Mammoth 1 (16,384) and the Clef demo, which trims it. Gemini Decision 1's free native tier is the one documented $0 route left untried, because its playground was restricted in this session.
