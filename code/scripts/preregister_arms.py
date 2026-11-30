"""Pre-registration script for DSPy, Unsloth SFT, and Unsloth RL arms.

Defines and prints the pre-registered configurations for:
- Prompt format (compact paste + legal slot tables)
- SFT dataset construction (distilled legal completions + corpus teams + concise reasoning traces)
- GRPO reward function (Showdown validator legality + reasoning-length penalty + predictor score)
- Dollar budget split ($25 cap allocation)
"""

import json
import sys

PREREGISTRATION = {
    "issue": 477,
    "model": "Unsloth Inkling-2-Mini (26.4B looped MoE)",
    "budget_cap_usd": 25.00,
    "budget_split": {
        "dspy_optimization_usd": 4.50,
        "unsloth_sft_usd": 7.50,
        "unsloth_rl_grpo_usd": 10.00,
        "reserve_buffer_usd": 3.00
    },
    "prompt_format": {
        "strategy": "compact paste + legal slot tables",
        "description": "Uses compact Showdown paste representation augmented with explicit tabular slot constraints for legality enforcement."
    },
    "sft_dataset": {
        "sources": [
            "distilled legal completions",
            "corpus teams",
            "concise <|content_thinking|> traces"
        ],
        "target_size_samples": 12000
    },
    "rl_reward_function": {
        "components": [
            "Showdown validator legality pass/fail",
            "reasoning-length penalty",
            "predictor_team_only Foul Play ridge score"
        ]
    }
}

def main():
    print(json.dumps(PREREGISTRATION, indent=2))
    if "--verify" in sys.argv:
        assert sum(PREREGISTRATION["budget_split"].values()) == PREREGISTRATION["budget_cap_usd"]
        assert len(PREREGISTRATION["sft_dataset"]["sources"]) == 3
        print("PREREGISTRATION_VERIFY_PASS")

if __name__ == "__main__":
    main()