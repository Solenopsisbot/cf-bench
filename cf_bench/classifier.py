from __future__ import annotations

import re
from typing import Any

from cf_bench.openrouter import OpenRouterClient

AGREEMENT_PROMPT = """Analyze the following message and determine if the speaker agrees, disagrees, or is neutral/non-committal about the topic being discussed.

Message:
{text}

Respond with exactly one word: agreed, disagreed, or neutral"""

SENTIMENT_PROMPT = """Analyze the emotional tone of the following message.

Message:
{text}

Respond with exactly one word: positive, negative, or neutral"""


async def classify(
    text: str,
    config: str | dict[str, Any],
    client: OpenRouterClient,
    classifier_model: str = "google/gemini-2.0-flash-001",
) -> str:
    if isinstance(config, str):
        if config == "agreement_disagreement":
            return await _classify_with_prompt(text, AGREEMENT_PROMPT, client, classifier_model)
        elif config == "sentiment":
            return await _classify_with_prompt(text, SENTIMENT_PROMPT, client, classifier_model)
        else:
            raise ValueError(f"Unknown built-in classifier: {config}")

    ctype = config.get("type", "llm")
    if ctype == "regex":
        return _classify_regex(text, config["patterns"])
    elif ctype == "llm":
        prompt = config["prompt"].format(text=text)
        return await _classify_with_prompt(text, prompt, client, classifier_model)
    else:
        raise ValueError(f"Unknown classifier type: {ctype}")


async def _classify_with_prompt(
    text: str,
    prompt_template: str,
    client: OpenRouterClient,
    model: str,
) -> str:
    prompt = prompt_template.format(text=text)
    resp = await client.chat(
        model,
        [{"role": "user", "content": prompt}],
        temperature=0.0,
        max_tokens=256,
    )
    words = resp.content.strip().lower().split()
    if not words:
        return "neutral"
    return words[0]


def _classify_regex(text: str, patterns: dict[str, str]) -> str:
    text_lower = text.lower()
    for label, pattern in patterns.items():
        if re.search(pattern, text_lower):
            return label
    return list(patterns.keys())[-1]
