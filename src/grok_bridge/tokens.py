"""Token and dollar estimates.

These are labeled estimates everywhere they surface. The character rule is the
usual English approximation of about four characters per token. It is not a
tokenizer, and the prices are whatever the config file says.
"""

from __future__ import annotations

from grok_bridge.config import PricingConfig
from grok_bridge.messages import message_text


def estimate_tokens(text: str) -> int:
    if not text:
        return 0
    return max(1, (len(text) + 3) // 4)


def estimate_message_tokens(messages: list[dict]) -> int:
    """Rough prompt size: 4 tokens of overhead per message, plus text."""
    total = 0
    for message in messages:
        total += 4
        total += estimate_tokens(message_text(message))
    return total


def token_cost(
    prompt_tokens: int, completion_tokens: int, input_price: float, output_price: float
) -> float:
    """Cost for one call, in whatever currency the prices are denominated in."""
    return (prompt_tokens / 1_000_000) * input_price + (
        completion_tokens / 1_000_000
    ) * output_price


def estimate_spend(
    pricing: PricingConfig,
    backend: str,
    prompt_tokens: int,
    completion_tokens: int,
) -> tuple[float, float]:
    """Return ``(estimated_cost, estimated_saved)``.

    Saved is how much the cloud price table would have charged minus what this
    backend's price table charges, floored at zero. A cloud call saves nothing.
    Long-context cloud rates apply when ``prompt_tokens`` is at least the
    configured threshold. Local prices do not have a long-context split.
    """
    if prompt_tokens >= pricing.long_context_prompt_tokens:
        cloud_in = pricing.long_context_input_per_million
        cloud_out = pricing.long_context_output_per_million
    else:
        cloud_in = pricing.cloud_input_per_million
        cloud_out = pricing.cloud_output_per_million
    cloud_cost = token_cost(prompt_tokens, completion_tokens, cloud_in, cloud_out)
    if backend == "cloud":
        return cloud_cost, 0.0
    local_cost = token_cost(
        prompt_tokens,
        completion_tokens,
        pricing.local_input_per_million,
        pricing.local_output_per_million,
    )
    saved = cloud_cost - local_cost
    if saved < 0:
        saved = 0.0
    return local_cost, saved
