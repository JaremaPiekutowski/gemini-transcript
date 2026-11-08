"""Aggregate Gemini `usage_metadata` and print estimated USD cost."""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass
class UsageRecord:
    """One generate_content call."""

    stage: str
    prompt_tokens: int
    candidates_tokens: int


@dataclass
class CostAccumulator:
    records: list[UsageRecord] = field(default_factory=list)

    def add_from_response(self, stage: str, response) -> None:
        metadata = getattr(response, "usage_metadata", None)
        if metadata is not None:
            prompt_tokens = int(getattr(metadata, "prompt_token_count", None) or 0)
            candidates_tokens = int(getattr(metadata, "candidates_token_count", None) or 0)
        else:
            usage = getattr(response, "usage", None)
            if usage is None:
                return
            prompt_tokens = int(getattr(usage, "total_input_tokens", None) or 0)
            candidates_tokens = int(getattr(usage, "total_output_tokens", None) or 0)
        self.records.append(
            UsageRecord(
                stage=stage,
                prompt_tokens=prompt_tokens,
                candidates_tokens=candidates_tokens,
            )
        )

    def total_prompt_tokens(self) -> int:
        return sum(record.prompt_tokens for record in self.records)

    def total_candidates_tokens(self) -> int:
        return sum(record.candidates_tokens for record in self.records)


def estimated_cost_usd(
    prompt_tokens: int,
    candidates_tokens: int,
    price_input_per_million: float,
    price_output_per_million: float,
) -> float:
    return (
        (prompt_tokens / 1_000_000.0) * price_input_per_million
        + (candidates_tokens / 1_000_000.0) * price_output_per_million
    )


def format_cost_summary(
    accumulator: CostAccumulator,
    price_input_per_million: float,
    price_output_per_million: float,
    prompt_warn_threshold: int,
) -> str:
    lines: list[str] = []
    lines.append("--- Cost summary (estimated from usage_metadata; Google invoice may differ) ---")
    for record in accumulator.records:
        cost = estimated_cost_usd(
            record.prompt_tokens,
            record.candidates_tokens,
            price_input_per_million,
            price_output_per_million,
        )
        warn = ""
        if record.prompt_tokens > prompt_warn_threshold:
            warn = "  (prompt tokens above 200k tier — listed rate may not apply)"
        lines.append(
            f"  {record.stage}: input={record.prompt_tokens:,} output={record.candidates_tokens:,} "
            f"~${cost:.4f} USD{warn}"
        )

    total_prompt = accumulator.total_prompt_tokens()
    total_out = accumulator.total_candidates_tokens()
    total_cost = estimated_cost_usd(
        total_prompt,
        total_out,
        price_input_per_million,
        price_output_per_million,
    )
    lines.append(
        f"  TOTAL: input={total_prompt:,} output={total_out:,} ~${total_cost:.4f} USD"
    )
    return "\n".join(lines)
