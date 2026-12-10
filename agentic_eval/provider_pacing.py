"""Conservative request pacing for Agentic evaluation against provider limits."""

from collections.abc import Mapping
from dataclasses import dataclass
import re


def reset_duration_seconds(value: str) -> float:
    """Parse provider reset durations such as ``1m2.5s`` or ``250ms``.

    Unknown formats use a full minute so missing timing information does not
    disable pacing. This function does not schedule or retry any request.
    """
    text = str(value or "").strip()
    parts = re.findall(r"(\d+(?:\.\d+)?)(ms|h|m|s)", text)
    if not parts or "".join(number + unit for number, unit in parts) != text:
        return 60.0
    scales = {"ms": 0.001, "s": 1.0, "m": 60.0, "h": 3600.0}
    return sum(float(number) * scales[unit] for number, unit in parts)


@dataclass
class ProviderTokenWindow:
    """Use actual response headers to delay requests, without automatic retries.

    Completion tokens are subtracted conservatively because a provider may
    compute its remaining-token header before finishing generation. When the
    next request does not fit, wait for the advertised full reset. The caller
    owns the session budget and must still stop on quota errors.
    """

    remaining_tokens: int | None = None
    reset_at: float = 0.0
    limit_tokens: int = 8000

    def observe(self, headers: Mapping[str, str], completion_tokens: int, now: float) -> None:
        """Update the window from one real provider response and monotonic time."""
        values = {key.lower(): value for key, value in headers.items()}
        limit = values.get("x-ratelimit-limit-tokens")
        remaining = values.get("x-ratelimit-remaining-tokens")
        if limit is not None:
            self.limit_tokens = int(limit)
        if remaining is None:
            return
        self.remaining_tokens = max(0, int(remaining) - max(0, completion_tokens))
        self.reset_at = now + reset_duration_seconds(
            values.get("x-ratelimit-reset-tokens", "")
        ) + 1.0

    def wait_seconds(self, estimated_tokens: int, now: float) -> float:
        """Return a bounded-window delay; refuse requests exceeding the limit."""
        if estimated_tokens > self.limit_tokens:
            raise ValueError("Estimated request exceeds the provider token window")
        if self.remaining_tokens is None or now >= self.reset_at:
            return 0.0
        if estimated_tokens <= self.remaining_tokens:
            return 0.0
        return max(0.0, self.reset_at - now)
