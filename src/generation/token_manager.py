"""Response depth and token-budget management for Day 5 answer generation.

The user chooses how deep the answer should be: ``short``, ``medium``,
``detailed``, ``deep_dive`` or ``custom``. Each choice maps to two separate
budgets:

* ``max_answer_tokens`` - the largest answer the model should write;
* ``context_token_budget`` - the largest retrieved context sent to the model.

Response length is an output setting only. It never changes retrieval, so a
short answer and a deep answer are built from the same retrieved evidence.
Custom budgets are limited to a safe range so a request cannot ask for an
enormous response by mistake.

Tokens are estimated with one deterministic regular expression: runs of word
characters count as one token, and every other non-space character counts as
one token. The estimate is approximate (real model tokenizers split words
into sub-word pieces), so callers keep a safety margin.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any

TOKEN_PATTERN = re.compile(r"\w+|[^\w\s]", re.UNICODE)
"""One word token or one single punctuation token."""

MIN_CUSTOM_TOKENS = 80
MAX_CUSTOM_TOKENS = 2000
DEFAULT_CUSTOM_TOKENS = 400
MIN_ANSWER_TOKENS = 60
MAX_ANSWER_TOKENS = 2000

MIN_CONTEXT_TOKENS = 80
MAX_CONTEXT_TOKENS = 8000

RESPONSE_LENGTHS: tuple[str, ...] = (
    "short",
    "medium",
    "detailed",
    "deep_dive",
    "custom",
)

RESPONSE_LENGTH_LABELS: dict[str, str] = {
    "short": "Short",
    "medium": "Medium",
    "detailed": "Detailed",
    "deep_dive": "Deep Dive",
    "custom": "Custom",
}

RESPONSE_LENGTH_ALIASES: dict[str, str] = {
    "short": "short",
    "brief": "short",
    "medium": "medium",
    "normal": "medium",
    "detailed": "detailed",
    "detail": "detailed",
    "deep_dive": "deep_dive",
    "deepdive": "deep_dive",
    "deep": "deep_dive",
    "custom": "custom",
}

SECTION_LABELS: dict[str, str] = {
    "answer": "Answer",
    "key_points": "Key points",
    "explanation": "Explanation",
    "examples": "Examples",
    "architecture": "Architecture",
    "how_it_works": "How it works",
    "implementation_steps": "Implementation steps",
    "advantages": "Advantages",
    "disadvantages": "Disadvantages",
    "use_cases": "Real-world use cases",
    "best_practices": "Best practices",
    "security": "Security",
    "troubleshooting": "Troubleshooting",
}

SECTION_ORDER: tuple[str, ...] = (
    "answer",
    "key_points",
    "explanation",
    "examples",
    "architecture",
    "how_it_works",
    "implementation_steps",
    "advantages",
    "disadvantages",
    "use_cases",
    "best_practices",
    "security",
    "troubleshooting",
)

_SHORT_SECTIONS = ("answer", "key_points")
_MEDIUM_SECTIONS = ("answer", "key_points", "explanation", "examples")
_DETAILED_SECTIONS = (
    "answer",
    "key_points",
    "explanation",
    "examples",
    "advantages",
    "disadvantages",
    "use_cases",
)
_DEEP_DIVE_SECTIONS = (
    "answer",
    "key_points",
    "explanation",
    "examples",
    "architecture",
    "how_it_works",
    "implementation_steps",
    "advantages",
    "disadvantages",
    "use_cases",
    "best_practices",
    "security",
    "troubleshooting",
)


def estimate_tokens(text: str | None) -> int:
    """Return a deterministic token estimate for ``text``.

    ``None`` or empty text returns ``0``. Non-text input raises
    ``ValueError``.
    """
    if text is None:
        return 0
    if not isinstance(text, str):
        raise ValueError("text must be text.")
    return len(TOKEN_PATTERN.findall(text))


def estimate_chars(tokens: int) -> int:
    """Return an approximate character count for ``tokens`` (4 per token)."""
    if isinstance(tokens, bool) or not isinstance(tokens, int) or tokens < 0:
        raise ValueError("tokens must be a whole number of 0 or greater.")
    return tokens * 4


@dataclass(frozen=True)
class TokenBudget:
    """Validated answer and context budgets for one response length."""

    length: str
    label: str
    max_answer_tokens: int
    context_token_budget: int
    custom: bool
    sections: tuple[str, ...]
    guidance: str

    @property
    def word_target(self) -> int:
        """Approximate word target for the answer budget."""
        return max(1, int(self.max_answer_tokens * 0.75))

    def section_names(self) -> tuple[str, ...]:
        """Human-readable names of the requested answer sections."""
        return tuple(SECTION_LABELS[name] for name in self.sections)

    def as_dict(self) -> dict[str, Any]:
        return {
            "length": self.length,
            "label": self.label,
            "max_answer_tokens": self.max_answer_tokens,
            "context_token_budget": self.context_token_budget,
            "custom": bool(self.custom),
            "sections": list(self.sections),
            "guidance": self.guidance,
        }


@dataclass(frozen=True)
class _LengthProfile:
    label: str
    max_answer_tokens: int
    context_token_budget: int
    sections: tuple[str, ...]
    guidance: str


_PROFILES: dict[str, _LengthProfile] = {
    "short": _LengthProfile(
        label=RESPONSE_LENGTH_LABELS["short"],
        max_answer_tokens=180,
        context_token_budget=900,
        sections=_SHORT_SECTIONS,
        guidance=(
            "Give a concise definition and the most important key points. "
            "Keep every sentence short and use only the requested sections."
        ),
    ),
    "medium": _LengthProfile(
        label=RESPONSE_LENGTH_LABELS["medium"],
        max_answer_tokens=450,
        context_token_budget=1500,
        sections=_MEDIUM_SECTIONS,
        guidance=(
            "Give a clear definition, a short explanation and one or two "
            "practical examples. Keep the answer beginner-friendly."
        ),
    ),
    "detailed": _LengthProfile(
        label=RESPONSE_LENGTH_LABELS["detailed"],
        max_answer_tokens=900,
        context_token_budget=2400,
        sections=_DETAILED_SECTIONS,
        guidance=(
            "Give a complete explanation with examples, advantages, "
            "disadvantages and real-world use cases. Explain each term before "
            "you use it."
        ),
    ),
    "deep_dive": _LengthProfile(
        label=RESPONSE_LENGTH_LABELS["deep_dive"],
        max_answer_tokens=1500,
        context_token_budget=3200,
        sections=_DEEP_DIVE_SECTIONS,
        guidance=(
            "Give a deep explanation: architecture, internal working, "
            "practical implementation steps, best practices, security and "
            "troubleshooting, but only where CONTEXT supports them."
        ),
    ),
}


def normalize_response_length(response_length: Any) -> str:
    """Return a canonical response-length key or raise ``ValueError``."""
    if not isinstance(response_length, str) or not response_length.strip():
        raise ValueError(
            "Choose a response length: short, medium, detailed, deep_dive or "
            "custom."
        )
    key = response_length.strip().lower().replace("-", "_").replace(" ", "_")
    canonical = RESPONSE_LENGTH_ALIASES.get(key)
    if canonical is None:
        raise ValueError(
            f"Unknown response length {response_length!r}. Choose from: "
            f"{', '.join(RESPONSE_LENGTHS)}."
        )
    return canonical


def validate_custom_tokens(custom_tokens: Any) -> int:
    """Validate a custom answer token budget and return it as an integer."""
    if (
        isinstance(custom_tokens, bool)
        or not isinstance(custom_tokens, int)
        or not MIN_CUSTOM_TOKENS <= custom_tokens <= MAX_CUSTOM_TOKENS
    ):
        raise ValueError(
            "Custom response length must be a whole number from "
            f"{MIN_CUSTOM_TOKENS} to {MAX_CUSTOM_TOKENS} tokens."
        )
    return custom_tokens


def validate_context_budget(token_budget: Any) -> int:
    """Validate a context token budget."""
    if (
        isinstance(token_budget, bool)
        or not isinstance(token_budget, int)
        or not MIN_CONTEXT_TOKENS <= token_budget <= MAX_CONTEXT_TOKENS
    ):
        raise ValueError(
            "Context token budget must be a whole number from "
            f"{MIN_CONTEXT_TOKENS} to {MAX_CONTEXT_TOKENS} tokens."
        )
    return token_budget


def _custom_sections(tokens: int) -> tuple[str, ...]:
    if tokens <= 250:
        return _SHORT_SECTIONS
    if tokens <= 600:
        return _MEDIUM_SECTIONS
    if tokens <= 1100:
        return _DETAILED_SECTIONS
    return _DEEP_DIVE_SECTIONS


def _custom_context_budget(tokens: int) -> int:
    return min(max(tokens * 3, 700), 4000)


def get_token_budget(
    response_length: Any = "medium",
    *,
    custom_tokens: Any = None,
) -> TokenBudget:
    """Return the validated budgets for ``response_length``.

    Args:
        response_length: ``short``, ``medium``, ``detailed``, ``deep_dive``
            or ``custom``.
        custom_tokens: Required when ``response_length`` is ``custom``.
            When given for another length it is still validated, but the
            named profile is used.

    Raises:
        ValueError: For an unknown response length or an invalid custom
            token count.
    """
    key = normalize_response_length(response_length)
    if key == "custom":
        if custom_tokens is None:
            raise ValueError(
                "Custom response length needs custom_tokens between "
                f"{MIN_CUSTOM_TOKENS} and {MAX_CUSTOM_TOKENS} tokens."
            )
        tokens = validate_custom_tokens(custom_tokens)
        return TokenBudget(
            length="custom",
            label=RESPONSE_LENGTH_LABELS["custom"],
            max_answer_tokens=tokens,
            context_token_budget=_custom_context_budget(tokens),
            custom=True,
            sections=_custom_sections(tokens),
            guidance=(
                "Follow the requested token budget. Include only the sections "
                "that CONTEXT supports, and keep the answer clear and "
                "beginner-friendly."
            ),
        )

    if custom_tokens is not None:
        validate_custom_tokens(custom_tokens)
    profile = _PROFILES[key]
    return TokenBudget(
        length=key,
        label=profile.label,
        max_answer_tokens=profile.max_answer_tokens,
        context_token_budget=min(
            max(profile.context_token_budget, MIN_CONTEXT_TOKENS),
            MAX_CONTEXT_TOKENS,
        ),
        custom=False,
        sections=profile.sections,
        guidance=profile.guidance,
    )


def build_length_instruction(budget: TokenBudget) -> str:
    """Return the response-length instruction inserted into the prompt."""
    if not isinstance(budget, TokenBudget):
        raise ValueError("budget must be a TokenBudget.")
    headings = ", ".join(f'"{name}"' for name in budget.section_names())
    return (
        f"Requested response length: {budget.label}.\n"
        f"Write at most {budget.max_answer_tokens} tokens "
        f"(about {budget.word_target} words).\n"
        f"{budget.guidance}\n"
        f"Use these Markdown level-2 headings in this order: {headings}. "
        "Omit a heading when CONTEXT does not contain enough information for "
        "it, and state the limit once in the Answer section."
    )


class TokenManager:
    """Resolve response lengths and estimate tokens with one strategy."""

    def __init__(
        self,
        *,
        default_length: str = "medium",
        default_custom_tokens: int | None = None,
    ) -> None:
        self.default_length = normalize_response_length(default_length)
        self.default_custom_tokens = (
            None
            if default_custom_tokens is None
            else validate_custom_tokens(default_custom_tokens)
        )
        if self.default_length == "custom" and self.default_custom_tokens is None:
            raise ValueError(
                "A custom default_length needs default_custom_tokens."
            )

    def budget(
        self,
        response_length: str | None = None,
        *,
        custom_tokens: int | None = None,
    ) -> TokenBudget:
        """Return a :class:`TokenBudget` for the chosen length."""
        length = self.default_length if response_length is None else response_length
        tokens = custom_tokens
        if length == "custom" and tokens is None:
            tokens = self.default_custom_tokens
        return get_token_budget(length, custom_tokens=tokens)

    @staticmethod
    def estimate(text: str | None) -> int:
        """Return the deterministic token estimate for ``text``."""
        return estimate_tokens(text)


__all__ = [
    "DEFAULT_CUSTOM_TOKENS",
    "MAX_ANSWER_TOKENS",
    "MAX_CONTEXT_TOKENS",
    "MAX_CUSTOM_TOKENS",
    "MIN_ANSWER_TOKENS",
    "MIN_CONTEXT_TOKENS",
    "MIN_CUSTOM_TOKENS",
    "RESPONSE_LENGTHS",
    "RESPONSE_LENGTH_ALIASES",
    "RESPONSE_LENGTH_LABELS",
    "SECTION_LABELS",
    "SECTION_ORDER",
    "TOKEN_PATTERN",
    "TokenBudget",
    "TokenManager",
    "build_length_instruction",
    "estimate_chars",
    "estimate_tokens",
    "get_token_budget",
    "normalize_response_length",
    "validate_context_budget",
    "validate_custom_tokens",
]
