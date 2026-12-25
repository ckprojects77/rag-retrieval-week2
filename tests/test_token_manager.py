"""Day 5 token and response-length management tests (offline)."""

from __future__ import annotations

import pytest

from src.generation.token_manager import (
    DEFAULT_CUSTOM_TOKENS,
    MAX_CONTEXT_TOKENS,
    MAX_CUSTOM_TOKENS,
    MIN_CONTEXT_TOKENS,
    MIN_CUSTOM_TOKENS,
    RESPONSE_LENGTHS,
    SECTION_LABELS,
    TokenBudget,
    TokenManager,
    build_length_instruction,
    estimate_chars,
    estimate_tokens,
    get_token_budget,
    normalize_response_length,
    validate_context_budget,
    validate_custom_tokens,
)


@pytest.mark.parametrize("length", ["short", "medium", "detailed", "deep_dive"])
def test_named_response_lengths_have_increasing_answer_budgets(length: str) -> None:
    budget = get_token_budget(length)
    assert isinstance(budget, TokenBudget)
    assert budget.length == length
    assert budget.label == {"short": "Short", "medium": "Medium", "detailed": "Detailed", "deep_dive": "Deep Dive"}[length]
    assert budget.max_answer_tokens > 0
    assert budget.context_token_budget >= MIN_CONTEXT_TOKENS


def test_deeper_lengths_have_more_tokens_and_sections() -> None:
    short = get_token_budget("short")
    medium = get_token_budget("medium")
    detailed = get_token_budget("detailed")
    deep = get_token_budget("deep_dive")

    assert short.max_answer_tokens < medium.max_answer_tokens < detailed.max_answer_tokens < deep.max_answer_tokens
    assert short.context_token_budget < medium.context_token_budget < detailed.context_token_budget < deep.context_token_budget
    assert len(short.sections) < len(medium.sections) < len(detailed.sections) < len(deep.sections)
    assert short.sections == ("answer", "key_points")
    assert "explanation" in medium.sections and "examples" in medium.sections
    assert {"advantages", "disadvantages", "use_cases"} <= set(detailed.sections)
    assert {"architecture", "how_it_works", "implementation_steps", "best_practices", "security", "troubleshooting"} <= set(deep.sections)


def test_section_names_are_human_readable() -> None:
    budget = get_token_budget("detailed")
    names = budget.section_names()
    assert "Answer" in names
    assert "Key points" in names
    assert "Real-world use cases" in names
    assert all(name in SECTION_LABELS.values() for name in names)


def test_budget_as_dict_is_json_friendly() -> None:
    data = get_token_budget("medium").as_dict()
    assert data["length"] == "medium"
    assert data["label"] == "Medium"
    assert isinstance(data["sections"], list)
    assert data["custom"] is False


def test_custom_budget_requires_custom_tokens() -> None:
    with pytest.raises(ValueError, match="custom_tokens"):
        get_token_budget("custom")


def test_custom_budget_accepts_safe_range() -> None:
    for tokens in (MIN_CUSTOM_TOKENS, DEFAULT_CUSTOM_TOKENS, MAX_CUSTOM_TOKENS):
        budget = get_token_budget("custom", custom_tokens=tokens)
        assert budget.custom is True
        assert budget.length == "custom"
        assert budget.max_answer_tokens == tokens
        assert MIN_CONTEXT_TOKENS <= budget.context_token_budget <= MAX_CONTEXT_TOKENS


def test_custom_budget_sections_scale_with_token_size() -> None:
    assert get_token_budget("custom", custom_tokens=120).sections == ("answer", "key_points")
    assert "examples" in get_token_budget("custom", custom_tokens=400).sections
    assert "advantages" in get_token_budget("custom", custom_tokens=800).sections
    assert "architecture" in get_token_budget("custom", custom_tokens=1500).sections


@pytest.mark.parametrize("value", [0, 79, -5, 2001, True, "400", 400.5, None])
def test_invalid_custom_token_values_are_rejected(value) -> None:
    with pytest.raises(ValueError, match="Custom response length"):
        validate_custom_tokens(value)


def test_custom_tokens_given_for_named_length_is_validated() -> None:
    assert get_token_budget("short", custom_tokens=200).max_answer_tokens == get_token_budget("short").max_answer_tokens
    with pytest.raises(ValueError):
        get_token_budget("short", custom_tokens=10)


def test_unknown_response_length_is_rejected() -> None:
    with pytest.raises(ValueError, match="Unknown response length"):
        get_token_budget("paragraph")
    with pytest.raises(ValueError, match="Choose a response length"):
        get_token_budget("")


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("Short", "short"),
        ("Deep Dive", "deep_dive"),
        ("deep-dive", "deep_dive"),
        ("DEEP_DIVE", "deep_dive"),
        ("Custom", "custom"),
    ],
)
def test_response_length_aliases(raw: str, expected: str) -> None:
    assert normalize_response_length(raw) == expected
    assert normalize_response_length(raw) in RESPONSE_LENGTHS


def test_non_text_response_length_is_rejected() -> None:
    with pytest.raises(ValueError, match="Choose a response length"):
        normalize_response_length(3)


def test_estimate_tokens_is_deterministic_and_counts_punctuation() -> None:
    assert estimate_tokens(None) == 0
    assert estimate_tokens("") == 0
    assert estimate_tokens("Docker runs containers.") == 4
    assert estimate_tokens("Use docker run -d -p 8080:80 nginx:1.27") == 15
    assert estimate_tokens("Docker runs containers.") == estimate_tokens("Docker runs containers.")
    with pytest.raises(ValueError, match="text must be text"):
        estimate_tokens(123)


def test_estimate_chars_and_validation() -> None:
    assert estimate_chars(10) == 40
    assert estimate_chars(0) == 0
    with pytest.raises(ValueError):
        estimate_chars(-1)
    with pytest.raises(ValueError):
        estimate_chars(True)


def test_context_budget_validation() -> None:
    assert validate_context_budget(MIN_CONTEXT_TOKENS) == MIN_CONTEXT_TOKENS
    assert validate_context_budget(MAX_CONTEXT_TOKENS) == MAX_CONTEXT_TOKENS
    for bad in (0, 79, 8001, True, "500"):
        with pytest.raises(ValueError, match="Context token budget"):
            validate_context_budget(bad)


def test_length_instruction_names_budget_and_headings() -> None:
    budget = get_token_budget("deep_dive")
    instruction = build_length_instruction(budget)
    assert "Deep Dive" in instruction
    assert str(budget.max_answer_tokens) in instruction
    assert '"Architecture"' in instruction
    assert '"Troubleshooting"' in instruction
    assert "Omit a heading" in instruction


def test_length_instruction_requires_a_budget() -> None:
    with pytest.raises(ValueError, match="TokenBudget"):
        build_length_instruction("short")  # type: ignore[arg-type]


def test_token_manager_uses_default_and_overrides() -> None:
    manager = TokenManager()
    assert manager.budget().length == "medium"
    assert manager.budget("short").length == "short"
    assert manager.budget("custom", custom_tokens=250).max_answer_tokens == 250
    assert manager.estimate("three word tokens") == 3


def test_token_manager_custom_default_requires_tokens() -> None:
    with pytest.raises(ValueError, match="default_custom_tokens"):
        TokenManager(default_length="custom")
    manager = TokenManager(default_length="custom", default_custom_tokens=300)
    assert manager.budget().max_answer_tokens == 300
    assert manager.budget(custom_tokens=500).max_answer_tokens == 500
