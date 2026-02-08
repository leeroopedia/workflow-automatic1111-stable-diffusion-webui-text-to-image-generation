"""Tests for the prompt attention parser."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.prompts.parser import parse_prompt_attention


def test_plain_text():
    """Plain text should have weight 1.0."""
    result = parse_prompt_attention("hello world")
    assert len(result) == 1
    assert result[0][0] == "hello world"
    assert result[0][1] == 1.0


def test_round_brackets_default_weight():
    """(text) should multiply weight by 1.1."""
    result = parse_prompt_attention("(important)")
    assert len(result) == 1
    assert result[0][0] == "important"
    assert abs(result[0][1] - 1.1) < 1e-6


def test_explicit_weight():
    """(text:1.5) should set weight to 1.5."""
    result = parse_prompt_attention("(word:1.5)")
    assert len(result) == 1
    assert result[0][0] == "word"
    assert abs(result[0][1] - 1.5) < 1e-6


def test_square_brackets_deemphasis():
    """[text] should multiply weight by 1/1.1."""
    result = parse_prompt_attention("[minor]")
    assert len(result) == 1
    assert result[0][0] == "minor"
    assert abs(result[0][1] - (1 / 1.1)) < 1e-6


def test_nested_round_brackets():
    """((text)) should multiply weight by 1.1^2."""
    result = parse_prompt_attention("((very important))")
    assert len(result) == 1
    assert result[0][0] == "very important"
    assert abs(result[0][1] - 1.1 * 1.1) < 1e-6


def test_mixed_weights():
    """Multiple segments with different weights."""
    result = parse_prompt_attention("normal (emphasized) [diminished]")
    assert len(result) >= 3

    # Find the segments
    segments = {s[0].strip(): s[1] for s in result}
    assert abs(segments.get("normal", 0) - 1.0) < 1e-6
    assert abs(segments.get("emphasized", 0) - 1.1) < 1e-6
    assert abs(segments.get("diminished", 0) - (1 / 1.1)) < 1e-6


def test_escaped_parentheses():
    """Escaped parens should appear as literal text."""
    result = parse_prompt_attention("\\(literal\\)")
    text = "".join(s[0] for s in result)
    assert "(" in text
    assert ")" in text


def test_empty_prompt():
    """Empty prompt should return a single empty segment."""
    result = parse_prompt_attention("")
    assert len(result) == 1
    assert result[0][0] == ""
    assert result[0][1] == 1.0


def test_break_token():
    """BREAK should create a segment with weight -1."""
    result = parse_prompt_attention("before BREAK after")
    weights = [s[1] for s in result]
    assert -1 in weights


if __name__ == "__main__":
    tests = [
        test_plain_text,
        test_round_brackets_default_weight,
        test_explicit_weight,
        test_square_brackets_deemphasis,
        test_nested_round_brackets,
        test_mixed_weights,
        test_escaped_parentheses,
        test_empty_prompt,
        test_break_token,
    ]

    passed = 0
    failed = 0
    for test in tests:
        try:
            test()
            print(f"  PASS: {test.__name__}")
            passed += 1
        except AssertionError as e:
            print(f"  FAIL: {test.__name__}: {e}")
            failed += 1
        except Exception as e:
            print(f"  ERROR: {test.__name__}: {e}")
            failed += 1

    print(f"\n{passed}/{passed + failed} tests passed")
    sys.exit(1 if failed else 0)
