#!/usr/bin/env python3
"""
Prompt parsing utility for testing and understanding prompt attention syntax.

Parses a prompt string and displays the resulting text segments with their
attention weights. Useful for debugging prompt syntax before generation.

Usage:
    python scripts/parse_prompt.py "a (beautiful:1.3) landscape with [blurry] clouds"
    python scripts/parse_prompt.py "(masterpiece:1.2), best quality, (vibrant colors)"
    python scripts/parse_prompt.py --help
"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.prompts.parser import parse_prompt_attention


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "prompt",
        type=str,
        help="Prompt string to parse (use quotes for multi-word prompts)",
    )

    args = parser.parse_args()
    result = parse_prompt_attention(args.prompt)

    print(f"Input:  {args.prompt}")
    print(f"Output: {len(result)} segment(s)\n")
    print(f"{'Segment':<50} {'Weight':>8}")
    print("-" * 60)

    for text, weight in result:
        display = repr(text) if len(text) < 45 else repr(text[:42] + "...")
        if weight == -1:
            weight_str = "BREAK"
        elif weight == 1.0:
            weight_str = "1.0"
        else:
            weight_str = f"{weight:.4f}"
        print(f"{display:<50} {weight_str:>8}")


if __name__ == "__main__":
    main()
