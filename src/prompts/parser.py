"""
Prompt attention parser for Stable Diffusion text-to-image generation.

Parses prompt strings with attention weight syntax used in the AUTOMATIC1111 WebUI:
  - (text)       -> weight *= 1.1
  - (text:1.5)   -> weight = 1.5
  - [text]        -> weight *= 1/1.1 (de-emphasis)
  - \\( \\)       -> literal parentheses
  - BREAK         -> chunk separator for CLIP 77-token limit

Reference: modules/prompt_parser.py in AUTOMATIC1111/stable-diffusion-webui
"""

import re
from typing import Union


# Regex pattern for tokenizing prompt attention syntax.
# Matches: escaped chars, opening/closing brackets, (text:weight), BREAK, or plain text.
re_attention = re.compile(
    r"""
    \\\(|\\\)|                    # Escaped parentheses: \( or \)
    \\\[|\\]|                     # Escaped brackets: \[ or \]
    \\\\|                         # Escaped backslash: \\
    \(|                           # Opening parenthesis
    \[|                           # Opening bracket
    :\s*([+-]?[\d.]+)\s*\)|       # :weight) closing with numeric weight
    \)|                           # Closing parenthesis
    ]|                            # Closing bracket
    [^\\()\[\]:]+|                # Plain text (no special chars)
    :                             # Colon (fallthrough)
    """,
    re.X,
)

# Default multiplier applied by each nesting level of parentheses
ROUND_BRACKET_MULTIPLIER = 1.1

# Default multiplier applied by each nesting level of square brackets
SQUARE_BRACKET_MULTIPLIER = 1 / 1.1

# Token that signals a chunk boundary for CLIP's 77-token limit
BREAK_TOKEN = "BREAK"


def parse_prompt_attention(text: str) -> list[list[Union[str, float]]]:
    """
    Parse a prompt string and extract text segments with their attention weights.

    The AUTOMATIC1111 prompt syntax supports:
      - ``(text)`` to multiply weight by 1.1
      - ``((text))`` to multiply weight by 1.1^2 = 1.21
      - ``(text:1.5)`` to set weight to exactly 1.5
      - ``[text]`` to multiply weight by 1/1.1
      - ``\\(`` and ``\\)`` for literal parentheses
      - ``BREAK`` to indicate a chunk boundary

    Args:
        text: Raw prompt string with optional attention syntax.

    Returns:
        List of ``[text_segment, weight]`` pairs. Each segment is a string
        and its corresponding float weight. Adjacent segments with the same
        weight are merged. A ``BREAK`` token appears as its own segment.

    Examples:
        >>> parse_prompt_attention("a (beautiful:1.3) landscape")
        [['a ', 1.0], ['beautiful', 1.3], [' landscape', 1.0]]

        >>> parse_prompt_attention("(high quality) [blurry]")
        [['high quality', 1.1], [' ', 1.0], ['blurry', 0.9090909090909091]]

        >>> parse_prompt_attention("normal text")
        [['normal text', 1.0]]
    """
    res: list[list[Union[str, float]]] = []
    round_brackets: list[int] = []
    square_brackets: list[int] = []

    def _multiply_range(start_position: int, multiplier: float) -> None:
        """Apply a weight multiplier to all segments from start_position onward."""
        for p in range(start_position, len(res)):
            res[p][1] *= multiplier

    for m in re_attention.finditer(text):
        token = m.group(0)
        weight = m.group(1)

        if token.startswith("\\"):
            # Escaped character -> literal text
            res.append([token[1:], 1.0])
        elif token == "(":
            # Open round bracket -> push position for later weight application
            round_brackets.append(len(res))
        elif token == "[":
            # Open square bracket -> push position for later weight application
            square_brackets.append(len(res))
        elif weight is not None and round_brackets:
            # Explicit weight: (text:weight)
            _multiply_range(round_brackets.pop(), float(weight))
        elif token == ")" and round_brackets:
            # Close round bracket -> apply default emphasis multiplier
            _multiply_range(round_brackets.pop(), ROUND_BRACKET_MULTIPLIER)
        elif token == "]" and square_brackets:
            # Close square bracket -> apply de-emphasis multiplier
            _multiply_range(square_brackets.pop(), SQUARE_BRACKET_MULTIPLIER)
        else:
            # Plain text segment (includes unmatched brackets as text)
            parts = token.split(BREAK_TOKEN)
            for i, part in enumerate(parts):
                if i > 0:
                    # Insert BREAK separator between chunks
                    res.append(["BREAK", -1])
                if part:
                    res.append([part, 1.0])

    # Merge adjacent segments that share the same weight
    i = 0
    while i + 1 < len(res):
        if res[i][1] == res[i + 1][1]:
            res[i][0] += res[i + 1][0]
            res.pop(i + 1)
        else:
            i += 1

    if not res:
        res = [["", 1.0]]

    # Normalize any leading/trailing whitespace from BREAK insertion
    while res and res[-1][0].strip() == "" and res[-1][1] == 1.0 and len(res) > 1:
        if res[-1][0] == "":
            res.pop()
        else:
            break

    return res
