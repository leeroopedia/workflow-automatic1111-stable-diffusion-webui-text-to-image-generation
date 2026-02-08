"""Prompt parsing and encoding modules."""

from src.prompts.parser import parse_prompt_attention

__all__ = ["parse_prompt_attention", "PromptEncoder"]


def __getattr__(name: str):
    if name == "PromptEncoder":
        from src.prompts.encoder import PromptEncoder

        return PromptEncoder
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
