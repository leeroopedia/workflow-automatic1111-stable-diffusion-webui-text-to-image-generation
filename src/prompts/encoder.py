"""
Prompt encoder for converting text prompts into CLIP conditioning tensors.

Handles tokenization, attention weight application, and multi-chunk encoding
for prompts that exceed CLIP's 77-token context window.

Reference: modules/sd_hijack_clip.py in AUTOMATIC1111/stable-diffusion-webui
"""

import logging
from typing import Optional

import torch
from transformers import CLIPTokenizer, CLIPTextModel

from src.prompts.parser import parse_prompt_attention

logger = logging.getLogger(__name__)

# CLIP's maximum token context length
CLIP_MAX_TOKENS = 77

# Special token IDs (standard for CLIP ViT-L/14)
BOS_TOKEN_ID = 49406  # Beginning of sequence
EOS_TOKEN_ID = 49407  # End of sequence


class PromptEncoder:
    """
    Encodes text prompts into conditioning tensors for Stable Diffusion.

    Supports:
      - Attention weight syntax from the prompt parser
      - Multi-chunk encoding for long prompts (>77 tokens)
      - Separate positive and negative prompt encoding

    Args:
        tokenizer: A CLIP tokenizer instance.
        text_encoder: A CLIP text encoder model.
        device: Torch device for tensor operations.
    """

    def __init__(
        self,
        tokenizer: CLIPTokenizer,
        text_encoder: CLIPTextModel,
        device: torch.device,
    ) -> None:
        self.tokenizer = tokenizer
        self.text_encoder = text_encoder
        self.device = device

    def encode(
        self, prompt: str, max_embeddings_multiples: int = 3
    ) -> torch.Tensor:
        """
        Encode a single prompt string into a conditioning tensor.

        Parses attention weights, tokenizes into 77-token chunks, encodes
        each chunk through CLIP, and applies per-token attention weights.

        Args:
            prompt: Text prompt with optional attention syntax.
            max_embeddings_multiples: Maximum number of 77-token chunks
                to encode. Prompts exceeding this are truncated.

        Returns:
            Conditioning tensor of shape ``(1, seq_len, hidden_dim)``.
        """
        parsed = parse_prompt_attention(prompt)
        tokens, weights = self._tokenize_with_weights(
            parsed, max_embeddings_multiples
        )
        return self._encode_token_weights(tokens, weights)

    def encode_prompts(
        self,
        positive_prompt: str,
        negative_prompt: str,
        max_embeddings_multiples: int = 3,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Encode both positive and negative prompts.

        Args:
            positive_prompt: Desired image content description.
            negative_prompt: Undesired content description.
            max_embeddings_multiples: Maximum 77-token chunks per prompt.

        Returns:
            Tuple of ``(positive_conditioning, negative_conditioning)``,
            each of shape ``(1, seq_len, hidden_dim)``.
        """
        pos_cond = self.encode(positive_prompt, max_embeddings_multiples)
        neg_cond = self.encode(negative_prompt, max_embeddings_multiples)

        # Pad the shorter conditioning to match lengths
        max_len = max(pos_cond.shape[1], neg_cond.shape[1])
        if pos_cond.shape[1] < max_len:
            pos_cond = self._pad_conditioning(pos_cond, max_len)
        if neg_cond.shape[1] < max_len:
            neg_cond = self._pad_conditioning(neg_cond, max_len)

        return pos_cond, neg_cond

    def _tokenize_with_weights(
        self,
        parsed_attention: list[list],
        max_chunks: int,
    ) -> tuple[list[list[int]], list[list[float]]]:
        """
        Convert parsed attention segments into token ID chunks with weights.

        Each chunk contains up to 75 content tokens (77 minus BOS and EOS),
        padded with EOS tokens if needed.

        Args:
            parsed_attention: Output from ``parse_prompt_attention()``.
            max_chunks: Maximum number of chunks to produce.

        Returns:
            Tuple of (token_chunks, weight_chunks) where each is a list of
            lists with 77 elements per chunk.
        """
        all_tokens: list[int] = []
        all_weights: list[float] = []

        for text, weight in parsed_attention:
            if text == "BREAK":
                # Pad current chunk to boundary
                remainder = len(all_tokens) % 75
                if remainder > 0:
                    padding = 75 - remainder
                    all_tokens.extend([EOS_TOKEN_ID] * padding)
                    all_weights.extend([1.0] * padding)
                continue

            # Tokenize this segment (skip BOS/EOS added by tokenizer)
            token_ids = self.tokenizer(
                text, add_special_tokens=False, return_tensors=None
            )["input_ids"]

            all_tokens.extend(token_ids)
            all_weights.extend([weight] * len(token_ids))

        # Split into 75-token content chunks
        max_content = 75 * max_chunks
        all_tokens = all_tokens[:max_content]
        all_weights = all_weights[:max_content]

        # Build chunks with BOS/EOS framing
        token_chunks: list[list[int]] = []
        weight_chunks: list[list[float]] = []

        for i in range(0, max(len(all_tokens), 1), 75):
            chunk_tokens = all_tokens[i : i + 75]
            chunk_weights = all_weights[i : i + 75]

            # Pad chunk to 75 tokens
            pad_len = 75 - len(chunk_tokens)
            chunk_tokens.extend([EOS_TOKEN_ID] * pad_len)
            chunk_weights.extend([1.0] * pad_len)

            # Frame with BOS and EOS
            token_chunks.append(
                [BOS_TOKEN_ID] + chunk_tokens + [EOS_TOKEN_ID]
            )
            weight_chunks.append([1.0] + chunk_weights + [1.0])

        return token_chunks, weight_chunks

    @torch.no_grad()
    def _encode_token_weights(
        self,
        token_chunks: list[list[int]],
        weight_chunks: list[list[float]],
    ) -> torch.Tensor:
        """
        Encode token chunks through CLIP and apply attention weights.

        Args:
            token_chunks: List of 77-element token ID lists.
            weight_chunks: List of 77-element weight lists.

        Returns:
            Conditioning tensor of shape ``(1, total_tokens, hidden_dim)``.
        """
        embeddings_list = []

        for tokens, weights in zip(token_chunks, weight_chunks):
            token_tensor = torch.tensor(
                [tokens], dtype=torch.long, device=self.device
            )
            weight_tensor = torch.tensor(
                weights, dtype=torch.float32, device=self.device
            )

            # Get CLIP embeddings
            outputs = self.text_encoder(
                token_tensor, output_hidden_states=True
            )
            # Use the penultimate hidden state (standard for SD 1.x)
            hidden_state = outputs.hidden_states[-2]

            # Apply per-token attention weights
            # Weight 1.0 means no change; >1.0 emphasizes, <1.0 de-emphasizes
            weight_tensor = weight_tensor.unsqueeze(0).unsqueeze(-1)
            weighted = hidden_state * weight_tensor

            embeddings_list.append(weighted)

        # Concatenate all chunks along the sequence dimension
        conditioning = torch.cat(embeddings_list, dim=1)
        return conditioning

    def _pad_conditioning(
        self, cond: torch.Tensor, target_len: int
    ) -> torch.Tensor:
        """
        Pad conditioning tensor to a target sequence length using empty embeddings.

        Args:
            cond: Conditioning tensor of shape ``(1, seq_len, hidden_dim)``.
            target_len: Desired sequence length.

        Returns:
            Padded tensor of shape ``(1, target_len, hidden_dim)``.
        """
        pad_len = target_len - cond.shape[1]
        if pad_len <= 0:
            return cond

        # Encode empty tokens for padding
        empty_tokens = [[BOS_TOKEN_ID] + [EOS_TOKEN_ID] * 76]
        empty_weights = [[1.0] * 77]
        empty_cond = self._encode_token_weights(empty_tokens, empty_weights)

        # Repeat padding to fill the gap
        repeats = (pad_len + empty_cond.shape[1] - 1) // empty_cond.shape[1]
        padding = empty_cond.repeat(1, repeats, 1)[:, :pad_len, :]

        return torch.cat([cond, padding], dim=1)
