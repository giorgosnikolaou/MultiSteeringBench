"""Tokenizer loading shared by the coordinator processes."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any, cast

from transformers import AutoTokenizer, PreTrainedTokenizerBase


def load_tokenizer(tokenizer_args: Mapping[str, Any]) -> PreTrainedTokenizerBase:
    """Load a tokenizer with an explicit padding token for batched collection."""

    tokenizer = AutoTokenizer.from_pretrained(**dict(tokenizer_args))
    if tokenizer.pad_token_id is None:
        if tokenizer.eos_token_id is None:
            raise ValueError("tokenizer needs either a padding token or an EOS token")
        tokenizer.pad_token = tokenizer.eos_token
    return cast(PreTrainedTokenizerBase, tokenizer)


__all__ = ["load_tokenizer"]
