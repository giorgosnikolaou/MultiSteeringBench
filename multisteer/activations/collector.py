"""Batched collection of paired activations with persistent hooks."""

from __future__ import annotations

import json
from collections.abc import Iterable, Iterator, Mapping, Sequence
from contextlib import nullcontext
from itertools import batched
from pathlib import Path
from types import TracebackType
from typing import Any, Literal, TextIO, cast

import torch
from torch import Tensor
from transformers import GenerationConfig, PreTrainedModel, PreTrainedTokenizerBase

from multisteer.activations.hooks import PersistentActivationHooks
from multisteer.activations.models import ActivationRecord, ActivationSite
from multisteer.activations.storage import ActivationDataset
from multisteer.data.datasets.training.contrastive import ContrastiveDataset, ContrastivePair
from multisteer.prompting import system_with_instructions

CONTRAST_RENDERING_PROTOCOL = "base-system-plus-branch-instruction-v1"


def pair_conversations(
    pairs: Sequence[ContrastivePair], system_prompt: str, *, positive: bool
) -> list[list[dict[str, str]]]:
    conversations = []
    for pair in pairs:
        instruction = pair.positive_instruction if positive else pair.negative_instruction
        system = system_with_instructions(system_prompt, (instruction,))
        conversations.append(
            [{"role": "system", "content": system}, {"role": "user", "content": pair.prompt}]
        )
    return conversations


def write_rendered_prompts(
    sink: TextIO,
    pairs: Sequence[ContrastivePair],
    tokenizer: PreTrainedTokenizerBase,
    system_prompt: str,
    *,
    chat_template_kwargs: Mapping[str, Any] | None = None,
) -> None:
    """Render the same conversations used for capture, including on cache hits."""
    rendered = [
        tokenizer.apply_chat_template(
            pair_conversations(pairs, system_prompt, positive=positive),
            **{
                **dict(chat_template_kwargs or {}),
                "tokenize": False,
                "add_generation_prompt": True,
            },
        )
        for positive in (True, False)
    ]
    for pair, positive, negative in zip(pairs, *rendered, strict=True):
        sink.write(
            json.dumps(
                {
                    "prompt_id": pair.prompt_id,
                    "attribute_id": pair.attribute_id,
                    "instruction_pair_id": pair.instruction_pair_id,
                    "positive": positive,
                    "negative": negative,
                },
                ensure_ascii=False,
                sort_keys=True,
            )
            + "\n"
        )


class ActivationCollector:
    """Forward each pair branch and persist matched activations as one record."""

    def __init__(
        self,
        model: PreTrainedModel,
        tokenizer: PreTrainedTokenizerBase,
        system_prompt: str,
        sites: Sequence[ActivationSite],
        *,
        batch_size: int = 8,
        positions: Literal["last", "all"] = "last",
        response_tokens: int = 0,
        device: torch.device | str | None = None,
        generation_config: GenerationConfig | None = None,
        chat_template_kwargs: Mapping[str, Any] | None = None,
    ) -> None:
        if batch_size <= 0:
            raise ValueError("batch_size must be positive")
        if positions not in ("last", "all") or response_tokens < 0:
            raise ValueError("invalid token capture settings")
        if response_tokens and positions != "all":
            raise ValueError("response_tokens requires positions='all'")
        self.model = model
        self.tokenizer = tokenizer
        self.system_prompt = system_prompt
        self.sites = tuple(sites)
        self.batch_size = batch_size
        self.positions: Literal["last", "all"] = positions
        self.response_tokens = response_tokens
        self.generation_config = generation_config
        self.chat_template_kwargs = dict(chat_template_kwargs or {})
        self._padding_side: str | None = None
        self.device = (
            torch.device(device) if device is not None else next(model.parameters()).device
        )
        self._hooks = PersistentActivationHooks(model, self.sites)
        self._inference_context = None
        self._was_training: bool | None = None

    def __enter__(self) -> ActivationCollector:
        if self._was_training is not None:
            raise RuntimeError("activation collector is already entered")
        self._was_training = self.model.training
        self.model.eval()
        if self.response_tokens:
            # Generation needs left padding; restored on exit.
            self._padding_side = str(self.tokenizer.padding_side)
            self.tokenizer.padding_side = "left"
        self._inference_context = torch.inference_mode()
        self._inference_context.__enter__()
        try:
            self._hooks.__enter__()
        except BaseException:
            self._inference_context.__exit__(None, None, None)
            self._inference_context = None
            self.model.train(self._was_training)
            self._was_training = None
            if self._padding_side is not None:
                self.tokenizer.padding_side = self._padding_side
                self._padding_side = None
            raise
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc_value: BaseException | None,
        traceback: TracebackType | None,
    ) -> None:
        try:
            self._hooks.__exit__(exc_type, exc_value, traceback)
        finally:
            if self._inference_context is not None:
                self._inference_context.__exit__(exc_type, exc_value, traceback)
                self._inference_context = None
            if self._was_training is not None:
                self.model.train(self._was_training)
                self._was_training = None
            if self._padding_side is not None:
                self.tokenizer.padding_side = self._padding_side
                self._padding_side = None

    def _conversations(
        self, pairs: tuple[ContrastivePair, ...], *, positive: bool
    ) -> list[list[dict[str, str]]]:
        return pair_conversations(pairs, self.system_prompt, positive=positive)

    def _encode(
        self, pairs: tuple[ContrastivePair, ...], *, positive: bool
    ) -> tuple[dict[str, Tensor], Tensor]:
        conversations = self._conversations(pairs, positive=positive)
        encoded = dict(
            cast(
                Mapping[str, Tensor],
                self.tokenizer.apply_chat_template(
                    conversations,
                    **{
                        **self.chat_template_kwargs,
                        "tokenize": True,
                        "add_generation_prompt": True,
                        "padding": True,
                        "return_tensors": "pt",
                        "return_dict": True,
                    },
                ),
            )
        )
        attention_mask = encoded["attention_mask"]
        positions = torch.arange(encoded["input_ids"].shape[1]).expand_as(attention_mask)
        token_indices = positions.masked_fill(attention_mask == 0, -1).max(dim=1).values
        return encoded, token_indices

    def _extend_with_responses(
        self, model_inputs: dict[str, Tensor]
    ) -> tuple[dict[str, Tensor], tuple[str, ...]]:
        """Greedily continue prompts and retain auditable text before the first EOS."""

        completions = self.model.generate(  # type: ignore
            **model_inputs,
            generation_config=self.generation_config,
            max_new_tokens=self.response_tokens,
            num_beams=1,
            num_return_sequences=1,
            return_dict_in_generate=False,
            do_sample=False,
            pad_token_id=self.tokenizer.pad_token_id,
        )
        generated = completions[:, model_inputs["input_ids"].shape[1] :]
        # The model's stop set, not tokenizer.eos_token_id: Qwen ends on either of two
        # tokens, and a branch stopping on the other one would keep its padding masked in.
        config: GenerationConfig = self.generation_config or self.model.generation_config  # type: ignore
        eos = config.eos_token_id
        stop_ids = torch.tensor(
            [eos] if isinstance(eos, int) else (eos or []),
            device=generated.device,
            dtype=generated.dtype,
        )
        # Tokens before each row's first stop token: cumprod zeroes the "not a stop"
        # mask from the first stop onward (also covering whatever generate() pads
        # with after it), and a row with no stop keeps its full budget.
        produced = (~torch.isin(generated, stop_ids)).long().cumprod(dim=1).sum(dim=1)
        response_mask = (
            torch.arange(generated.shape[1], device=generated.device) < produced[:, None]
        ).long()
        responses = tuple(
            self.tokenizer.decode(generated[row, :length].detach().cpu(), skip_special_tokens=True)
            for row, length in enumerate(produced.tolist())
        )
        return (
            {
                "input_ids": completions,
                "attention_mask": torch.cat([model_inputs["attention_mask"], response_mask], dim=1),
            },
            responses,
        )

    def _capture(
        self, pairs: tuple[ContrastivePair, ...], *, positive: bool
    ) -> tuple[
        dict[str, Tensor] | dict[str, list[Tensor]],
        list[int] | None,
        tuple[str, ...] | None,
    ]:
        encoded, token_indices = self._encode(pairs, positive=positive)
        model_inputs = {name: value.to(self.device) for name, value in encoded.items()}
        if self.positions == "last":
            self._hooks.arm(token_indices)
            try:
                self.model(**model_inputs)
                return self._hooks.take(), None, None
            except BaseException:
                self._hooks.disarm()
                raise
        prompt_lengths = encoded["attention_mask"].sum(dim=1).tolist()
        responses = None
        if self.response_tokens:
            model_inputs, responses = self._extend_with_responses(model_inputs)
            # Match generation positions when replaying left-padded completions.
            position_ids = model_inputs["attention_mask"].cumsum(-1) - 1
            model_inputs["position_ids"] = position_ids.masked_fill(
                model_inputs["attention_mask"] == 0, 0
            )
        mask = model_inputs["attention_mask"].cpu()
        starts = mask.argmax(dim=1).tolist()
        lengths = mask.sum(dim=1).tolist()
        self._hooks.arm(token_indices, all_positions=True)
        try:
            self.model(**model_inputs)
            captured = self._hooks.take()
        except BaseException:
            self._hooks.disarm()
            raise
        return (
            {
                site_id: [
                    tensor[row, start : start + length]
                    for row, (start, length) in enumerate(zip(starts, lengths, strict=True))
                ]
                for site_id, tensor in captured.items()
            },
            prompt_lengths,
            responses,
        )

    def collect(
        self,
        pairs: Iterable[ContrastivePair],
        output: Path | str,
        *,
        dataset: ContrastiveDataset,
        attribute_id: str,
        identity: dict[str, Any] | None = None,
        shard_size: int = 1024,
        rendered_prompts: Path | None = None,
    ) -> ActivationDataset:
        """Stream a pair iterator into a self-describing activation artifact.

        With `rendered_prompts`, the exact chat-templated text of both branches is
        written there, one JSON line per pair, in record order.
        """

        if self._was_training is None:
            raise RuntimeError("activation collector must be used as a context manager")

        def records() -> Iterator[ActivationRecord]:
            # This body runs lazily, on the first record pulled by from_records — after it
            # has verified the output directory is empty and created it. The sink lives in
            # that directory, so opening it any earlier would trip the overwrite check.
            with (
                rendered_prompts.open("w", encoding="utf-8")
                if rendered_prompts is not None
                else nullcontext()
            ) as sink:
                for batch in batched(pairs, self.batch_size):
                    # Two forward passes over the same batch, differing only in the
                    # steering instruction, so each pair's activations are exactly matched.
                    positive, positive_prompts, positive_responses = self._capture(
                        batch, positive=True
                    )
                    negative, negative_prompts, negative_responses = self._capture(
                        batch, positive=False
                    )
                    if sink is not None:
                        write_rendered_prompts(
                            sink,
                            batch,
                            self.tokenizer,
                            self.system_prompt,
                            chat_template_kwargs=self.chat_template_kwargs,
                        )
                    for row, pair in enumerate(batch):
                        yield ActivationRecord(
                            source=pair,
                            positive_activations={
                                site.id: positive[site.id][row] for site in self.sites
                            },
                            negative_activations={
                                site.id: negative[site.id][row] for site in self.sites
                            },
                            positive_prompt_tokens=(
                                positive_prompts[row] if positive_prompts else None
                            ),
                            negative_prompt_tokens=(
                                negative_prompts[row] if negative_prompts else None
                            ),
                            positive_response=(
                                positive_responses[row] if positive_responses is not None else None
                            ),
                            negative_response=(
                                negative_responses[row] if negative_responses is not None else None
                            ),
                        )

        return ActivationDataset.from_records(
            output,
            records(),
            model_id=str(getattr(self.model, "name_or_path", type(self.model).__name__)),
            dataset_fingerprint=dataset.source.snapshot.content_fingerprint,
            attribute_id=attribute_id,
            provenance=dataset.source.snapshot.provenance.model_dump(mode="json"),
            identity=identity,
            contrastive_seed=dataset.seed,
            positions=self.positions,
            response_tokens=self.response_tokens,
            sites=self.sites,
            shard_size=shard_size,
        )


__all__ = ["ActivationCollector", "CONTRAST_RENDERING_PROTOCOL"]
