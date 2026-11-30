"""Deterministic generation-request planning from the affordance configuration."""

from __future__ import annotations

import random
from collections.abc import Mapping, Sequence
from typing import Any

from multisteer.data.affordance.generation.schemas import GenerationRequest
from multisteer.hashing import sha256_text


def format_generation_target(definition: Mapping[str, Any]) -> str:
    """Render only the target meaning needed by the prompt generator."""

    return str(definition["description"]).strip()


def format_validation_rubric(definition: Mapping[str, Any]) -> str:
    """Render one decision rubric, including its validator-only examples."""

    lines = [
        "Definition:",
        str(definition["description"]).strip(),
        "Pass when:",
        *[f"- {condition}" for condition in definition["pass_when"]],
        "Fail when:",
        *[f"- {condition}" for condition in definition["fail_when"]],
        *_format_examples("Positive examples", definition["positive_examples"]),
        *_format_examples("Negative examples", definition["negative_examples"]),
    ]
    return "\n".join(lines)


def plan_generation_requests(
    *,
    count: int,
    seed: int,
    domains: Sequence[Mapping[str, Any]],
    affordances: Sequence[Mapping[str, Any]],
    audiences: Sequence[str],
    contexts: Sequence[str],
    phrasings: Sequence[str],
) -> list[GenerationRequest]:
    """Create a prefix-stable, balanced sequence of generation requests."""

    domain_order = list(domains)
    affordance_order = list(affordances)
    order_rng = random.Random(seed)
    order_rng.shuffle(domain_order)
    order_rng.shuffle(affordance_order)

    requests: list[GenerationRequest] = []
    for index in range(count):
        domain_index = index % len(domain_order)
        block_index = index // len(domain_order)
        affordance_index = (domain_index + block_index) % len(affordance_order)
        domain = domain_order[domain_index]
        affordance = affordance_order[affordance_index]
        variation_key = sha256_text(f"{seed}:{index}")
        choice_rng = random.Random(int(variation_key, 16))
        diversity_assignment = " ".join(
            [
                f"Topic: {choice_rng.choice(domain['topics'])}.",
                f"Audience: {choice_rng.choice(audiences)}.",
                f"Context: {choice_rng.choice(contexts)}.",
                f"Phrasing: {choice_rng.choice(phrasings)}.",
                f"Internal variation key: {variation_key[:12]}; never reproduce this key.",
            ]
        )
        requests.append(
            GenerationRequest(
                request_id=f"request-{index:06d}",
                domain=domain["id"],
                target_affordance_ids=(affordance["id"],),
                diversity_assignment=diversity_assignment,
            )
        )
    return requests


def plan_targeted_requests(
    *,
    targets: Sequence[Sequence[str]],
    start_index: int,
    seed: int,
    domains: Sequence[Mapping[str, Any]],
    audiences: Sequence[str],
    contexts: Sequence[str],
    phrasings: Sequence[str],
    constructions: Sequence[Mapping[str, Any]],
) -> list[GenerationRequest]:
    """Create deterministic requests for specific affordance tuples."""

    domain_order = list(domains)
    random.Random(seed).shuffle(domain_order)
    construction_order = list(constructions)
    random.Random(f"{seed}:constructions").shuffle(construction_order)
    pool_positions: dict[tuple[str, ...], int] = {}
    requests: list[GenerationRequest] = []
    for offset, target in enumerate(targets):
        index = start_index + offset
        domain = domain_order[index % len(domain_order)]
        variation_key = sha256_text(f"{seed}:{index}")
        choice_rng = random.Random(int(variation_key, 16))
        variation = [
            f"Topic: {choice_rng.choice(domain['topics'])}.",
            f"Audience: {choice_rng.choice(audiences)}.",
            f"Context: {choice_rng.choice(contexts)}.",
            f"Phrasing: {choice_rng.choice(phrasings)}.",
        ]
        construction = _select_construction(
            constructions=construction_order,
            target_affordance_ids=target,
            pool_positions=pool_positions,
        )
        if construction is not None:
            variation.append(f"Construction: {construction}")
        variation.append(
            f"Internal variation key: {variation_key[:12]}; never reproduce this key."
        )
        requests.append(
            GenerationRequest(
                request_id=f"request-{index:06d}",
                domain=domain["id"],
                target_affordance_ids=tuple(target),
                diversity_assignment=" ".join(variation),
            )
        )
    return requests


def _select_construction(
    *,
    constructions: Sequence[Mapping[str, Any]],
    target_affordance_ids: Sequence[str],
    pool_positions: dict[tuple[str, ...], int],
) -> str | None:
    target_ids = set(target_affordance_ids)
    matching = [
        construction
        for construction in constructions
        if set(construction["when_targets_include"]) <= target_ids
    ]
    specificity = max(len(construction["when_targets_include"]) for construction in matching)
    if len(target_ids) == 1 and specificity == 0:
        return None

    pool = [
        construction
        for construction in matching
        if len(construction["when_targets_include"]) == specificity
    ]
    pool_key = tuple(str(construction["instruction"]) for construction in pool)
    position = pool_positions.get(pool_key, 0)
    pool_positions[pool_key] = position + 1
    return str(pool[position % len(pool)]["instruction"])


def _format_examples(heading: str, examples: Sequence[str]) -> list[str]:
    return [
        heading + ":",
        *[f"- {example}" for example in examples],
    ]


__all__ = [
    "format_generation_target",
    "format_validation_rubric",
    "plan_generation_requests",
    "plan_targeted_requests",
]
