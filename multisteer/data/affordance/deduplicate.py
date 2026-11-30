"""Find semantically similar prompt candidates with embeddings and HNSW."""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from pathlib import Path

import hnswlib
import hydra
import numpy as np
from matplotlib import pyplot as plt
from omegaconf import DictConfig, OmegaConf
from sentence_transformers import SentenceTransformer

from multisteer.data.affordance.core.artifacts import write_json, write_jsonl
from multisteer.data.affordance.generation.schemas import Candidate

# Increment whenever this script changes so artifacts from different implementations never mix.
ALGORITHM_VERSION = "embedding-hnsw-v2"


@dataclass(frozen=True)
class NeighborPair:
    """One unique pair returned by semantic nearest-neighbor search."""

    left_index: int
    right_index: int
    similarity: float


def load_candidates(path: Path) -> list[Candidate]:
    """Load and validate candidate JSONL records."""

    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"Candidate file does not exist: {path}")

    candidates: list[Candidate] = []
    with path.open(encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            try:
                candidates.append(Candidate.model_validate_json(line))
            except Exception as error:
                raise ValueError(f"Invalid candidate at {path}:{line_number}: {error}") from error

    if not candidates:
        raise ValueError(f"Candidate file is empty: {path}")
    candidate_ids = [candidate.candidate_id for candidate in candidates]
    if len(candidate_ids) != len(set(candidate_ids)):
        raise ValueError(f"Candidate IDs must be unique in {path}")
    return candidates


def embed_prompts(
    prompts: list[str],
    *,
    model_name: str,
    batch_size: int,
    device: str | None = None,
) -> np.ndarray:
    """Encode prompts once as normalized float32 sentence embeddings."""

    model = SentenceTransformer(model_name, device=device)
    embeddings = model.encode(
        prompts,
        batch_size=batch_size,
        show_progress_bar=True,
        convert_to_numpy=True,
        normalize_embeddings=True,
    )
    result = np.asarray(embeddings, dtype=np.float32)
    if result.ndim != 2 or result.shape[0] != len(prompts):
        raise ValueError(f"Embedding model returned unexpected shape {result.shape}")
    if not np.isfinite(result).all():
        raise ValueError("Embedding model returned non-finite values")
    return result


def find_neighbor_pairs(
    embeddings: np.ndarray,
    *,
    neighbors: int,
    min_similarity: float,
    m: int = 16,
    ef_construction: int = 200,
    ef_search: int = 100,
) -> list[NeighborPair]:
    """Build an in-memory HNSW index and return unique neighboring pairs."""

    if embeddings.ndim != 2 or not len(embeddings):
        raise ValueError("Embeddings must be a non-empty two-dimensional array")
    if neighbors < 1:
        raise ValueError("neighbors must be at least 1")
    if not -1.0 <= min_similarity <= 1.0:
        raise ValueError("min_similarity must be between -1 and 1")
    if len(embeddings) == 1:
        return []

    # Seeded and single-threaded: the HNSW graph depends on insertion interleaving,
    # so the default thread pool would make the neighbor set machine-dependent.
    index = hnswlib.Index(space="cosine", dim=embeddings.shape[1])
    index.init_index(
        max_elements=len(embeddings),
        M=m,
        ef_construction=ef_construction,
        random_seed=8,
    )
    index.add_items(embeddings, np.arange(len(embeddings)), num_threads=1)

    query_size = min(len(embeddings), neighbors + 1)
    index.set_ef(max(ef_search, query_size))
    labels, distances = index.knn_query(embeddings, k=query_size)

    unique_pairs: dict[tuple[int, int], float] = {}
    for source_index, (source_labels, source_distances) in enumerate(
        zip(labels, distances, strict=True)
    ):
        accepted_neighbors = 0
        for target_index, distance in zip(
            source_labels.tolist(), source_distances.tolist(), strict=True
        ):
            if target_index == source_index:
                continue
            if accepted_neighbors == neighbors:
                break
            accepted_neighbors += 1
            similarity = 1.0 - float(distance)
            if similarity < min_similarity:
                continue
            pair = tuple(sorted((source_index, target_index)))
            unique_pairs[pair] = max(similarity, unique_pairs.get(pair, -1.0))

    return sorted(
        (
            NeighborPair(left_index=left, right_index=right, similarity=similarity)
            for (left, right), similarity in unique_pairs.items()
        ),
        key=lambda pair: (-pair.similarity, pair.left_index, pair.right_index),
    )


def pair_records(
    pairs: list[NeighborPair], candidates: list[Candidate]
) -> list[dict[str, object]]:
    """Materialize neighbor pairs as readable JSONL records."""

    def candidate_record(index: int) -> dict[str, object]:
        candidate = candidates[index]
        return {
            "candidate_id": candidate.candidate_id,
            "request_id": candidate.request_id,
            "prompt": candidate.prompt,
        }

    return [
        {
            "similarity": round(pair.similarity, 6),
            "left": candidate_record(pair.left_index),
            "right": candidate_record(pair.right_index),
        }
        for pair in pairs
    ]


def log_run(
    pairs: list[NeighborPair],
    candidates: list[Candidate],
    *,
    cfg: DictConfig,
    candidates_path: Path,
) -> Path:
    """Write one versioned evaluation run with config, examples, statistics, and plots."""

    version_dir = Path(str(cfg.storage.artifact_root)) / "deduplication" / ALGORITHM_VERSION
    version_dir.mkdir(parents=True, exist_ok=True)
    run_numbers = [
        int(path.name.removeprefix("run-"))
        for path in version_dir.iterdir()
        if path.is_dir() and path.name.removeprefix("run-").isdigit()
    ]
    run_id = f"run-{max(run_numbers, default=0) + 1:06d}"
    run_dir = version_dir / run_id
    run_dir.mkdir()

    records = pair_records(pairs, candidates)
    scores = np.array([pair.similarity for pair in pairs])
    resolved_config = OmegaConf.to_container(cfg, resolve=True)
    if not isinstance(resolved_config, dict):
        raise TypeError("Deduplication config must resolve to an object")
    resolved_config.update(
        algorithm_version=ALGORITHM_VERSION,
        deduplication_run_id=run_id,
        run_directory=str(run_dir),
        candidates_path=str(candidates_path.resolve()),
        candidates_sha256=hashlib.sha256(candidates_path.read_bytes()).hexdigest(),
    )
    write_json(run_dir / "config.json", resolved_config)
    write_jsonl(run_dir / "semantic-neighbors.jsonl", records)

    examples: list[str] = []
    bins: list[dict[str, int | float]] = []
    if len(scores):
        edges = (
            np.linspace(scores.min(), scores.max(), 11)
            if scores.min() != scores.max()
            else np.linspace(scores.min() - 0.05, scores.max() + 0.05, 11)
        )
        assignments = np.clip(np.searchsorted(edges, scores, side="right") - 1, 0, 9)
        for bin_index in range(10):
            indices = np.flatnonzero(assignments == bin_index)
            selected = indices[
                np.linspace(0, len(indices) - 1, min(10, len(indices)), dtype=int)
            ]
            lower = round(float(edges[bin_index]), 6)
            upper = round(float(edges[bin_index + 1]), 6)
            pair_count = int(len(indices))
            bins.append(
                {
                    "bin": bin_index,
                    "lower": lower,
                    "upper": upper,
                    "pair_count": pair_count,
                }
            )
            examples.append(
                f"{'=' * 80}\n"
                f"BIN {bin_index}: {lower} / {upper}\n"
                f"{pair_count} pairs\n"
                f"{'=' * 80}"
            )

            examples.extend(
                f"{pairs[index].similarity:.6f}\n"
                f"{candidates[pairs[index].left_index].prompt}\n"
                f"{candidates[pairs[index].right_index].prompt}"
                for index in selected
            )
    example_text = "\n\n".join(examples) + "\n" if examples else ""
    (run_dir / "examples.txt").write_text(example_text, encoding="utf-8")

    quantiles = np.quantile(scores, [0.05, 0.25, 0.5, 0.75, 0.95]) if len(scores) else None
    summary = {
        "candidate_count": len(candidates),
        "neighbor_pair_count_at_or_above_min_similarity": len(pairs),
        "score_population": "unique HNSW neighbor pairs at or above min_similarity",
        "score_min": None if not len(scores) else round(float(scores.min()), 6),
        "score_max": None if not len(scores) else round(float(scores.max()), 6),
        "score_mean": None if not len(scores) else round(float(scores.mean()), 6),
        "score_quantiles": (
            None
            if quantiles is None
            else dict(
                zip(("p05", "p25", "median", "p75", "p95"), quantiles.tolist(), strict=True)
            )
        ),
        "bins": bins,
    }
    write_json(run_dir / "summary.json", summary)

    plt.switch_backend("Agg")
    figure, axes = plt.subplots(1, 2, figsize=(10, 4))
    if len(scores):
        axes[0].hist(scores, bins=30, color="#4C78A8", edgecolor="white")
        ordered = np.sort(scores)
        axes[1].plot(ordered, np.arange(1, len(ordered) + 1) / len(ordered))
    axes[0].set(title="Similarity distribution", xlabel="Cosine similarity", ylabel="Pairs")
    axes[1].set(title="Empirical CDF", xlabel="Cosine similarity", ylabel="Fraction ≤ score")
    for axis in axes:
        axis.grid(alpha=0.2)
    figure.tight_layout()
    figure.savefig(run_dir / "similarity-distribution.png", dpi=160)
    plt.close(figure)
    return run_dir


def format_summary(
    *,
    candidate_count: int,
    pairs: list[dict[str, object]],
    model_name: str,
    neighbors: int,
    min_similarity: float,
    examples: int,
    output_path: Path,
) -> str:
    """Format a compact terminal summary."""

    prompt_ids = {
        side["candidate_id"]
        for pair in pairs
        for side in (pair["left"], pair["right"])
        if isinstance(side, dict)
    }
    lines = [
        "Semantic neighbor search",
        f"Candidates: {candidate_count:,}",
        f"Embedding model: {model_name}",
        f"Neighbors requested per prompt: {neighbors}",
        f"Pairs with cosine similarity >= {min_similarity:.3f}: {len(pairs):,}",
        f"Prompts in those pairs: {len(prompt_ids):,}",
        "Highest-scoring examples:",
    ]
    for pair in pairs[:examples]:
        left = pair["left"]
        right = pair["right"]
        if not isinstance(left, dict) or not isinstance(right, dict):
            continue
        lines.extend(
            [
                f"  [{pair['similarity']:.3f}]",
                f"    A: {left['prompt']}",
                f"    B: {right['prompt']}",
            ]
        )
    lines.append(f"Run artifacts: {output_path.parent}")
    return "\n".join(lines)


@hydra.main(version_base=None, config_path="../../../configs", config_name="affordance/deduplicate")
def main(cfg: DictConfig) -> None:
    candidates_path = Path(str(cfg.candidates_path))
    candidates = load_candidates(candidates_path)
    embeddings = embed_prompts(
        [candidate.prompt for candidate in candidates],
        model_name=str(cfg.model),
        batch_size=int(cfg.batch_size),
        device=None if cfg.device is None else str(cfg.device),
    )
    pairs = find_neighbor_pairs(
        embeddings,
        neighbors=int(cfg.neighbors),
        min_similarity=float(cfg.min_similarity),
        m=int(cfg.ann.m),
        ef_construction=int(cfg.ann.ef_construction),
        ef_search=int(cfg.ann.ef_search),
    )
    run_dir = log_run(pairs, candidates, cfg=cfg, candidates_path=candidates_path)
    records = pair_records(pairs, candidates)
    print(
        format_summary(
            candidate_count=len(candidates),
            pairs=records,
            model_name=str(cfg.model),
            neighbors=int(cfg.neighbors),
            min_similarity=float(cfg.min_similarity),
            examples=int(cfg.examples),
            output_path=run_dir / "semantic-neighbors.jsonl",
        )
    )


if __name__ == "__main__":
    main()


__all__ = [
    "NeighborPair",
    "embed_prompts",
    "find_neighbor_pairs",
    "format_summary",
    "load_candidates",
    "log_run",
    "pair_records",
]
