"""Resolve immutable model identities before deciding whether weights are needed."""

import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from dotenv import load_dotenv
from huggingface_hub import HfApi
from transformers import AutoConfig, GenerationConfig, PreTrainedTokenizerBase

from multisteer.data.datasets.release import file_checksum
from multisteer.hashing import canonical_json, sha256_text
from multisteer.model.tokenizer import load_tokenizer

# Increment whenever rendering, pair selection, or capture semantics change.
# 3: activations are captured by the vLLM worker that also runs steered generation.
EXTRACTION_PROTOCOL = 3
_COMMIT = re.compile(r"[0-9a-f]{40}")
_NON_SEMANTIC = {
    "token",
    "use_auth_token",
    "cache_dir",
    "local_files_only",
    "force_download",
    "device_map",
    "max_memory",
    "offload_folder",
    "offload_state_dict",
}


def _pin(args: dict[str, Any]) -> tuple[dict[str, Any], dict[str, Any]]:
    pinned = dict(args)
    name = str(pinned["pretrained_model_name_or_path"])
    path = Path(name).expanduser()
    if path.is_dir():
        pinned["pretrained_model_name_or_path"] = str(path.resolve())
        files = {
            str(file.relative_to(path)): file_checksum(file)
            for file in sorted(path.rglob("*"))
            if file.is_file()
        }
        reference = {"local_content": sha256_text(canonical_json(files))}
    else:
        revision = pinned.get("revision") or "main"
        if not _COMMIT.fullmatch(revision):
            revision = HfApi(token=pinned.get("token")).model_info(name, revision=revision).sha
            if not revision:
                raise ValueError(f"model {name!r} has no commit SHA")
        pinned["revision"] = revision
        reference = {"repo_id": name, "revision": revision}
        if pinned.get("trust_remote_code"):
            code_revision = pinned.get("code_revision") or revision
            if not _COMMIT.fullmatch(code_revision):
                code_revision = (
                    HfApi(token=pinned.get("token")).model_info(name, revision=code_revision).sha
                )
                if not code_revision:
                    raise ValueError(f"remote code for model {name!r} has no commit SHA")
            pinned["code_revision"] = code_revision
    options = {
        key: value
        for key, value in pinned.items()
        if key not in _NON_SEMANTIC and key != "pretrained_model_name_or_path"
    }
    return pinned, {**reference, "options": options}


@dataclass(frozen=True)
class PreparedModel:
    model_args: dict[str, Any]
    tokenizer_args: dict[str, Any]
    tokenizer: PreTrainedTokenizerBase
    generation_config: GenerationConfig | None
    identity: dict[str, Any]


def prepare_model(
    model_args: dict[str, Any], tokenizer_args: dict[str, Any], *, response_tokens: int
) -> PreparedModel:
    """Load tokenizer/config metadata, never model weights for remote checkpoints."""
    load_dotenv()
    pinned_model, model_identity = _pin(model_args)
    tokenizer_options = dict(tokenizer_args)
    # A shared repository without an explicit tokenizer revision uses the model's commit.
    if (
        tokenizer_options.get("pretrained_model_name_or_path")
        == model_args.get("pretrained_model_name_or_path")
        and "revision" not in tokenizer_options
        and "revision" in pinned_model
    ):
        tokenizer_options["revision"] = pinned_model["revision"]
    pinned_tokenizer, tokenizer_identity = _pin(tokenizer_options)
    tokenizer = load_tokenizer(pinned_tokenizer)
    template = tokenizer.get_chat_template()  # Fail before loading weights if absent/ambiguous.
    backend = getattr(tokenizer, "backend_tokenizer", None)
    tokenizer_identity.update(
        chat_template=template,
        vocabulary=sha256_text(canonical_json(tokenizer.get_vocab())),
        backend=sha256_text(backend.to_str()) if backend is not None else None,
        special_tokens=tokenizer.special_tokens_map,
        padding_side="left" if response_tokens else tokenizer.padding_side,
        pad_token_id=tokenizer.pad_token_id,
        truncation_side=tokenizer.truncation_side,
    )
    generation = None
    if response_tokens:
        metadata_args = {
            key: value
            for key, value in pinned_model.items()
            if key
            in {
                "pretrained_model_name_or_path",
                "revision",
                "subfolder",
                "cache_dir",
                "token",
                "local_files_only",
                "trust_remote_code",
                "code_revision",
            }
        }
        model_config = AutoConfig.from_pretrained(**metadata_args)
        try:
            generation = GenerationConfig.from_pretrained(
                metadata_args["pretrained_model_name_or_path"],
                **{k: v for k, v in metadata_args.items() if k != "pretrained_model_name_or_path"},
            )
        except OSError:
            generation = GenerationConfig.from_model_config(model_config)
        generation.update(
            max_new_tokens=response_tokens,
            do_sample=False,
            num_beams=1,
            num_return_sequences=1,
            return_dict_in_generate=False,
            pad_token_id=tokenizer.pad_token_id,
        )
    generation_identity = generation.to_dict() if generation is not None else None
    if generation_identity is not None:
        generation_identity.pop("_commit_hash", None)
    return PreparedModel(
        model_args=pinned_model,
        tokenizer_args=pinned_tokenizer,
        tokenizer=tokenizer,
        generation_config=generation,
        identity={
            "protocol": EXTRACTION_PROTOCOL,
            "model": model_identity,
            "tokenizer": tokenizer_identity,
            "generation": generation_identity,
        },
    )
