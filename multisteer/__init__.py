"""A unified benchmark for modular, multi-attribute LLM steering."""

from omegaconf import OmegaConf

from multisteer.config_resolvers import activation_sites, singleton_site_values, site_ids

__version__ = "0.1.0"

# Registered at package import so it exists before any Hydra entrypoint resolves
# its config: "Qwen/Qwen3-8B" -> "Qwen3-8B".
OmegaConf.register_new_resolver("basename", lambda path: str(path).rsplit("/", 1)[-1])
OmegaConf.register_new_resolver("activation_sites", activation_sites)
OmegaConf.register_new_resolver("site_ids", site_ids)
OmegaConf.register_new_resolver("singleton_site_values", singleton_site_values)
