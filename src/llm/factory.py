import os
from pathlib import Path
from typing import Optional

import yaml

from src.llm.client import OpenAICompatClient


def load_llm_from_profile(
    profile: str,
    config_path: str = "configs/models.yaml",
    cache_path: Optional[str] = "results/cache/llm_cache.sqlite",
    model_override: Optional[str] = None,
) -> OpenAICompatClient:
    cfg_file = Path(config_path)
    if not cfg_file.exists():
        raise FileNotFoundError(f"Model config file not found: {config_path}")

    with cfg_file.open("r", encoding="utf-8") as f:
        data = yaml.safe_load(f)

    profiles = data.get("profiles", {})
    if profile not in profiles:
        available = ", ".join(sorted(profiles.keys()))
        raise ValueError(f"Unknown model profile '{profile}'. Available: {available}")

    spec = profiles[profile]
    api_key_env = spec.get("api_key_env", "OPENAI_API_KEY")
    api_key = os.getenv(api_key_env, "")
    base_url = spec["base_url"]

    # Local Ollama does not require a real secret key
    if not api_key and "localhost" not in base_url and "127.0.0.1" not in base_url:
        raise EnvironmentError(
            f"Missing API key for profile '{profile}'. Please set environment variable {api_key_env}."
        )

    model = model_override or spec["model"]
    return OpenAICompatClient(
        model=model,
        base_url=base_url,
        api_key=api_key or "ollama",
        api_key_env=api_key_env,
        cache_path=cache_path,
        reasoning_effort=spec.get("reasoning_effort") if model == spec["model"] else None,
    )
