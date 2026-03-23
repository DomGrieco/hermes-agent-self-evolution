"""Configuration and hermes-agent repo discovery."""
import os
from pathlib import Path
from dataclasses import dataclass, field
from typing import Optional, Dict, Any


@dataclass
class EvolutionConfig:
    """Configuration for a self-evolution optimization run."""

    # hermes-agent repo path
    hermes_agent_path: Path = field(default_factory=lambda: get_hermes_agent_path())

    # Optimization parameters
    iterations: int = 10
    population_size: int = 5

    # LLM configuration
    optimizer_model: str = "openai/gpt-4.1"  # Model for GEPA reflections
    eval_model: str = "openai/gpt-4.1-mini"  # Model for LLM-as-judge scoring
    judge_model: str = "openai/gpt-4.1"  # Model for dataset generation

    # Constraints
    max_skill_size: int = 15_000  # 15KB default
    max_tool_desc_size: int = 500  # chars
    max_param_desc_size: int = 200  # chars
    max_prompt_growth: float = 0.2  # 20% max growth over baseline

    # Eval dataset
    eval_dataset_size: int = 20  # Total examples to generate
    train_ratio: float = 0.5
    val_ratio: float = 0.25
    holdout_ratio: float = 0.25

    # Benchmark gating
    run_pytest: bool = True
    run_tblite: bool = False  # Expensive — opt-in
    tblite_regression_threshold: float = 0.02  # Max 2% regression allowed

    # Output
    output_dir: Path = field(default_factory=lambda: Path("./output"))
    create_pr: bool = True


def get_hermes_agent_path() -> Path:
    """Discover the hermes-agent repo path.

    Priority:
    1. HERMES_AGENT_REPO env var
    2. ~/.hermes/hermes-agent (standard install location)
    3. ../hermes-agent (sibling directory)
    """
    env_path = os.getenv("HERMES_AGENT_REPO")
    if env_path:
        p = Path(env_path).expanduser()
        if p.exists():
            return p

    home_path = Path.home() / ".hermes" / "hermes-agent"
    if home_path.exists():
        return home_path

    sibling_path = Path(__file__).parent.parent.parent / "hermes-agent"
    if sibling_path.exists():
        return sibling_path

    raise FileNotFoundError(
        "Cannot find hermes-agent repo. Set HERMES_AGENT_REPO env var "
        "or ensure it exists at ~/.hermes/hermes-agent"
    )


def get_dspy_lm_kwargs() -> Dict[str, Any]:
    """Return optional LM kwargs from the current runtime environment.

    DSPy/LiteLLM can use explicit api_key/base_url kwargs more reliably than
    relying on provider-specific env var inference, especially for OpenRouter.
    """
    kwargs: Dict[str, Any] = {}
    api_key = os.getenv("OPENAI_API_KEY", "").strip() or os.getenv("OPENROUTER_API_KEY", "").strip()
    base_url = os.getenv("OPENAI_BASE_URL", "").strip() or os.getenv("OPENROUTER_BASE_URL", "").strip()
    api_base = os.getenv("OPENAI_API_BASE", "").strip()
    if api_key:
        kwargs["api_key"] = api_key
    if base_url:
        kwargs["base_url"] = base_url
    elif api_base:
        kwargs["base_url"] = api_base
    return kwargs


def apply_runtime_env_overrides(kwargs: Dict[str, Any]) -> None:
    """Mirror explicit LM kwargs into env vars for deeper DSPy/LiteLLM internals.

    Some optimizers create nested LM usage paths that rely on env-based provider
    discovery instead of preserving constructor kwargs. Setting both OpenAI and
    OpenRouter variants makes runtime resolution more reliable.
    """
    api_key = str(kwargs.get("api_key", "") or "").strip()
    base_url = str(kwargs.get("base_url", "") or "").strip()
    if api_key:
        os.environ["OPENAI_API_KEY"] = api_key
        os.environ["OPENROUTER_API_KEY"] = api_key
    if base_url:
        os.environ["OPENAI_BASE_URL"] = base_url
        os.environ["OPENROUTER_BASE_URL"] = base_url
