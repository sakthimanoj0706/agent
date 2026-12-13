from __future__ import annotations
import os
from dataclasses import dataclass
from pathlib import Path

@dataclass
class Config:
    repo_root: Path
    dataset_dir: Path
    requests_csv: Path
    output_csv: Path
    traces_dir: Path
    eval_dir: Path
    llm_provider: str
    llm_model: str
    vision_model: str
    llm_timeout: int
    llm_enabled: bool
    llm_policy: str
    max_new_llm_calls: int
    quota_stop_pct: float

    @staticmethod
    def from_env(repo_root: Path | None = None) -> "Config":
        root = repo_root or Path(__file__).resolve().parents[2]
        dataset_dir = Path(os.environ.get("ORCHESTRATE_DATASET_DIR", str(root / "dataset")))
        requests_csv = Path(os.environ.get("ORCHESTRATE_REQUESTS_CSV", str(dataset_dir / "marketing_requests.csv")))
        provider = os.environ.get("ORCHESTRATE_PROVIDER", "antigravity").strip().lower()
        default_model = "gemini-4-hydrogen-low" if provider == "antigravity" else "opencode/big-pickle"
        return Config(
            repo_root=root,
            dataset_dir=dataset_dir,
            requests_csv=requests_csv,
            output_csv=root / "output.csv",
            traces_dir=root / "traces",
            eval_dir=root / "evaluation",
            llm_provider=provider,
            llm_model=os.environ.get("ORCHESTRATE_MODEL", default_model),
            vision_model=os.environ.get("ORCHESTRATE_VISION_MODEL", "opencode/nemotron-3-super-free"),
            llm_timeout=int(os.environ.get("ORCHESTRATE_LLM_TIMEOUT", "120")),
            llm_enabled=os.environ.get("ORCHESTRATE_LLM_ENABLED", "1") != "0",
            llm_policy=os.environ.get("ORCHESTRATE_LLM_POLICY", "selective").strip().lower(),
            max_new_llm_calls=int(os.environ.get("ORCHESTRATE_MAX_NEW_LLM_CALLS", "4")),
            quota_stop_pct=float(os.environ.get("ORCHESTRATE_QUOTA_STOP_PCT", "35.0")),
        )
