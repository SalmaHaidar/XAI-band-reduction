from __future__ import annotations

from pathlib import Path

from .config import ExperimentConfig
from .utils import load_json

PAPER_BANDS_FILE = Path(__file__).resolve().parent.parent / "band_lists" / "paper_bands.json"


def band_tag(method: str, k: int, paper: bool) -> str:
    return f"{'paper_' if paper else ''}{method}_k{k}"


def load_bands(cfg: ExperimentConfig, method: str, k: int, paper: bool) -> list:
    """Selected bands (0-based) from the paper's lists, or from this repo's own `select` output."""
    if paper:
        return load_json(PAPER_BANDS_FILE)[cfg.model][cfg.dataset][method][str(k)]
    path = cfg.xai_dir(method) / f"selected_k{k}.json"
    if not path.exists():
        raise FileNotFoundError(f"{path} not found: run `explain`, `evaluate` and `select` first.")
    return load_json(path)["bands"]
