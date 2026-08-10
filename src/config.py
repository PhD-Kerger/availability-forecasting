#!/usr/bin/env python3
"""
Central configuration loader.

All scripts in this project (prepare_dataset.py, train.py, transfer.py,
main.py) load their settings from the single .env.yaml file at the repo
root via `load_config()`. This is the one place that turns the YAML into
typed, path-resolved attributes.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List

import yaml

# config.py lives in src/, .env.yaml and all relative paths live at the repo root.
ROOT_DIR    = Path(__file__).resolve().parent.parent
CONFIG_PATH = ROOT_DIR / ".env.yaml"


@dataclass
class Config:
    # data
    data_dir:              Path
    pretrain_cities:       List[str]
    finetune_cities:       List[str]
    zeroshot_cities:       List[str]
    transfer_strategies:   List[str]
    numeric_features:      List[str]
    categorical_features:  List[str]
    targets:               List[str]

    # graph
    knn_k: int

    # model
    cat_embed_dim:  int
    gat_hidden_dim: int
    gat_heads:      int
    gat_layers:     int
    dropout:        float

    # temporal
    n_time_features: int
    lag_steps:       List[int]
    gru_hidden_dim:  int
    gru_window:      int

    # training
    batch_size:         int
    max_edges_per_step: int
    pretrain_epochs:    int
    finetune_epochs:    int
    lr_pretrain:        float
    lr_finetune:        float

    # paths
    dataset_cache_dir:    Path
    models_dir:           Path
    checkpoint_dir:       Path
    foundation_model:     Path
    pretrain_metrics_csv: Path
    finetune_metrics_csv: Path
    zeroshot_metrics_csv: Path
    predictions_dir:      Path

    raw: Dict[str, Any] = field(default_factory=dict, repr=False)

    @property
    def num_numeric(self) -> int:
        """Total numeric input width fed to the model (parquet + temporal + lag)."""
        return len(self.numeric_features) + self.n_time_features + len(self.lag_steps)

    @property
    def all_cities(self) -> List[str]:
        return self.pretrain_cities + self.finetune_cities + self.zeroshot_cities


def resolve_city_group(cfg: Config, city_split: str) -> List[str]:
    """Resolve a city group name from .env.yaml to an explicit city list."""
    key = city_split.strip().lower()
    if key == "pretrain":
        return list(cfg.pretrain_cities)
    if key == "finetune":
        return list(cfg.finetune_cities)
    if key == "zeroshot":
        return list(cfg.zeroshot_cities)
    if key == "all":
        # Preserve order while removing duplicates.
        return list(dict.fromkeys(cfg.all_cities))
    raise ValueError(
        f"Unknown city split '{city_split}'. Expected one of: pretrain, finetune, zeroshot, all."
    )


def load_config(path: Path | None = None) -> Config:
    """Parse .env.yaml (or *path*) into a `Config` instance with all paths
    resolved relative to the repo root."""
    cfg_path = Path(path) if path is not None else CONFIG_PATH
    with open(cfg_path, encoding="utf-8") as fh:
        raw: Dict[str, Any] = yaml.safe_load(fh)

    p, hp, f, c = (
        raw["paths"], raw["hyperparameters"], raw["features"], raw["cities"],
    )
    t = raw.get("transfer", {})

    return Config(
        data_dir=ROOT_DIR / p["data_dir"],
        pretrain_cities=c["pretrain_cities"],
        finetune_cities=c["finetune_cities"],
        zeroshot_cities=c["zeroshot_cities"],
        transfer_strategies=t.get("strategies", ["finetune", "zeroshot"]),
        numeric_features=f["numeric_features"],
        categorical_features=f["categorical_features"],
        targets=f["targets"],
        knn_k=hp["knn_k"],
        cat_embed_dim=hp["cat_embed_dim"],
        gat_hidden_dim=hp["gat_hidden_dim"],
        gat_heads=hp["gat_heads"],
        gat_layers=hp["gat_layers"],
        dropout=hp["dropout"],
        n_time_features=hp["n_time_features"],
        lag_steps=hp["lag_steps"],
        gru_hidden_dim=hp["gru_hidden_dim"],
        gru_window=hp["gru_window"],
        batch_size=hp["batch_size"],
        max_edges_per_step=hp["max_edges_per_step"],
        pretrain_epochs=hp["pretrain_epochs"],
        finetune_epochs=hp["finetune_epochs"],
        lr_pretrain=float(hp["lr_pretrain"]),
        lr_finetune=float(hp["lr_finetune"]),
        dataset_cache_dir=ROOT_DIR / p["dataset_cache_dir"],
        models_dir=ROOT_DIR / p["models_dir"],
        checkpoint_dir=ROOT_DIR / p["checkpoint_dir"],
        foundation_model=ROOT_DIR / p["foundation_model"],
        pretrain_metrics_csv=ROOT_DIR / p["pretrain_metrics_csv"],
        finetune_metrics_csv=ROOT_DIR / p["finetune_metrics_csv"],
        zeroshot_metrics_csv=ROOT_DIR / p["zeroshot_metrics_csv"],
        predictions_dir=ROOT_DIR / p.get("predictions_dir", "results/predictions"),
        raw=raw,
    )
