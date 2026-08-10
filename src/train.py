#!/usr/bin/env python3
"""
Pretraining stage.

Reads the cached dataset produced by prepare_dataset.py (dataset_cache/)
and pretrains the GAT+GRU model on cfg.pretrain_cities. The result is
saved as the foundation model (cfg.foundation_model, i.e.
models/foundation_model.pt) that transfer.py builds on.

No Parquet/DuckDB access happens here — this script only reads the
dataset cache.

Usage (from the repo root):
    python main.py train
"""

from __future__ import annotations

from datetime import datetime

import torch

from .common import (
    DEVICE,
    build_model,
    dataset_cache_ready,
    load_city_cache,
    load_vocab,
    run_training,
)
from .config import load_config
from .logger import AFLogger

logger = AFLogger.get_logger(__name__)


def main() -> None:
    cfg = load_config()
    logger.info("Device: %s", DEVICE)

    if not dataset_cache_ready(cfg):
        logger.error("No dataset cache found under %s/. Run `python main.py data` first.", cfg.dataset_cache_dir)
        raise SystemExit(1)

    run_id = datetime.utcnow().strftime("%Y%m%d_%H%M%S")
    logger.info("Run ID : %s (metrics -> %s)", run_id, cfg.pretrain_metrics_csv)

    logger.info("[1/3] Loading cached dataset from %s/ ...", cfg.dataset_cache_dir)
    vocab = load_vocab(cfg)
    pretrain_data = load_city_cache(cfg.pretrain_cities, cfg.dataset_cache_dir)
    cat_vocab_sizes = [len(vocab[f]) for f in cfg.categorical_features]

    logger.info("[2/3] Creating model ...")
    model = build_model(cfg, cat_vocab_sizes)
    n_param = sum(p.numel() for p in model.parameters() if p.requires_grad)
    logger.info("Trainable parameters: %s", f"{n_param:,}")
    logger.info(
        "Input feature dim: %d numeric (%d parquet + %d temporal sin/cos + %d lagged avail) "
        "+ %d x %d embedded categorical",
        cfg.num_numeric, len(cfg.numeric_features), cfg.n_time_features, len(cfg.lag_steps),
        len(cfg.categorical_features), cfg.cat_embed_dim,
    )

    if cfg.foundation_model.exists():
        logger.info("[3/3] Loading existing model from %s ...", cfg.foundation_model)
        model.load_state_dict(torch.load(cfg.foundation_model, map_location=DEVICE, weights_only=True))
        logger.info("Loaded. Delete this file to force retraining.")
        return

    logger.info("[3/3] Pretraining ...")
    run_training(
        model, pretrain_data, cfg,
        n_epochs=cfg.pretrain_epochs, lr=cfg.lr_pretrain,
        freeze_gat=False, freeze_gru=False, label="Pretrain",
        ckpt_path=cfg.checkpoint_dir / "pretrain.pt",
        run_id=run_id, csv_path=cfg.pretrain_metrics_csv,
        snapshot_dir=cfg.checkpoint_dir / "snapshots",
    )

    cfg.foundation_model.parent.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), cfg.foundation_model)
    logger.info("Saved -> %s", cfg.foundation_model)


if __name__ == "__main__":
    main()
