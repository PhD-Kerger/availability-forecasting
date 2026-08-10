#!/usr/bin/env python3
"""
Dataset-creation stage.

Reads the raw Parquet files (via DuckDB) for every city referenced in
.env.yaml (pretrain + fine-tune + zero-shot cities), builds the
categorical vocabulary, constructs the KNN graph per city, computes the
time/lag features and writes everything to dataset_cache/ as one .npz
per city plus a shared vocab.json.

This is the only script that touches raw Parquet data. Every later stage
(train.py, transfer.py) reads exclusively from the cache produced here.

Usage (from the repo root):
    python main.py data
"""

from __future__ import annotations

import duckdb

from .common import build_vocabulary, prepare_city_data, save_city_cache, save_vocab
from .config import load_config
from .logger import AFLogger

logger = AFLogger.get_logger(__name__)


def main() -> None:
    cfg = load_config()
    logger.info("Config loaded from .env.yaml")
    logger.info(
        "Cities: %d pretrain, %d fine-tune, %d zero-shot",
        len(cfg.pretrain_cities), len(cfg.finetune_cities), len(cfg.zeroshot_cities),
    )

    con = duckdb.connect()

    try:
        logger.info("[1/3] Building vocabulary over all cities ...")
        vocab = build_vocabulary(con, cfg.all_cities, cfg)
        for f in cfg.categorical_features:
            logger.info("  %s: %d categories", f, len(vocab[f]))

        logger.info("[2/3] Loading + processing data ...")
        logger.info("Pretrain cities:")
        pretrain_data = prepare_city_data(cfg.pretrain_cities, con, vocab, cfg)
        logger.info("Fine-tune cities:")
        finetune_data = prepare_city_data(cfg.finetune_cities, con, vocab, cfg)
        logger.info("Zero-shot cities:")
        zeroshot_data = prepare_city_data(cfg.zeroshot_cities, con, vocab, cfg)
    except FileNotFoundError as e:
        logger.error("Dataset creation failed: %s", e)
        raise SystemExit(1) from e

    logger.info("[3/3] Saving dataset cache -> %s/ ...", cfg.dataset_cache_dir)
    save_vocab(vocab, cfg)
    save_city_cache(pretrain_data, cfg.dataset_cache_dir)
    save_city_cache(finetune_data, cfg.dataset_cache_dir)
    save_city_cache(zeroshot_data, cfg.dataset_cache_dir)
    logger.info("Cache saved.")


if __name__ == "__main__":
    main()
