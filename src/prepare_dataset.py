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


def main() -> None:
    cfg = load_config()
    print("Config loaded from .env.yaml")
    print(f"Cities: {len(cfg.pretrain_cities)} pretrain, "
          f"{len(cfg.finetune_cities)} fine-tune, {len(cfg.zeroshot_cities)} zero-shot")

    con = duckdb.connect()

    print("\n[1/3]  Building vocabulary over all cities …")
    vocab = build_vocabulary(con, cfg.all_cities, cfg)
    for f in cfg.categorical_features:
        print(f"         {f}: {len(vocab[f])} categories")

    print("\n[2/3]  Loading + processing data …")
    print("  Pretrain cities:")
    pretrain_data = prepare_city_data(cfg.pretrain_cities, con, vocab, cfg)
    print("  Fine-tune cities:")
    finetune_data = prepare_city_data(cfg.finetune_cities, con, vocab, cfg)
    print("  Zero-shot cities:")
    zeroshot_data = prepare_city_data(cfg.zeroshot_cities, con, vocab, cfg)

    print(f"\n[3/3]  Saving dataset cache → {cfg.dataset_cache_dir}/ …")
    save_vocab(vocab, cfg)
    save_city_cache(pretrain_data, cfg.dataset_cache_dir)
    save_city_cache(finetune_data, cfg.dataset_cache_dir)
    save_city_cache(zeroshot_data, cfg.dataset_cache_dir)
    print("  Cache saved.")


if __name__ == "__main__":
    main()
