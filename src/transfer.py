#!/usr/bin/env python3
"""
Transfer-learning stage.

Runs one or more transfer strategies on the foundation model
(cfg.foundation_model) using the dataset cache produced by
prepare_dataset.py. No pretraining happens here.

Strategies (configured via `transfer.strategies` in .env.yaml):
  - finetune                    : freeze GAT + GRU, fine-tune the rest
  - finetune-unfreeze-gru       : unfreeze GRU, keep all GAT layers frozen
  - finetune-unfreeze-last-gat  : unfreeze only the last GAT layer, freeze GRU
  - finetune-unfreeze-both      : unfreeze GRU + all GAT layers
  - zeroshot                    : evaluate the untouched foundation model

Per fine-tune city and strategy:
  - resumable checkpoint : {cfg.checkpoint_dir}/{tag}_{city}.pt (deleted on completion)
  - per-epoch metrics    : per-strategy CSV derived from cfg.finetune_metrics_csv
  - final weights        : {cfg.models_dir}/{tag}_{city}.pt
Cities whose fine-tuned weights already exist are skipped.

Usage (from the repo root):
    python main.py transfer
"""

from __future__ import annotations

from datetime import datetime

import torch

from .common import (
    append_csv_row,
    build_model,
    evaluate,
    load_city_cache,
    load_foundation_weights,
    load_vocab,
    print_metrics,
    run_training,
    safe_city_name,
)
from .config import Config, load_config
from .logger import AFLogger

logger = AFLogger.get_logger(__name__)

# Each fine-tune strategy maps to its freeze configuration, a filename tag and
# a human-readable description used in log output.
FINETUNE_STRATEGIES = {
    "finetune": {
        "tag":          "finetuned",
        "freeze_gat":   True,
        "freeze_gat_except_last": False,
        "freeze_gru":   True,
        "csv_suffix":   "",
        "description":  "freeze GAT + GRU",
    },
    "finetune-unfreeze-gru": {
        "tag":          "finetuned_unfreeze_gru",
        "freeze_gat":   True,
        "freeze_gat_except_last": False,
        "freeze_gru":   False,
        "csv_suffix":   "_unfreeze_gru",
        "description":  "unfreeze GRU, freeze all GAT",
    },
    "finetune-unfreeze-last-gat": {
        "tag":          "finetuned_unfreeze_last_gat",
        "freeze_gat":   False,
        "freeze_gat_except_last": True,
        "freeze_gru":   True,
        "csv_suffix":   "_unfreeze_last_gat",
        "description":  "unfreeze last GAT, freeze GRU",
    },
    "finetune-unfreeze-both": {
        "tag":          "finetuned_unfreeze_both",
        "freeze_gat":   False,
        "freeze_gat_except_last": False,
        "freeze_gru":   False,
        "csv_suffix":   "_unfreeze_both",
        "description":  "unfreeze GRU + all GAT",
    },
}


def _run_finetune(cfg: Config, strategy: str, cat_vocab_sizes: list[int]) -> None:
    spec        = FINETUNE_STRATEGIES[strategy]
    tag         = spec["tag"]
    metrics_csv = cfg.finetune_metrics_csv
    if spec["csv_suffix"]:
        metrics_csv = metrics_csv.with_name(
            f"{metrics_csv.stem}{spec['csv_suffix']}{metrics_csv.suffix}"
        )

    city_data_all = load_city_cache(cfg.finetune_cities, cfg.dataset_cache_dir)

    for city in cfg.finetune_cities:
        safe_city      = safe_city_name(city)
        finetuned_path = cfg.models_dir / f"{tag}_{safe_city}.pt"

        if finetuned_path.exists():
            logger.info("[%s] already fine-tuned (%s) -> %s (skipping)", city, strategy, finetuned_path.name)
            continue

        model = build_model(cfg, cat_vocab_sizes)
        model.load_state_dict(load_foundation_weights(cfg))

        ckpt_path = cfg.checkpoint_dir / f"{tag}_{safe_city}.pt"

        logger.info("[%s] Fine-tuning (%s) from foundation model weights ...", city, spec["description"])
        run_training(
            model,
            {city: city_data_all[city]},
            cfg,
            n_epochs=cfg.finetune_epochs,
            lr=cfg.lr_finetune,
            freeze_gat=spec["freeze_gat"],
            freeze_gat_except_last=spec["freeze_gat_except_last"],
            freeze_gru=spec["freeze_gru"],
            label=f"{strategy}-{safe_city}",
            ckpt_path=ckpt_path,
            csv_path=metrics_csv,
        )

        cfg.models_dir.mkdir(parents=True, exist_ok=True)
        torch.save(model.state_dict(), finetuned_path)
        logger.info("[%s] Saved -> %s", city, finetuned_path)


def _run_zeroshot(cfg: Config, cat_vocab_sizes: list[int]) -> None:
    model = build_model(cfg, cat_vocab_sizes)
    model.load_state_dict(load_foundation_weights(cfg))
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)

    city_data = load_city_cache(cfg.zeroshot_cities, cfg.dataset_cache_dir)

    logger.info("Loaded foundation model + %d zero-shot city(ies)", len(cfg.zeroshot_cities))

    for city in cfg.zeroshot_cities:
        metrics = evaluate(model, {city: city_data[city]}, cfg, split="test")
        print_metrics(metrics, cfg, title=f"Zero-shot test: {city}")
        append_csv_row(cfg.zeroshot_metrics_csv, {
            "logged_at": datetime.utcnow().strftime("%Y-%m-%dT%H:%M:%S"),
            "city":      city,
            **{k: (round(v, 6) if isinstance(v, float) else v) for k, v in metrics.items()},
        })

    logger.info("Results appended to %s", cfg.zeroshot_metrics_csv)


def main() -> None:
    cfg = load_config()
    vocab = load_vocab(cfg)
    cat_vocab_sizes = [len(vocab[f]) for f in cfg.categorical_features]

    for strategy in cfg.transfer_strategies:
        logger.info("===== Transfer strategy: %s =====", strategy)
        if strategy == "zeroshot":
            _run_zeroshot(cfg, cat_vocab_sizes)
        elif strategy in FINETUNE_STRATEGIES:
            _run_finetune(cfg, strategy, cat_vocab_sizes)
        else:
            raise ValueError(
                f"Unknown transfer strategy '{strategy}'. Expected one of: "
                f"{', '.join([*FINETUNE_STRATEGIES, 'zeroshot'])}."
            )

    logger.info("Done.")


if __name__ == "__main__":
    main()
