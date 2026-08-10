#!/usr/bin/env python3
"""
Predict one city using a selected model and export row-level features + predictions.

Usage examples:
    python main.py predict --city aachen --model foundation --split test
    python main.py predict --city altdorf --model finetuned --split all
    python main.py predict --city aachen --model models/custom.pt --output results/aachen_pred.parquet
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import torch

from .common import (
    DEVICE,
    build_model,
    compute_metrics,
    dataset_cache_ready,
    load_city_cache,
    load_vocab,
    print_metrics,
    safe_city_name,
)
from .config import load_config
from .logger import AFLogger

logger = AFLogger.get_logger(__name__)


def _resolve_model_path(city: str, model_arg: str, models_dir: Path, foundation_model: Path) -> Tuple[Path, str]:
    key = model_arg.strip().lower()
    if key == "foundation":
        return foundation_model, "foundation"
    if key == "finetuned":
        finetuned = models_dir / f"finetuned_{safe_city_name(city)}.pt"
        return finetuned, "finetuned"

    model_path = Path(model_arg).expanduser()
    if not model_path.is_absolute():
        model_path = Path.cwd() / model_path
    return model_path, model_path.stem


def _load_state_dict_from_path(path: Path) -> dict:
    obj = torch.load(path, map_location=DEVICE, weights_only=False)
    if isinstance(obj, dict) and "model" in obj and not all(hasattr(v, "shape") for v in obj.values()):
        return obj["model"]
    return obj


def _split_mask(data: dict, split: str) -> np.ndarray:
    if split == "all":
        return np.ones(data["X_num"].shape[0], dtype=bool)
    return data[f"{split}_mask"]


def _row_split_names(data: dict, ts_idx: np.ndarray) -> List[str]:
    names: List[str] = []
    for t in ts_idx:
        if data["train_mask"][t]:
            names.append("train")
        elif data["val_mask"][t]:
            names.append("val")
        else:
            names.append("test")
    return names


@torch.no_grad()
def _predict_city(
    model,
    data: dict,
    cfg,
    split: str,
) -> Tuple[Dict[str, np.ndarray], Dict[str, float]]:
    model.eval()
    use_amp = DEVICE.type == "cuda"

    mask = _split_mask(data, split)
    ts_arr = np.where(mask)[0]
    if ts_arr.size == 0:
        raise ValueError(f"No timestamps available for split '{split}'.")

    ei = data["edge_index"].to(DEVICE)
    n_nodes = data["X_num"].shape[1]
    n_num = data["X_num"].shape[2]
    n_cat = data["X_cat"].shape[2]

    edge_count = ei.shape[1]
    max_b = max(1, (cfg.max_edges_per_step * 4) // max(edge_count, 1))
    eval_b = min(cfg.batch_size * 4, max_b)

    n_targets = len(cfg.targets)
    all_pred_batches: List[np.ndarray] = []
    all_true_batches: List[np.ndarray] = []

    row_city: List[np.ndarray] = []
    row_ts: List[np.ndarray] = []
    row_split: List[np.ndarray] = []
    row_node_idx: List[np.ndarray] = []
    row_x_num: List[np.ndarray] = []
    row_x_cat: List[np.ndarray] = []
    row_y_true: List[np.ndarray] = []
    row_y_pred: List[np.ndarray] = []

    for i in range(0, len(ts_arr), eval_b):
        batch_ts = ts_arr[i:i + eval_b]
        bsz = len(batch_ts)

        xn_list, xc_list = [], []
        for t in batch_ts:
            t0 = max(0, t - cfg.gru_window + 1)
            xn_w = data["X_num"][t0:t + 1]
            xc_w = data["X_cat"][t0:t + 1]
            if xn_w.shape[0] < cfg.gru_window:
                pad = cfg.gru_window - xn_w.shape[0]
                xn_w = np.concatenate([np.zeros((pad, n_nodes, n_num), dtype=np.float32), xn_w], axis=0)
                xc_w = np.concatenate([np.zeros((pad, n_nodes, n_cat), dtype=np.int64), xc_w], axis=0)
            xn_list.append(xn_w)
            xc_list.append(xc_w)

        xn = torch.from_numpy(np.concatenate(xn_list, axis=1)).to(DEVICE, non_blocking=True)
        xc = torch.from_numpy(np.concatenate(xc_list, axis=1)).to(DEVICE, non_blocking=True)
        ei_b = torch.cat([ei + b * n_nodes for b in range(bsz)], dim=1)

        with torch.amp.autocast(device_type=DEVICE.type, enabled=use_amp):
            pred = model(xn, xc, ei_b)

        pred_np = pred.cpu().numpy().reshape(bsz, n_nodes, n_targets)
        true_np = data["Y"][batch_ts]
        x_num_np = data["X_num"][batch_ts]
        x_cat_np = data["X_cat"][batch_ts]

        all_pred_batches.append(pred_np.reshape(-1, n_targets))
        all_true_batches.append(true_np.reshape(-1, n_targets))

        row_city.append(np.full((bsz * n_nodes,), "", dtype=object))
        row_ts.append(np.repeat(np.array([data["timestamps"][t] for t in batch_ts], dtype=object), n_nodes))
        row_split.append(np.repeat(np.array(_row_split_names(data, batch_ts), dtype=object), n_nodes))
        row_node_idx.append(np.tile(np.arange(n_nodes, dtype=np.int64), bsz))
        row_x_num.append(x_num_np.reshape(-1, n_num))
        row_x_cat.append(x_cat_np.reshape(-1, n_cat))
        row_y_true.append(true_np.reshape(-1, n_targets))
        row_y_pred.append(pred_np.reshape(-1, n_targets))

    preds = np.concatenate(all_pred_batches, axis=0)
    targets = np.concatenate(all_true_batches, axis=0)
    metrics = compute_metrics(preds, targets, cfg)

    out = {
        "city": np.concatenate(row_city, axis=0),
        "timestamp": np.concatenate(row_ts, axis=0),
        "split": np.concatenate(row_split, axis=0),
        "node_idx": np.concatenate(row_node_idx, axis=0),
        "x_num": np.concatenate(row_x_num, axis=0),
        "x_cat": np.concatenate(row_x_cat, axis=0),
        "y_true": np.concatenate(row_y_true, axis=0),
        "y_pred": np.concatenate(row_y_pred, axis=0),
    }
    return out, metrics


def _build_export_table(
    city: str,
    arrays: Dict[str, np.ndarray],
    cfg,
) -> pa.Table:
    x_num = arrays["x_num"]
    x_cat = arrays["x_cat"]
    y_true = arrays["y_true"]
    y_pred = arrays["y_pred"]

    # Synthetic numeric feature names for appended temporal + lag inputs.
    time_feat_names = [
        "hour_sin", "hour_cos",
        "dow_sin", "dow_cos",
        "doy_sin", "doy_cos",
    ]
    lag_names = [f"{cfg.targets[0]}_lag_{lag}" for lag in cfg.lag_steps]
    num_names = list(cfg.numeric_features) + time_feat_names + lag_names

    if len(num_names) != x_num.shape[1]:
        raise ValueError(
            f"Numeric feature count mismatch: names={len(num_names)} vs data={x_num.shape[1]}"
        )

    data_dict: Dict[str, pa.Array] = {
        "city": pa.array(np.full(arrays["city"].shape[0], city, dtype=object), type=pa.string()),
        "timestamp": pa.array(arrays["timestamp"], type=pa.string()),
        "split": pa.array(arrays["split"], type=pa.string()),
        "node_idx": pa.array(arrays["node_idx"], type=pa.int64()),
    }

    for i, name in enumerate(num_names):
        data_dict[name] = pa.array(x_num[:, i], type=pa.float32())

    for i, name in enumerate(cfg.categorical_features):
        data_dict[f"{name}_id"] = pa.array(x_cat[:, i], type=pa.int64())

    for i, target in enumerate(cfg.targets):
        true_vals = y_true[:, i]
        pred_vals = y_pred[:, i]
        err_vals = pred_vals - true_vals
        data_dict[f"{target}_true"] = pa.array(true_vals, type=pa.float32())
        data_dict[f"{target}_pred"] = pa.array(pred_vals, type=pa.float32())
        data_dict[f"{target}_error"] = pa.array(err_vals, type=pa.float32())

    return pa.table(data_dict)


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Predict one city with a selected model and export features + predictions.",
    )
    parser.add_argument("--city", required=True, help="City name to predict.")
    parser.add_argument(
        "--model",
        required=True,
        help="Model to use: 'foundation', 'finetuned' (for this city), or a .pt path.",
    )
    parser.add_argument(
        "--split",
        choices=["all", "train", "val", "test"],
        default="all",
        help="Which split to run and export. Default: all.",
    )
    parser.add_argument(
        "--output",
        default=None,
        help="Optional output parquet path. Defaults to models/predictions_<city>_<model>_<split>.parquet",
    )
    return parser


def main(argv: List[str] | None = None) -> None:
    args = build_arg_parser().parse_args(argv)

    cfg = load_config()
    if not dataset_cache_ready(cfg):
        logger.error("No dataset cache found under %s/. Run `python main.py data` first.", cfg.dataset_cache_dir)
        raise SystemExit(1)

    model_path, model_label = _resolve_model_path(args.city, args.model, cfg.models_dir, cfg.foundation_model)
    if not model_path.exists():
        logger.error("Model file not found: %s", model_path)
        raise SystemExit(1)

    vocab = load_vocab(cfg)
    cat_vocab_sizes = [len(vocab[f]) for f in cfg.categorical_features]
    model = build_model(cfg, cat_vocab_sizes)
    model.load_state_dict(_load_state_dict_from_path(model_path))
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)

    city_data = load_city_cache([args.city], cfg.dataset_cache_dir)
    arrays, metrics = _predict_city(model, city_data[args.city], cfg, split=args.split)

    print_metrics(metrics, cfg, title=f"Predict: city={args.city} model={args.model} split={args.split}")

    if args.output is None:
        default_name = f"predictions_{safe_city_name(args.city)}_{model_label}_{args.split}.parquet"
        output_path = cfg.predictions_dir / safe_city_name(args.city) / default_name
    else:
        output_path = Path(args.output).expanduser()
        if not output_path.is_absolute():
            output_path = Path.cwd() / output_path

    output_path.parent.mkdir(parents=True, exist_ok=True)
    table = _build_export_table(args.city, arrays, cfg)
    pq.write_table(table, output_path, compression="snappy")

    logger.info("Saved predictions + features to %s", output_path)
    logger.info("Rows exported: %s", f"{table.num_rows:,}")


if __name__ == "__main__":
    main()
