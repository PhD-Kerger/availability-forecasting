#!/usr/bin/env python3
"""
Shared building blocks for the whole availability-forecasting pipeline.

Every stage (dataset creation, pretraining, fine-tuning, zero-shot eval)
imports from this single module so the GAT+GRU model architecture, the
graph construction, the vocabulary/feature encoding, the dataset cache
format and the train/eval loops only exist once. All settings are passed
in via a `config.Config` instance (see config.py / .env.yaml) instead of
module-level constants.
"""

from __future__ import annotations

import csv
import glob
import json
import time
import unicodedata
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Tuple

import duckdb
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .config import Config
from .logger import AFLogger

logger = AFLogger.get_logger(__name__)

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

Vocab = Dict[str, Dict[str, int]]


# ──────────────────────────────────────────────────────────────────────────────
# Filesystem helpers
# ──────────────────────────────────────────────────────────────────────────────
def safe_city_name(city: str) -> str:
    """Filesystem-safe, unicode-normalised version of a city name."""
    safe = city.replace("/", "_").replace(" ", "_")
    return unicodedata.normalize("NFD", safe)


def city_cache_path(city: str, cache_dir: Path) -> Path:
    return cache_dir / f"{safe_city_name(city)}.npz"


def append_csv_row(csv_path: Path, row: dict) -> None:
    """Append one row to *csv_path*, writing the header on first use."""
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    write_header = not csv_path.exists() or csv_path.stat().st_size == 0
    with open(csv_path, "a", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(row.keys()))
        if write_header:
            writer.writeheader()
        writer.writerow(row)


# ──────────────────────────────────────────────────────────────────────────────
# Graph construction
# ──────────────────────────────────────────────────────────────────────────────
def _haversine_matrix(lats: np.ndarray, lons: np.ndarray) -> np.ndarray:
    """Vectorised pairwise haversine distance matrix [N, N] in km."""
    lr   = np.radians(lats)
    lo   = np.radians(lons)
    dlat = lr[:, None] - lr[None, :]
    dlon = lo[:, None] - lo[None, :]
    a    = (np.sin(dlat / 2) ** 2
            + np.cos(lr[:, None]) * np.cos(lr[None, :]) * np.sin(dlon / 2) ** 2)
    return 6371.0 * 2.0 * np.arcsin(np.sqrt(np.clip(a, 0.0, 1.0)))


def build_edge_index(lats: List[float], lons: List[float], knn_k: int) -> torch.Tensor:
    """
    Build a COO edge_index tensor [2, E] using a K-nearest-neighbour graph.
    Each station is connected to its *knn_k* nearest neighbours (by
    haversine distance). Edges are made bidirectional and deduplicated.
    """
    dist = _haversine_matrix(np.array(lats, dtype=np.float64),
                             np.array(lons, dtype=np.float64))
    N = dist.shape[0]
    np.fill_diagonal(dist, np.inf)

    k = min(knn_k, N - 1)
    nn_idx = np.argsort(dist, axis=1)[:, :k]   # [N, k]

    src = np.repeat(np.arange(N), k)
    dst = nn_idx.ravel()

    all_src = np.concatenate([src, dst])
    all_dst = np.concatenate([dst, src])
    edges   = np.unique(np.stack([all_src, all_dst], axis=1), axis=0)

    return torch.tensor(edges.T.copy(), dtype=torch.long)  # [2, E]


# ──────────────────────────────────────────────────────────────────────────────
# Vocabulary
# ──────────────────────────────────────────────────────────────────────────────
def resolve_city_parquet_glob(city: str, cfg: Config) -> str:
    """Return the Parquet glob pattern for *city*, failing fast with a clear
    error if it matches no files (instead of a raw DuckDB IOException)."""
    pattern = str(cfg.data_dir / city / "*.parquet")
    if not glob.glob(pattern):
        logger.error(
            "No Parquet files found for city '%s' (pattern: %s). Check that "
            "'paths.data_dir' and the 'cities' lists in .env.yaml match your "
            "actual data layout under %s.",
            city, pattern, cfg.data_dir,
        )
        raise FileNotFoundError(
            f"No Parquet files found for city '{city}' (pattern: {pattern}). "
            f"Check paths.data_dir and the cities lists in .env.yaml."
        )
    return pattern


def build_vocabulary(con: duckdb.DuckDBPyConnection, cities: List[str], cfg: Config) -> Vocab:
    """Scan every city and build str→int mapping for each categorical feature."""
    vocab: Vocab = {f: {"<UNK>": 0} for f in cfg.categorical_features}
    for city in cities:
        path = resolve_city_parquet_glob(city, cfg)
        for feat in cfg.categorical_features:
            rows = con.execute(
                f"SELECT DISTINCT CAST({feat} AS VARCHAR) "
                f"FROM read_parquet('{path}')"
            ).fetchall()
            for (val,) in rows:
                if val is not None and val not in vocab[feat]:
                    vocab[feat][val] = len(vocab[feat])
    return vocab


def _encode_categorical(values: np.ndarray, feat_vocab: Dict[str, int]) -> np.ndarray:
    return np.array(
        [feat_vocab.get(str(v) if v is not None else "<UNK>", 0) for v in values],
        dtype=np.int64,
    )


def load_vocab(cfg: Config) -> Vocab:
    with open(cfg.dataset_cache_dir / "vocab.json", encoding="utf-8") as fh:
        return json.load(fh)


def save_vocab(vocab: Vocab, cfg: Config) -> None:
    cfg.dataset_cache_dir.mkdir(parents=True, exist_ok=True)
    with open(cfg.dataset_cache_dir / "vocab.json", "w", encoding="utf-8") as fh:
        json.dump(vocab, fh)


# ──────────────────────────────────────────────────────────────────────────────
# Data loading (Parquet + DuckDB → per-city tensors)
# ──────────────────────────────────────────────────────────────────────────────
def _compute_time_features(timestamps: List[str]) -> np.ndarray:
    """Return sin/cos encodings for hour-of-day, day-of-week, day-of-year. Shape [T, 6]."""
    feats = np.zeros((len(timestamps), 6), dtype=np.float32)
    for i, ts in enumerate(timestamps):
        dt   = datetime.fromisoformat(ts[:19].replace("T", " "))
        hour = dt.hour + dt.minute / 60.0
        dow  = dt.weekday()             # 0 = Monday
        doy  = dt.timetuple().tm_yday   # 1–366
        feats[i, 0] = np.sin(2 * np.pi * hour / 24.0)
        feats[i, 1] = np.cos(2 * np.pi * hour / 24.0)
        feats[i, 2] = np.sin(2 * np.pi * dow  / 7.0)
        feats[i, 3] = np.cos(2 * np.pi * dow  / 7.0)
        feats[i, 4] = np.sin(2 * np.pi * doy  / 365.0)
        feats[i, 5] = np.cos(2 * np.pi * doy  / 365.0)
    return feats


def load_city_data(
    city:  str,
    con:   duckdb.DuckDBPyConnection,
    vocab: Vocab,
    cfg:   Config,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, list, List[float], List[float]]:
    """
    Load all data for one city from Parquet via DuckDB.

    Returns
    -------
    X_num      float32  [T, N, F_num]  – numeric node features per timestamp
    X_cat      int64    [T, N, F_cat]  – categorical node features (as vocab ids)
    Y          float32  [T, N, len(targets)]  – target (n_vehicles)
    unique_ts  list[str]  length T     – sorted ISO timestamp strings
    lats       list[float] length N    – station latitudes
    lons       list[float] length N    – station longitudes
    """
    path = resolve_city_parquet_glob(city, cfg)

    # Cast timestamp to VARCHAR for robust handling of timezone-aware types.
    # ISO strings sort chronologically, which is what we need for the time split.
    select_cols = (
        ["CAST(timestamp AS VARCHAR) AS ts_str", "CAST(station_id AS VARCHAR) AS sid_str"]
        + cfg.numeric_features
        + cfg.categorical_features
        + cfg.targets
    )
    raw = con.execute(
        f"SELECT {', '.join(select_cols)} "
        f"FROM read_parquet('{path}') "
        f"ORDER BY timestamp, station_id"
    ).fetchnumpy()

    ts_raw  = raw["ts_str"].astype(str)
    sid_raw = raw["sid_str"].astype(str)

    # np.unique on string arrays sorts lexicographically;
    # ISO-format timestamps sort chronologically ✓
    unique_ts,  t_ind = np.unique(ts_raw,  return_inverse=True)
    unique_sid, s_ind = np.unique(sid_raw, return_inverse=True)
    T, N = len(unique_ts), len(unique_sid)

    F_num = len(cfg.numeric_features)
    F_cat = len(cfg.categorical_features)

    X_num = np.zeros((T, N, F_num), dtype=np.float32)
    X_cat = np.zeros((T, N, F_cat), dtype=np.int64)
    Y     = np.zeros((T, N, len(cfg.targets)), dtype=np.float32)

    for fi, feat in enumerate(cfg.numeric_features):
        X_num[t_ind, s_ind, fi] = raw[feat].astype(np.float32)

    for fi, feat in enumerate(cfg.categorical_features):
        X_cat[t_ind, s_ind, fi] = _encode_categorical(raw[feat], vocab[feat])

    for fi, feat in enumerate(cfg.targets):
        Y[t_ind, s_ind, fi] = raw[feat].astype(np.float32)

    # Station coordinates – static per station; use last seen value
    lat_arr = raw["latitude"].astype(np.float64)
    lon_arr = raw["longitude"].astype(np.float64)
    lat_map: Dict[str, float] = {}
    lon_map: Dict[str, float] = {}
    for i, s in enumerate(sid_raw):
        lat_map[s] = float(lat_arr[i])
        lon_map[s] = float(lon_arr[i])

    lats = [lat_map[s] for s in unique_sid]
    lons = [lon_map[s] for s in unique_sid]

    # Append sin/cos time encodings (same for all nodes)
    time_feats = _compute_time_features(unique_ts.tolist())          # [T, 6]
    X_num = np.concatenate(
        [X_num, np.tile(time_feats[:, None, :], (1, N, 1))], axis=2
    )

    # Append lagged availability features: n_vehicles at t−lag  [T, N, len(lag_steps)]
    if cfg.lag_steps:
        avail     = Y[:, :, 0]                                       # [T, N]
        lag_feats = np.zeros((T, N, len(cfg.lag_steps)), dtype=np.float32)
        for fi, lag in enumerate(cfg.lag_steps):
            if T > lag:
                lag_feats[lag:, :, fi] = avail[:T - lag, :]
        X_num = np.concatenate([X_num, lag_feats], axis=2)

    return X_num, X_cat, Y, unique_ts.tolist(), lats, lons


def prepare_city_data(
    cities: List[str],
    con:    duckdb.DuckDBPyConnection,
    vocab:  Vocab,
    cfg:    Config,
) -> Dict[str, dict]:
    """Load and index all cities; build graph edge sets; create time-split masks.

    The split is the fixed 60/20/20 fraction split.
    """
    city_data: Dict[str, dict] = {}
    for city in cities:
        logger.info("Loading city '%s' ...", city)
        X_num, X_cat, Y, timestamps, lats, lons = load_city_data(city, con, vocab, cfg)
        edge_index = build_edge_index(lats, lons, cfg.knn_k)

        T   = len(timestamps)
        idx = np.arange(T)

        n_train = int(T * 0.6)
        n_val   = int(T * 0.8)

        city_data[city] = {
            "X_num":      X_num,              # [T, N, F_num]
            "X_cat":      X_cat,              # [T, N, F_cat]
            "Y":          Y,                  # [T, N, len(targets)]
            "timestamps": timestamps,
            "edge_index": edge_index,         # [2, E]  CPU tensor
            "train_mask": idx < n_train,
            "val_mask":   (idx >= n_train) & (idx < n_val),
            "test_mask":  idx >= n_val,
        }
        E = edge_index.shape[1]
        logger.info(
            "  %-30s T=%6d  N=%4d  E=%6d  train=%d  val=%d  test=%d",
            city, T, X_num.shape[1], E, n_train, n_val - n_train, T - n_val,
        )
    return city_data


# ──────────────────────────────────────────────────────────────────────────────
# Dataset cache (city .npz files consumed by every downstream stage)
# ──────────────────────────────────────────────────────────────────────────────
def save_city_cache(city_data: Dict[str, dict], cache_dir: Path) -> None:
    cache_dir.mkdir(parents=True, exist_ok=True)
    for city, d in city_data.items():
        path = city_cache_path(city, cache_dir)
        np.savez_compressed(
            path,
            X_num       = d["X_num"],
            X_cat       = d["X_cat"],
            Y           = d["Y"],
            timestamps  = np.array(d["timestamps"]),
            edge_index  = d["edge_index"].numpy(),
            train_mask  = d["train_mask"],
            val_mask    = d["val_mask"],
            test_mask   = d["test_mask"],
        )


def load_city_cache(cities: List[str], cache_dir: Path) -> Dict[str, dict]:
    city_data: Dict[str, dict] = {}
    for city in cities:
        path = city_cache_path(city, cache_dir)
        logger.info("Loading city cache '%s' from %s", city, path)
        z = np.load(path, allow_pickle=False)
        city_data[city] = {
            "X_num":      z["X_num"],
            "X_cat":      z["X_cat"],
            "Y":          z["Y"],
            "timestamps": z["timestamps"].tolist(),
            "edge_index": torch.from_numpy(z["edge_index"]),
            "train_mask": z["train_mask"],
            "val_mask":   z["val_mask"],
            "test_mask":  z["test_mask"],
        }
    return city_data


def dataset_cache_ready(cfg: Config) -> bool:
    return (cfg.dataset_cache_dir / "vocab.json").exists()


# ──────────────────────────────────────────────────────────────────────────────
# Foundation-model weights
# ──────────────────────────────────────────────────────────────────────────────
def load_foundation_weights(cfg: Config) -> dict:
    """
    Load the foundation model checkpoint. Accepts either a raw state_dict
    (torch.save(model.state_dict(), ...)) or a checkpoint dict that wraps
    the weights under a "model" key.
    """
    obj = torch.load(cfg.foundation_model, map_location=DEVICE, weights_only=False)
    if isinstance(obj, dict) and "model" in obj and not all(hasattr(v, "shape") for v in obj.values()):
        return obj["model"]
    return obj


# ──────────────────────────────────────────────────────────────────────────────
# GAT Layer
# ──────────────────────────────────────────────────────────────────────────────
class GATLayer(nn.Module):
    """
    Single multi-head Graph Attention layer.

    Messages flow along directed edges in edge_index[0] → edge_index[1].
    Attention scores use the concatenation of source and destination
    transformed features, as in Veličković et al. (2018).
    Outputs from all heads are averaged (not concatenated), keeping the
    feature dimension constant across layers for easy residual connections.
    """

    def __init__(self, in_dim: int, out_dim: int, heads: int, dropout: float = 0.1):
        super().__init__()
        self.heads     = heads
        self.out_dim   = out_dim
        self.W         = nn.Linear(in_dim, out_dim * heads, bias=False)
        self.a         = nn.Parameter(torch.empty(heads, 2 * out_dim))
        nn.init.xavier_uniform_(self.a)
        self.leaky     = nn.LeakyReLU(negative_slope=0.2)
        self.attn_drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor, edge_index: torch.Tensor) -> torch.Tensor:
        """
        Parameters
        ----------
        x          : [N, in_dim]
        edge_index : [2, E]  (row 0 = source, row 1 = destination)

        Returns
        -------
        [N, out_dim]  – aggregated node representations
        """
        N   = x.size(0)
        H   = self.heads
        Fo  = self.out_dim
        src = edge_index[0]   # [E]
        dst = edge_index[1]   # [E]

        h     = self.W(x).view(N, H, Fo)
        h_src = h[src]   # [E, H, Fo]
        h_dst = h[dst]   # [E, H, Fo]

        e = self.leaky(
            (torch.cat([h_src, h_dst], dim=-1) * self.a).sum(dim=-1)
        )

        # Numerically-stable edge-softmax
        e      = e - e.max(dim=0, keepdim=True).values   # [E, H]
        e_exp  = e.exp()

        norm   = torch.zeros(N, H, device=x.device)
        norm.scatter_add_(0, dst.unsqueeze(1).expand(-1, H), e_exp)
        alpha  = self.attn_drop(e_exp / (norm[dst] + 1e-8))   # [E, H]

        agg = torch.zeros(N, H, Fo, device=x.device)
        agg.scatter_add_(
            0,
            dst.view(-1, 1, 1).expand(-1, H, Fo),
            h_src * alpha.unsqueeze(-1),   # [E, H, Fo]
        )

        return agg.mean(dim=1)


# ──────────────────────────────────────────────────────────────────────────────
# GNN Model
# ──────────────────────────────────────────────────────────────────────────────
class GNNModel(nn.Module):
    """
    Stacked GAT model for multi-target node-level regression.

    Input  : numeric node features  +  embedded categorical node features
    Output : availability prediction per node (n_vehicles)
    """

    def __init__(
        self,
        num_numeric:     int,
        cat_vocab_sizes: List[int],
        n_targets:       int,
        cat_embed_dim:   int,
        hidden_dim:      int,
        gru_hidden_dim:  int,
        heads:           int,
        n_layers:        int,
        dropout:         float,
    ):
        super().__init__()
        # One embedding table per categorical feature; index 0 = <UNK> / padding
        self.cat_embeds = nn.ModuleList([
            nn.Embedding(vocab_size + 1, cat_embed_dim, padding_idx=0)
            for vocab_size in cat_vocab_sizes
        ])

        in_dim = num_numeric + len(cat_vocab_sizes) * cat_embed_dim

        # GRU encodes the temporal window per node before spatial aggregation
        self.gru = nn.GRU(
            input_size  = in_dim,
            hidden_size = gru_hidden_dim,
            batch_first = False,   # input: [W, N, in_dim]
        )

        # Input projection from GRU output to the hidden dimension used by all GAT layers
        self.proj = nn.Sequential(
            nn.Linear(gru_hidden_dim, hidden_dim),
            nn.ELU(),
        )

        # GAT layers with LayerNorm + residual connection
        self.gat_layers = nn.ModuleList([
            GATLayer(hidden_dim, hidden_dim, heads, dropout)
            for _ in range(n_layers)
        ])
        self.norms = nn.ModuleList([nn.LayerNorm(hidden_dim) for _ in range(n_layers)])
        self.drop  = nn.Dropout(dropout)

        # Output head: hidden → availability prediction
        self.head = nn.Linear(hidden_dim, n_targets)

    def forward(
        self,
        x_num:      torch.Tensor,   # [W, N, F_num]
        x_cat:      torch.Tensor,   # [W, N, F_cat]  integer indices
        edge_index: torch.Tensor,   # [2, E]
    ) -> torch.Tensor:              # [N, n_targets]
        # Embed categoricals for every step in the window
        embeds = [emb(x_cat[:, :, i]) for i, emb in enumerate(self.cat_embeds)]
        x      = torch.cat([x_num] + embeds, dim=-1)   # [W, N, in_dim]

        # GRU over time; take the last hidden state → [N, gru_hidden_dim]
        x, _ = self.gru(x)
        x    = x[-1]                                    # [N, gru_hidden_dim]

        x = self.proj(x)                                # [N, hidden_dim]

        for gat, norm in zip(self.gat_layers, self.norms):
            x = norm(x + self.drop(gat(x, edge_index)))

        return self.head(x)   # [N, n_targets]


def build_model(cfg: Config, cat_vocab_sizes: List[int]) -> GNNModel:
    """Build a GNNModel with the dimensions defined in the config."""
    model = GNNModel(
        num_numeric     = cfg.num_numeric,
        cat_vocab_sizes = cat_vocab_sizes,
        n_targets       = len(cfg.targets),
        cat_embed_dim   = cfg.cat_embed_dim,
        hidden_dim      = cfg.gat_hidden_dim,
        gru_hidden_dim  = cfg.gru_hidden_dim,
        heads           = cfg.gat_heads,
        n_layers        = cfg.gat_layers,
        dropout         = cfg.dropout,
    ).to(DEVICE)
    return model


# ──────────────────────────────────────────────────────────────────────────────
# Metrics
# ──────────────────────────────────────────────────────────────────────────────
def compute_metrics(preds: np.ndarray, targets: np.ndarray, cfg: Config) -> Dict[str, float]:
    """
    For each target: R², RMSE, MAE.

    Parameters
    ----------
    preds   : [M, n_targets]  – predicted values
    targets : [M, n_targets]  – ground-truth values
    """
    out: Dict[str, float] = {}
    for i, name in enumerate(cfg.targets):
        y    = targets[:, i]
        yhat = preds[:, i]
        err  = yhat - y

        ss_res = float(np.sum(err ** 2))
        ss_tot = float(np.sum((y - y.mean()) ** 2))
        r2     = (1.0 - ss_res / ss_tot) if ss_tot > 1e-3 else float("nan")
        rmse   = float(np.sqrt(np.mean(err ** 2)))
        mae    = float(np.mean(np.abs(err)))

        out[f"{name}_R2"]   = r2
        out[f"{name}_RMSE"] = rmse
        out[f"{name}_MAE"]  = mae
    return out


def print_metrics(metrics: Dict[str, float], cfg: Config, title: str = "") -> None:
    lines = [f"── {title}"] if title else []
    lines.append(f"{'target':12s}  {'R²':>7}  {'RMSE':>8}  {'MAE':>8}")
    lines.append(f"{'─'*12}  {'─'*7}  {'─'*8}  {'─'*8}")
    for t in cfg.targets:
        lines.append(
            f"{t:12s}  "
            f"{metrics.get(f'{t}_R2',   float('nan')):+7.4f}  "
            f"{metrics.get(f'{t}_RMSE', float('nan')):8.4f}  "
            f"{metrics.get(f'{t}_MAE',  float('nan')):8.4f}"
        )
    logger.info("\n    ".join(lines))


def _log_epoch(
    csv_path:     Path,
    cfg:          Config,
    label:        str,
    epoch:        int,
    train_loss:   float,
    train_metrics: Dict[str, float],
    val_metrics:  Dict[str, float],
    test_metrics: Dict[str, float] | None = None,
    run_id:       str = "",
) -> None:
    """Append one row to the metrics CSV (creates file + header on first call)."""
    hparams = {
        "knn_k":              cfg.knn_k,
        "cat_embed_dim":      cfg.cat_embed_dim,
        "gat_hidden_dim":     cfg.gat_hidden_dim,
        "gat_heads":          cfg.gat_heads,
        "gat_layers":         cfg.gat_layers,
        "dropout":            cfg.dropout,
        "n_time_features":    cfg.n_time_features,
        "lag_steps":          str(cfg.lag_steps),
        "gru_hidden_dim":     cfg.gru_hidden_dim,
        "gru_window":         cfg.gru_window,
        "batch_size":         cfg.batch_size,
        "max_edges_per_step": cfg.max_edges_per_step,
    }
    row = {
        "logged_at":  datetime.utcnow().strftime("%Y-%m-%dT%H:%M:%S"),
        "run_id":     run_id,
        "phase":      label,
        "epoch":      epoch,
        "train_loss": round(train_loss, 6),
          **{f"train_{k}": (round(v, 6) if isinstance(v, float) else v)
              for k, v in train_metrics.items()},
        **{k: (round(v, 6) if isinstance(v, float) else v) for k, v in val_metrics.items()},
        **{f"test_{k}": (round(v, 6) if isinstance(v, float) else v)
           for k, v in (test_metrics or {}).items()},
        **hparams,
    }
    append_csv_row(csv_path, row)


# ──────────────────────────────────────────────────────────────────────────────
# Evaluation
# ──────────────────────────────────────────────────────────────────────────────
@torch.no_grad()
def evaluate(
    model:     GNNModel,
    city_data: Dict[str, dict],
    cfg:       Config,
    split:     str = "val",
) -> Dict[str, float]:
    """Run inference on all timestamps in *split* across all provided cities."""
    model.eval()
    use_amp      = DEVICE.type == "cuda"
    all_preds:   List[np.ndarray] = []
    all_targets: List[np.ndarray] = []

    for city, data in city_data.items():
        mask  = data[f"{split}_mask"]
        ei    = data["edge_index"].to(DEVICE)
        N     = data["X_num"].shape[1]
        F_num = data["X_num"].shape[2]
        F_cat = data["X_cat"].shape[2]
        E     = ei.shape[1]
        # No backward pass → safe to use 4× more edges than during training
        max_b  = max(1, (cfg.max_edges_per_step * 4) // max(E, 1))
        eval_b = min(cfg.batch_size * 4, max_b)
        ts_arr = np.where(mask)[0]

        for i in range(0, len(ts_arr), eval_b):
            batch_ts = ts_arr[i:i + eval_b]
            B = len(batch_ts)
            xn_list, xc_list = [], []
            for t in batch_ts:
                t0   = max(0, t - cfg.gru_window + 1)
                xn_w = data["X_num"][t0:t + 1]
                xc_w = data["X_cat"][t0:t + 1]
                if xn_w.shape[0] < cfg.gru_window:
                    pad  = cfg.gru_window - xn_w.shape[0]
                    xn_w = np.concatenate([np.zeros((pad, N, F_num), dtype=np.float32), xn_w], axis=0)
                    xc_w = np.concatenate([np.zeros((pad, N, F_cat), dtype=np.int64),   xc_w], axis=0)
                xn_list.append(xn_w)
                xc_list.append(xc_w)

            xn   = torch.from_numpy(np.concatenate(xn_list, axis=1)).to(DEVICE, non_blocking=True)
            xc   = torch.from_numpy(np.concatenate(xc_list, axis=1)).to(DEVICE, non_blocking=True)
            ei_b = torch.cat([ei + b * N for b in range(B)], dim=1)

            with torch.amp.autocast(device_type=DEVICE.type, enabled=use_amp):
                pred = model(xn, xc, ei_b)   # [B*N, n_targets]

            pred_np = pred.cpu().numpy().reshape(B, N, len(cfg.targets))
            for b_idx, t in enumerate(batch_ts):
                all_preds.append(pred_np[b_idx])
                all_targets.append(data["Y"][t])

    if not all_preds:
        return {}
    return compute_metrics(np.concatenate(all_preds), np.concatenate(all_targets), cfg)


# ──────────────────────────────────────────────────────────────────────────────
# Training
# ──────────────────────────────────────────────────────────────────────────────
def train_one_epoch(
    model:     GNNModel,
    optimizer: torch.optim.Optimizer,
    scaler:    torch.amp.GradScaler,
    city_data: Dict[str, dict],
    cfg:       Config,
    epoch:     int = 0,
    n_epochs:  int = 0,
) -> float:
    """One full pass over all training timestamps.

    Samples from the same city are concatenated into a single disconnected
    graph (node-offset trick) for true GPU batching. The per-city batch size
    is capped adaptively: if a city's edge count E is large, the batch is
    reduced so that B×E stays below cfg.max_edges_per_step, preventing OOM
    while still maximising GPU utilisation for smaller cities.
    """
    model.train()
    use_amp = DEVICE.type == "cuda"

    # Build same-city mini-batches with adaptive size
    batches: List[Tuple[str, List[int]]] = []
    for city, data in city_data.items():
        E      = data["edge_index"].shape[1]
        max_b  = max(1, cfg.max_edges_per_step // max(E, 1))
        b_size = min(cfg.batch_size, max_b)
        ts_arr = np.where(data["train_mask"])[0].copy()
        np.random.shuffle(ts_arr)
        for i in range(0, len(ts_arr), b_size):
            batches.append((city, ts_arr[i:i + b_size].tolist()))
    np.random.shuffle(batches)

    BAR_WIDTH  = 28
    n_total    = max(len(batches), 1)
    total_loss = 0.0
    t_start    = time.time()

    for step, (city, ts_batch) in enumerate(batches, 1):
        data  = city_data[city]
        N     = data["X_num"].shape[1]
        F_num = data["X_num"].shape[2]
        F_cat = data["X_cat"].shape[2]
        B     = len(ts_batch)

        xn_list, xc_list, y_list = [], [], []
        for t in ts_batch:
            t0   = max(0, t - cfg.gru_window + 1)
            xn_w = data["X_num"][t0:t + 1]
            xc_w = data["X_cat"][t0:t + 1]
            if xn_w.shape[0] < cfg.gru_window:
                pad  = cfg.gru_window - xn_w.shape[0]
                xn_w = np.concatenate([np.zeros((pad, N, F_num), dtype=np.float32), xn_w], axis=0)
                xc_w = np.concatenate([np.zeros((pad, N, F_cat), dtype=np.int64),   xc_w], axis=0)
            xn_list.append(xn_w)
            xc_list.append(xc_w)
            y_list.append(data["Y"][t])

        # Concatenate along node axis → [W, B*N, F]; graphs are disconnected
        xn = torch.from_numpy(np.concatenate(xn_list, axis=1)).to(DEVICE, non_blocking=True)
        xc = torch.from_numpy(np.concatenate(xc_list, axis=1)).to(DEVICE, non_blocking=True)
        y  = torch.from_numpy(np.concatenate(y_list,  axis=0)).to(DEVICE, non_blocking=True)

        # Tile edge_index with per-sample node offsets so graphs stay disconnected
        ei_base = data["edge_index"]
        ei = torch.cat([ei_base + b * N for b in range(B)], dim=1).to(DEVICE)

        with torch.amp.autocast(device_type=DEVICE.type, enabled=use_amp):
            pred = model(xn, xc, ei)
            loss = F.mse_loss(pred, y)

        optimizer.zero_grad()
        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        scaler.step(optimizer)
        scaler.update()

        total_loss += loss.item()

        elapsed  = time.time() - t_start
        eta      = elapsed / step * (n_total - step)
        filled   = int(BAR_WIDTH * step / n_total)
        bar      = "█" * filled + "░" * (BAR_WIDTH - filled)
        avg_loss = total_loss / step
        print(
            f"\r  Epoch {epoch:3d}/{n_epochs}  [{bar}]  "
            f"{step:5d}/{n_total}  "
            f"loss={avg_loss:.4f}  "
            f"ETA {int(eta // 60):02d}:{int(eta % 60):02d}",
            end="", flush=True,
        )

    elapsed  = time.time() - t_start
    avg_loss = total_loss / n_total
    bar      = "█" * BAR_WIDTH
    print(
        f"\r  Epoch {epoch:3d}/{n_epochs}  [{bar}]  "
        f"{n_total:5d}/{n_total}  "
        f"loss={avg_loss:.4f}  "
        f"{elapsed:.1f}s          ",
        flush=True,
    )

    return avg_loss


def run_training(
    model:        GNNModel,
    city_data:    Dict[str, dict],
    cfg:          Config,
    n_epochs:     int,
    lr:           float,
    freeze_gat:   bool        = False,
    freeze_gat_except_last: bool = False,
    freeze_gru:   bool        = False,
    label:        str         = "Training",
    ckpt_path:    Path | None = None,
    run_id:       str         = "",
    csv_path:     Path | None = None,
    snapshot_dir: Path | None = None,
) -> Dict[str, float]:
    """
    Train the model for *n_epochs* on *city_data*.

    When freeze_gat=True the GATLayer parameters are frozen; when
    freeze_gru=True the GRU parameters are frozen too. If
    freeze_gat_except_last=True, all GAT layers are frozen except the
    final GAT layer. This enables partial-unfreezing transfer experiments.

    If ckpt_path is provided, a checkpoint (model + optimizer + scheduler +
    scaler state and last completed epoch) is saved after every epoch. On
    the next run the checkpoint is automatically detected and training
    resumes from epoch start_epoch+1. The checkpoint is deleted once all
    epochs finish.

    If snapshot_dir is provided, a standalone model-weights-only snapshot is
    exported after every epoch as "{label}_epoch{NNN}.pt". Unlike
    ckpt_path, these files are never deleted or overwritten.

    Returns the final test-split metrics.
    """
    if freeze_gat and freeze_gat_except_last:
        raise ValueError("freeze_gat and freeze_gat_except_last cannot both be True")

    for p in model.parameters():
        p.requires_grad_(True)
    if freeze_gat:
        for p in model.gat_layers.parameters():
            p.requires_grad_(False)
    if freeze_gat_except_last:
        for p in model.gat_layers.parameters():
            p.requires_grad_(False)
        if len(model.gat_layers) > 0:
            for p in model.gat_layers[-1].parameters():
                p.requires_grad_(True)
    if freeze_gru:
        for p in model.gru.parameters():
            p.requires_grad_(False)

    trainable = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.Adam(trainable, lr=lr)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=n_epochs, eta_min=lr * 0.01
    )
    scaler = torch.amp.GradScaler(device=DEVICE.type, enabled=DEVICE.type == "cuda")

    # ── Resume from checkpoint if available ──────────────────────────────────
    start_epoch = 1
    if ckpt_path is not None and ckpt_path.exists():
        ckpt = torch.load(ckpt_path, map_location=DEVICE, weights_only=False)
        model.load_state_dict(ckpt["model"])
        optimizer.load_state_dict(ckpt["optimizer"])
        scheduler.load_state_dict(ckpt["scheduler"])
        scaler.load_state_dict(ckpt["scaler"])
        start_epoch = ckpt["epoch"] + 1
        logger.info("Resumed from %s (epoch %d/%d done)", ckpt_path.name, ckpt["epoch"], n_epochs)

    logger.info(
        "%s | epochs=%d lr=%s freeze_gat=%s freeze_gat_except_last=%s freeze_gru=%s",
        label, n_epochs, lr, freeze_gat, freeze_gat_except_last, freeze_gru,
    )

    for epoch in range(start_epoch, n_epochs + 1):
        train_loss = train_one_epoch(model, optimizer, scaler, city_data, cfg, epoch, n_epochs)
        scheduler.step()

        # ── Save per-epoch checkpoint ─────────────────────────────────────
        if ckpt_path is not None:
            ckpt_path.parent.mkdir(parents=True, exist_ok=True)
            torch.save({
                "epoch":     epoch,
                "model":     model.state_dict(),
                "optimizer": optimizer.state_dict(),
                "scheduler": scheduler.state_dict(),
                "scaler":    scaler.state_dict(),
            }, ckpt_path)

        # ── Export a standalone, never-overwritten snapshot for this epoch ──
        if snapshot_dir is not None:
            snapshot_dir.mkdir(parents=True, exist_ok=True)
            safe_label = label.lower().replace(" ", "_")
            snapshot_path = snapshot_dir / f"{safe_label}_epoch{epoch:03d}.pt"
            torch.save(model.state_dict(), snapshot_path)

        # ── Train/val/test metrics every epoch (for CSV logging + live feedback) ──
        train_m = evaluate(model, city_data, cfg, split="train")
        val_m   = evaluate(model, city_data, cfg, split="val")
        test_m  = evaluate(model, city_data, cfg, split="test")
        if csv_path is not None:
            _log_epoch(csv_path, cfg, label, epoch, train_loss, train_m, val_m, test_m, run_id=run_id)
        if epoch == 1 or epoch % 10 == 0:
            print_metrics(train_m, cfg, title=f"Train (epoch {epoch})")
            print_metrics(val_m,  cfg, title=f"Val (epoch {epoch})")
            print_metrics(test_m, cfg, title=f"Test (epoch {epoch})")

    # Final train/val/test metrics after all epochs
    train_m = evaluate(model, city_data, cfg, split="train")
    val_m   = evaluate(model, city_data, cfg, split="val")
    test_m  = evaluate(model, city_data, cfg, split="test")
    print_metrics(train_m, cfg, title=f"{label} — final train")
    print_metrics(val_m,  cfg, title=f"{label} — final val")
    print_metrics(test_m, cfg, title=f"{label} — final test")

    # Checkpoint is no longer needed – the final .pt file takes over
    if ckpt_path is not None and ckpt_path.exists():
        ckpt_path.unlink()

    return test_m
