# Availability Forecasting
![Pipeline diagram](docs/pipeline.png)
This project predicts per-station availability (for bikes or other vehicles) across cities using a spatial–temporal graph neural network. Each station is modeled as a graph node with numeric and categorical attributes plus a short history of past availability. For each city we build a station graph (K‑nearest neighbours by geolocation), compute time encodings and lagged features, and cache a per-city dataset used by the model.

![Architecture diagram](docs/architecture.png)
A multi-head GAT encodes spatial interactions between stations, and a GRU encodes each node's recent temporal window; the two representations are fused and mapped to one or more target predictions (e.g. `n_vehicles`). A single foundation model is pretrained across multiple cities and can then be adapted to new cities via transfer learning (fine-tuning variants) or used in a zero-shot setting.

## Configuration (`.env.yaml`)

All settings for the pipeline live in a single `.env.yaml` file at the repo root (see [example.env.yaml](example.env.yaml) as a starting template). It is organized into five sections: `paths`, `hyperparameters`, `features`, `cities`, and `transfer`.

### `paths`

| Parameter | Example value | Explanation |
|---|---|---|
| `paths.data_dir` | `filtered/joined` | Root folder containing the raw per-city Parquet files (`<data_dir>/<city>/*.parquet`). |
| `paths.dataset_cache_dir` | `dataset_cache` | Folder where `prepare_dataset.py` writes the cached per-city `.npz` files and `vocab.json`. |
| `paths.models_dir` | `models` | Folder where trained/fine-tuned model weights are saved. |
| `paths.checkpoint_dir` | `models/checkpoints` | Folder for resumable per-epoch training checkpoints and snapshots. |
| `paths.foundation_model` | `models/foundation_model.pt` | Path of the pretrained model produced by `train.py` and consumed by the transfer stages. |
| `paths.pretrain_metrics_csv` | `results/training_metrics.csv` | CSV log of per-epoch pretraining metrics. |
| `paths.finetune_metrics_csv` | `results/finetune_metrics.csv` | CSV log of per-epoch fine-tuning metrics. |
| `paths.zeroshot_metrics_csv` | `results/zeroshot_metrics.csv` | CSV log of zero-shot evaluation results. |

### `hyperparameters`

| Parameter | Example value | Explanation |
|---|---|---|
| `hyperparameters.knn_k` | `1` | Number of nearest neighbours each station connects to when building the per-city K-NN graph (bidirectional). |
| `hyperparameters.cat_embed_dim` | `8` | Embedding dimension used for each categorical feature. |
| `hyperparameters.gat_hidden_dim` | `64` | Hidden feature dimension used throughout the GAT layers. |
| `hyperparameters.gat_heads` | `4` | Number of attention heads per GAT layer. |
| `hyperparameters.gat_layers` | `3` | Number of stacked GAT layers. |
| `hyperparameters.dropout` | `0.15` | Dropout rate applied in the GAT layers and attention weights. |
| `hyperparameters.n_time_features` | `6` | Number of sin/cos time-of-day/week/year encodings appended to the numeric features. |
| `hyperparameters.lag_steps` | `[12, 24, 168]` | Timestep lags (e.g. same hour yesterday/last week) used to build lagged-availability features. |
| `hyperparameters.gru_hidden_dim` | `64` | Hidden size of the GRU that encodes the temporal window per node. |
| `hyperparameters.gru_window` | `12` | Number of past timesteps (inclusive of the current one) fed into the GRU. |
| `hyperparameters.batch_size` | `24` | Maximum number of timestamps per gradient step. |
| `hyperparameters.max_edges_per_step` | `4000000` | Caps batch-size × edge-count per step; batches are auto-reduced for dense city graphs to avoid OOM. |
| `hyperparameters.pretrain_epochs` | `50` | Number of epochs used during pretraining. |
| `hyperparameters.finetune_epochs` | `30` | Number of epochs used during per-city fine-tuning. |
| `hyperparameters.lr_pretrain` | `0.001` | Learning rate used during pretraining. |
| `hyperparameters.lr_finetune` | `0.0005` | Learning rate used during fine-tuning. |

### `features`

| Parameter | Example value | Explanation |
|---|---|---|
| `features.numeric_features` | `["latitude", "longitude", ...]` | List of numeric parquet columns used as model input (cast to float32). |
| `features.categorical_features` | `["landuse_classification", "country_name", "federal_state_name"]` | List of categorical parquet columns, each embedded via its own embedding table. |
| `features.targets` | `["n_vehicles"]` | List of target column(s) the model predicts (bike availability). |

### `cities`

| Parameter | Example value | Explanation |
|---|---|---|
| `cities.pretrain_cities` | `["city_one", "city_two"]` | Cities used to pretrain the foundation model. |
| `cities.finetune_cities` | `["city_three"]` | Cities used for the per-city fine-tuning transfer stage. |
| `cities.zeroshot_cities` | `["city_three"]` | Cities used for zero-shot evaluation of the foundation model (no adaptation). |

### `transfer`

| Parameter | Example value | Explanation |
|---|---|---|
| `transfer.strategies` | `["finetune", "zeroshot"]` | Transfer strategies run (in order) by `python main.py transfer`. Available: `finetune`, `finetune-unfreeze-gru`, `finetune-unfreeze-last-gat`, `finetune-unfreeze-both`, `zeroshot`. |

## Pipeline

All stages read their settings from `.env.yaml` — there are no command-line
parameters to pass, just run the subcommands in order:

```bash
python main.py data       # build the dataset cache from raw Parquet
python main.py train      # pretrain the foundation model
python main.py transfer   # run the transfer strategies from transfer.strategies
```

### 1. Dataset creation (`python main.py data`)

Runs [src/prepare_dataset.py](src/prepare_dataset.py). This is the only stage
that touches raw Parquet data; every later stage reads exclusively from the
cache it produces.

**Input requirements:**

- Raw per-city Parquet files under `<paths.data_dir>/<city>/*.parquet` for
  every city listed in `cities.pretrain_cities`, `cities.finetune_cities` and
  `cities.zeroshot_cities` (a city can appear in more than one group).
- Each Parquet file must contain a `timestamp` column, a `station_id` column,
  and all columns listed under `features.numeric_features`,
  `features.categorical_features` and `features.targets`.

**What it does, in order:**

1. Scans every referenced city and builds a shared string→int vocabulary for
   each categorical feature (`vocab.json`).
2. For each city group (pretrain, fine-tune, zero-shot) it loads the Parquet
   rows via DuckDB, builds a K-nearest-neighbour graph between stations
   (`hyperparameters.knn_k`), computes sin/cos time-of-day/week/year features
   and the lagged-availability features (`hyperparameters.lag_steps`), and
   splits each city's timeline into a fixed 60/20/20 train/val/test split.
3. Writes one compressed `.npz` per city plus `vocab.json` to
   `paths.dataset_cache_dir`.

**Output:** `<paths.dataset_cache_dir>/<city>.npz` (one per city) and
`<paths.dataset_cache_dir>/vocab.json`. Re-run this step whenever the raw
data, `cities`, `features`, `hyperparameters.knn_k`, `hyperparameters.lag_steps`
or `hyperparameters.n_time_features` change.

### 2. Pretraining (`python main.py train`)

Runs [src/train.py](src/train.py). Requires the dataset cache from step 1
(fails fast with an error if `dataset_cache/vocab.json` is missing).

**What it does:**

- Loads the cached tensors for `cities.pretrain_cities` only.
- Builds the GAT+GRU model from the `hyperparameters` section.
- Trains for `hyperparameters.pretrain_epochs` epochs at
  `hyperparameters.lr_pretrain`, logging per-epoch train/val/test metrics
  (R², RMSE, MAE) to `paths.pretrain_metrics_csv`.
- Saves resumable checkpoints under `paths.checkpoint_dir` after every epoch
  (if the run is interrupted, re-running `python main.py train` picks up
  where it left off).

**Output:** the foundation model weights at `paths.foundation_model`
(`models/foundation_model.pt` by default). This is the file every transfer
strategy in step 3 and the `predict` command's `--model foundation` load.

### 3. Transfer learning (`python main.py transfer`)

Runs [src/transfer.py](src/transfer.py), executing every strategy listed
under `transfer.strategies` (see the table above) in order. Requires
`paths.foundation_model` to already exist (run step 2 first).

Fine-tune strategies iterate over `cities.finetune_cities`, save per-city
weights to `models/` (e.g. `finetuned_<city>.pt`), and log per-epoch metrics
to a per-strategy CSV derived from `paths.finetune_metrics_csv`. Cities whose
fine-tuned weights already exist are skipped, so it's safe to re-run after
adding a new city. The `zeroshot` strategy evaluates
`cities.zeroshot_cities` on their test split and appends results to
`paths.zeroshot_metrics_csv`.


## Single-City Prediction Export

Runs [src/predict.py](src/predict.py). Requires the dataset cache from step 1
and the requested model weights to already exist. Unlike `data`/`train`/
`transfer`, this stage still takes its parameters as CLI flags since it's a
one-off, per-city/per-model export rather than a full pipeline stage.

Run one city with one model and export row-level features + predictions as Parquet:

```bash
python main.py predict --city aachen --model foundation --split test
python main.py predict --city altdorf --model finetuned --split all
python main.py predict --city aachen --model models/custom_model.pt --output results/aachen_predictions.parquet
```

Arguments:

- `--city <name>` city to predict — must have a cached `.npz` in `dataset_cache_dir` (built by step 1).
- `--model <foundation|finetuned|path.pt>` model source:
  - `foundation` loads `paths.foundation_model` (the pretrained model from step 2).
  - `finetuned` loads `models/finetuned_<city>.pt`, i.e. the plain `finetune` transfer strategy's output for `--city` (from step 3). Use an explicit path for the other transfer strategies' weights, e.g. `models/finetuned_unfreeze_gru_<city>.pt`.
  - any other value is treated as a `.pt` path (absolute or relative to the current directory).
- `--split <all|train|val|test>` timestamps to evaluate/export (default: `all`).
- `--output <path>` optional parquet destination.

If `--output` is omitted, output defaults to:

`models/predictions_<city>_<model>_<split>.parquet`

The parquet contains, per timestamp and node:

- metadata: city, timestamp, split, node_idx
- input features: all numeric model inputs (including temporal sin/cos + lag features)
- categorical inputs as encoded ids (`<feature>_id`)
- target/prediction/error columns (`<target>_true`, `<target>_pred`, `<target>_error`)

Metrics (R², RMSE, MAE) are printed to stdout for the selected split.
