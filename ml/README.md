# Model-update encoding benchmarks

These scripts measure encoded incremental model-update sizes for the study
*Peer-Assisted Dissemination of Incremental Model Updates over Constrained IoT
Networks*. They evaluate Weight Binning, Random Mask, and Stateless Pruning at
nominal update budgets of **1%, 5%, and 10%**.

## Quantized models

Download the model checkpoints and corresponding selection-index CSV files from
**[Zenodo: quantized model archives](https://zenodo.org/records/24754771)**.

The required downloads are:

- `baseline_model_v0.pth`: the common version-0 baseline.
- `binning.zip`: Weight Binning checkpoints and index files.
- `random_mask.zip`: Random Mask checkpoints and index files.
- `stateless.zip`: Stateless Pruning checkpoints and index files.

Extract the archives into the parent directory of `scripts/`, preserving their
directory structure and filenames:

```text
<data-root>/
├── baseline_model_v0.pth
├── binning/
│   ├── frac_0p01/
│   ├── frac_0p05/
│   └── frac_0p10/
├── random_mask/
├── stateless/
└── scripts/
    ├── benchmark_runner.py
    ├── generate_global_index_map.py
    ├── requirements.txt
    └── README.md
```

Each updated `.pth` file must retain its matching
`<model_stem>_changed_indices.csv` or `<model_stem>_changes.csv`. CSV row order
defines the encoding positions and must be preserved. The scripts read extracted
files rather than ZIP archives.

## Setup

Use Python 3.10 or later. Run the following commands from `<data-root>`:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r scripts/requirements.txt
```

## Run the benchmark

```bash
python scripts/benchmark_runner.py --workers 1
```

The runner discovers the supported model/index pairs, compares each checkpoint
against `baseline_model_v0.pth`, generates missing per-model
`_global_index_map.pkl` files, and evaluates **Bitmap**, **Split-Chunking**, and
**Tuple Pair** encoding. Other update budgets are skipped.

Results are written to `scripts/benchmark_results.csv`, with three rows per
checkpoint, one for each encoding. Useful options include:

```bash
# Process only Weight Binning.
python scripts/benchmark_runner.py --workers 1 --root binning

# Check a single checkpoint before running the full collection.
python scripts/benchmark_runner.py --workers 1 --limit 1 --output scripts/benchmark_sample.csv

# Regenerate cached maps and write results to a chosen file.
python scripts/benchmark_runner.py --workers 1 --overwrite-maps --output scripts/benchmark_results.csv
```

`benchmark_runner.py` imports `generate_global_index_map.py`, so keep both files
in the same directory. The helper can also be run independently:

```bash
python scripts/generate_global_index_map.py \
  --baseline baseline_model_v0.pth \
  --model binning/frac_0p01/run_000_seed_20000/binning_step_01_seed_20000.pth
```

## Measurement conventions

- All checkpoints are compared with version 0, including checkpoints for later
  update steps.
- Quantized INT8 values are compared by their raw integer codes. FP32 values are
  considered unchanged using relative tolerance `1e-5` and absolute tolerance
  `1e-7` (`math.isclose`).
- Bitmap coverage is the number of rows in the corresponding selection CSV,
  rather than a nominal fraction of the full model's parameter count. Its size
  is `ceil(N_sel / 8) + m8 + 4*m32` bytes, where `m8` and `m32` count changed
  INT8 and FP32 values, respectively.
- Only positions listed in the selection CSV are included. Unlisted BatchNorm
  state, quantization metadata, and the shared position mapping are outside the
  measured payload. Payload-size reproduction does not establish full-model
  equivalence after applying a partial update.
- The CSV contains individual checkpoint results. To obtain configuration-level
  statistics, group by `dataset`, `fraction`, and `selected_encoding`, and
  calculate the mean and sample standard deviation (`ddof=1`).

Key output columns are:

| Column | Meaning |
| --- | --- |
| `changed_weights_pct` | Nominal selection budget: 1, 5, or 10 percent. |
| `csv_rows` | Actual selected-position count (`N_sel`). |
| `confirmed_changed_weights` | Changed-value count (`m8 + m32`). |
| `total_payload_size_B` | Encoded update size in **bytes**. |
| `weights_size_b` | Changed-value stream size in **bits**. |
| `position_encoding_size_b` | Position and encoding-header size in **bits**. |
| `packet_count` | `ceil(total_payload_size_B / 51)`, assuming 51 payload bytes per packet. |
