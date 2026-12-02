#!/usr/bin/env python3
"""
Generate a per-model global index map next to a .pth/.csv pair.

Main flow: for each model/CSV pair, it loads baseline and updated weights,
iterates through CSV rows, checks whether each listed weight changed, then
writes one global-index-map entry per confirmed changed weight.

Naming convention:
  <model_stem>.pth
  <model_stem>_changed_indices.csv or <model_stem>_changes.csv
  <model_stem>_global_index_map.pkl

Usage:
  python scripts/generate_global_index_map.py \
    --baseline baseline_model_v0.pth \
    --model binning/frac_0p01/run_000_seed_20000/binning_step_01_seed_20000.pth
"""

from __future__ import annotations

import argparse
import ast
import csv
import math
import pickle
from pathlib import Path

import torch


BASELINE_NAME = "baseline_model_v0.pth"
CSV_SUFFIXES = ("_changed_indices.csv", "_changes.csv")


def load_state_dict(model_path: Path) -> dict:
    obj = torch.load(model_path, map_location="cpu", weights_only=False)
    if isinstance(obj, dict):
        return obj
    if hasattr(obj, "state_dict"):
        return obj.state_dict()
    raise TypeError(f"Unsupported model format: {model_path}")


def get_tensor(state_dict: dict, name: str):
    if name in state_dict:
        return state_dict[name]
    if name.endswith(".weight"):
        packed_key = name.replace(".weight", "._packed_params._packed_params")
        if packed_key in state_dict and isinstance(state_dict[packed_key], tuple):
            return state_dict[packed_key][0]
    if name.endswith(".bias"):
        packed_key = name.replace(".bias", "._packed_params._packed_params")
        if packed_key in state_dict and isinstance(state_dict[packed_key], tuple):
            return state_dict[packed_key][1]
    raise KeyError(f"Tensor '{name}' not found")


def tensor_view(state_dict: dict, cache: dict[str, torch.Tensor], name: str) -> torch.Tensor:
    if name not in cache:
        tensor = get_tensor(state_dict, name)
        cache[name] = tensor.int_repr() if tensor.is_quantized else tensor
    return cache[name]


def scalar_from_index(cache: dict[str, torch.Tensor], name: str, idx: int | tuple[int, ...]):
    tensor = cache[name]
    if isinstance(idx, int):
        return tensor.flatten()[idx].item()
    return tensor[idx].item()


def values_differ(initial_value, updated_value) -> bool:
    if isinstance(initial_value, float) or isinstance(updated_value, float):
        return not math.isclose(
            float(initial_value),
            float(updated_value),
            rel_tol=1e-5,
            abs_tol=1e-7,
        )
    return initial_value != updated_value


def parse_tensor_index(raw_value: str) -> tuple[int, ...]:
    parsed = ast.literal_eval(str(raw_value).strip())
    if isinstance(parsed, int):
        return (parsed,)
    return tuple(int(part) for part in parsed)


def row_index(row: dict[str, str]) -> tuple[int | tuple[int, ...], int | None, tuple[int, ...] | None]:
    flat_index = row.get("flat_index")
    tensor_index = row.get("tensor_index")

    if flat_index not in (None, ""):
        flat_value = int(flat_index)
        parsed_tensor_index = None
        if tensor_index not in (None, ""):
            parsed_tensor_index = parse_tensor_index(tensor_index)
        return flat_value, flat_value, parsed_tensor_index

    if tensor_index not in (None, ""):
        parsed_tensor_index = parse_tensor_index(tensor_index)
        return parsed_tensor_index, None, parsed_tensor_index

    raise ValueError("CSV row must include 'flat_index' or 'tensor_index'")


def find_matching_csv_for_model(model_path: Path) -> Path:
    candidates = [model_path.with_name(f"{model_path.stem}{suffix}") for suffix in CSV_SUFFIXES]
    existing = [path for path in candidates if path.is_file()]
    if len(existing) == 1:
        return existing[0]
    if len(existing) > 1:
        raise ValueError(
            f"Multiple matching CSV files for {model_path}: "
            + ", ".join(str(path) for path in existing)
        )
    raise FileNotFoundError(f"No matching CSV file found for {model_path}")


def default_output_path_for_model(model_path: Path) -> Path:
    return model_path.with_name(f"{model_path.stem}_global_index_map.pkl")


def build_global_map(
    baseline_path: Path,
    model_path: Path,
    csv_path: Path,
) -> tuple[list[dict], dict[str, int]]:
    baseline_sd = load_state_dict(baseline_path)
    updated_sd = load_state_dict(model_path)
    baseline_cache: dict[str, torch.Tensor] = {}
    updated_cache: dict[str, torch.Tensor] = {}
    global_map: list[dict] = []
    stats = {
        "csv_rows": 0,
        "changed_rows": 0,
        "unchanged_rows": 0,
    }

    with open(csv_path, newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        fieldnames = reader.fieldnames or []
        if "tensor" not in fieldnames:
            raise ValueError(f"CSV must contain a 'tensor' column: {csv_path}")
        if "flat_index" not in fieldnames and "tensor_index" not in fieldnames:
            raise ValueError(
                f"CSV must contain 'flat_index' or 'tensor_index': {csv_path}"
            )

        for row in reader:
            stats["csv_rows"] += 1
            tensor_name = row["tensor"].strip()
            idx, flat_index, tensor_index = row_index(row)

            tensor_view(baseline_sd, baseline_cache, tensor_name)
            tensor_view(updated_sd, updated_cache, tensor_name)
            initial_value = scalar_from_index(baseline_cache, tensor_name, idx)
            updated_value = scalar_from_index(updated_cache, tensor_name, idx)

            if not values_differ(initial_value, updated_value):
                stats["unchanged_rows"] += 1
                continue

            entry = {
                "global_id": len(global_map),
                "tensor": tensor_name,
                "idx": flat_index if flat_index is not None else idx,
            }
            if flat_index is not None:
                entry["flat_index"] = flat_index
            if tensor_index is not None:
                entry["tensor_index"] = tensor_index

            global_map.append(entry)
            stats["changed_rows"] += 1

    return global_map, stats


def write_global_map(output_path: Path, global_map: list[dict]) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "wb") as handle:
        pickle.dump(global_map, handle)


def load_global_map(map_path: Path) -> list[dict]:
    with open(map_path, "rb") as handle:
        loaded = pickle.load(handle)
    if not isinstance(loaded, list):
        raise TypeError(f"Global index map must be a list: {map_path}")
    return loaded


def ensure_global_index_map(
    baseline_path: Path,
    model_path: Path,
    csv_path: Path | None = None,
    output_path: Path | None = None,
    overwrite: bool = False,
) -> tuple[Path, dict[str, int]]:
    csv_path = csv_path or find_matching_csv_for_model(model_path)
    output_path = output_path or default_output_path_for_model(model_path)

    if output_path.exists() and not overwrite:
        existing = load_global_map(output_path)
        return output_path, {
            "csv_rows": len(existing),
            "changed_rows": len(existing),
            "unchanged_rows": 0,
        }

    global_map, stats = build_global_map(baseline_path, model_path, csv_path)
    write_global_map(output_path, global_map)
    return output_path, stats


def parse_args() -> argparse.Namespace:
    script_dir = Path(__file__).resolve().parent
    repo_root = script_dir.parent
    parser = argparse.ArgumentParser(
        description="Generate a per-model global index map next to a .pth/.csv pair."
    )
    parser.add_argument(
        "--baseline",
        type=Path,
        default=repo_root / BASELINE_NAME,
        help=f"Baseline model path. Defaults to {BASELINE_NAME} in the repo root.",
    )
    parser.add_argument("--model", type=Path, required=True, help="Path to the updated .pth file.")
    parser.add_argument(
        "--csv",
        type=Path,
        help="Optional path to the matching CSV. If omitted, infer it from the model name.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        help="Optional output .pkl path. Defaults to <model_stem>_global_index_map.pkl.",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Overwrite an existing global index map.",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    baseline_path = args.baseline.resolve()
    model_path = args.model.resolve()
    csv_path = args.csv.resolve() if args.csv else None
    output_path = args.output.resolve() if args.output else None

    if not baseline_path.is_file():
        raise SystemExit(f"Baseline model not found: {baseline_path}")
    if not model_path.is_file():
        raise SystemExit(f"Updated model not found: {model_path}")

    map_path, stats = ensure_global_index_map(
        baseline_path=baseline_path,
        model_path=model_path,
        csv_path=csv_path,
        output_path=output_path,
        overwrite=args.overwrite,
    )
    print(
        f"Wrote {stats['changed_rows']} entries from {stats['csv_rows']} CSV rows "
        f"(skipped {stats['unchanged_rows']} unchanged rows) to {map_path}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
