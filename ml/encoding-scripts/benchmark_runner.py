#!/usr/bin/env python3
"""
Combined benchmark script for the current repository layout.

What it does:
  - discovers .pth/.csv pairs at 1%, 5%, and 10% under binning/, random_mask/, and stateless/
  - uses baseline_model_v0.pth from the repo root as the baseline
  - auto-generates a same-directory per-model global index map if it is missing
  - benchmarks three encodings in one pass:
      1. Bitmap
      2. Split-Chunking
      3. Tuple Pair
  - processes targets with a thread pool
  - writes one CSV summary table

CSV columns:
  - selected_encoding
  - changed_weights_pct
  - total_payload_size_B
  - packet_count
  - weights_size_b
  - position_encoding_size_b

Extra columns are included to keep the table easy to follow.
"""

from __future__ import annotations

import argparse
import ast
import csv
import os
import struct
import shutil
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

from generate_global_index_map import (
    BASELINE_NAME,
    default_output_path_for_model,
    ensure_global_index_map,
    find_matching_csv_for_model,
    get_tensor,
    load_state_dict,
    values_differ,
)


BASE_DIR = Path(__file__).resolve().parent
REPO_ROOT = BASE_DIR.parent
DEFAULT_ROOTS = ("binning", "random_mask", "stateless")
SUPPORTED_BUDGET_PCTS = (1.0, 5.0, 10.0)
OUTPUT_CSV = BASE_DIR / "benchmark_results.csv"
ENCODING_ORDER = ("Bitmap", "Split-Chunking", "Tuple Pair")
DEFAULT_WORKERS = max(1, min(8, os.cpu_count() or 1))
UINT8_MAX = np.iinfo(np.uint8).max
UINT16_MAX = np.iinfo(np.uint16).max
UINT32_MAX = np.iinfo(np.uint32).max


@dataclass(frozen=True)
class BenchmarkTarget:
    dataset: str
    fraction: str
    changed_weights_pct: float
    run_name: str
    model_path: Path
    csv_path: Path
    map_path: Path


@dataclass(frozen=True)
class CsvRow:
    row_number: int
    tensor_name: str
    index: int | tuple[int, ...]


@dataclass(frozen=True)
class ChangeEntry:
    row_number: int
    tensor_name: str
    index: int | tuple[int, ...]
    changed: bool
    is_quantized: bool
    updated_value: int | float


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run the encoding benchmark for the 1%, 5%, and 10% update budgets."
    )
    parser.add_argument(
        "--baseline",
        type=Path,
        default=REPO_ROOT / BASELINE_NAME,
        help=f"Baseline model path. Defaults to {BASELINE_NAME} in the repo root.",
    )
    parser.add_argument(
        "--root",
        dest="roots",
        action="append",
        help="Top-level dataset root to scan. Repeatable. Defaults to binning/random_mask/stateless.",
    )
    parser.add_argument(
        "--overwrite-maps",
        action="store_true",
        help="Regenerate same-directory per-model global index maps even if they already exist.",
    )
    parser.add_argument(
        "--limit",
        type=int,
        help="Optional limit on the number of .pth/.csv pairs to include.",
    )
    parser.add_argument(
        "--limit-run-dirs",
        type=int,
        help="Optional limit on the number of run_* directories to include.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=OUTPUT_CSV,
        help=f"Output CSV path. Defaults to {OUTPUT_CSV.name} in scripts/.",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=DEFAULT_WORKERS,
        help=(
            "Number of worker threads for processing targets. "
            f"Defaults to {DEFAULT_WORKERS}."
        ),
    )
    return parser.parse_args()


def is_ignored(path: Path) -> bool:
    return any(part.startswith(".") for part in path.parts)


def get_fraction_name(path: Path) -> str:
    for part in path.parts:
        if part.startswith("frac_"):
            return part
    return "unknown_fraction"


def fraction_to_percent(fraction_name: str) -> float:
    if not fraction_name.startswith("frac_"):
        return float("nan")
    numeric = fraction_name.removeprefix("frac_").replace("p", ".")
    return float(numeric) * 100.0


def relative_to_repo(path: Path) -> str:
    try:
        return str(path.relative_to(REPO_ROOT))
    except ValueError:
        return str(path)


def discover_targets(root_names: tuple[str, ...]) -> tuple[list[BenchmarkTarget], list[str]]:
    targets: list[BenchmarkTarget] = []
    errors: list[str] = []

    for root_name in root_names:
        root_path = REPO_ROOT / root_name
        if not root_path.is_dir():
            errors.append(f"Missing dataset root: {root_path}")
            continue

        for model_path in sorted(root_path.rglob("*.pth")):
            if is_ignored(model_path):
                continue
            if model_path.name == BASELINE_NAME:
                continue

            fraction = get_fraction_name(model_path)
            try:
                changed_weights_pct = fraction_to_percent(fraction)
            except ValueError:
                continue
            if changed_weights_pct not in SUPPORTED_BUDGET_PCTS:
                continue

            try:
                csv_path = find_matching_csv_for_model(model_path)
            except (FileNotFoundError, ValueError) as exc:
                errors.append(str(exc))
                continue

            targets.append(
                BenchmarkTarget(
                    dataset=root_name,
                    fraction=fraction,
                    changed_weights_pct=changed_weights_pct,
                    run_name=model_path.parent.name,
                    model_path=model_path,
                    csv_path=csv_path,
                    map_path=default_output_path_for_model(model_path),
                )
            )

    targets.sort(
        key=lambda item: (
            item.dataset,
            item.changed_weights_pct,
            item.run_name,
            item.model_path.stem,
        )
    )
    return targets, errors


def limit_targets_by_run_dirs(
    targets: list[BenchmarkTarget],
    limit_run_dirs: int | None,
) -> list[BenchmarkTarget]:
    if limit_run_dirs is None:
        return targets

    selected: list[BenchmarkTarget] = []
    seen_run_dirs: set[Path] = set()

    for target in targets:
        run_dir = target.model_path.parent
        if run_dir not in seen_run_dirs:
            if len(seen_run_dirs) >= limit_run_dirs:
                continue
            seen_run_dirs.add(run_dir)
        selected.append(target)

    return selected


def parse_tensor_index(raw_value: str) -> tuple[int, ...]:
    parsed = ast.literal_eval(str(raw_value).strip())
    if isinstance(parsed, int):
        return (parsed,)
    return tuple(int(part) for part in parsed)


def load_csv_rows(csv_path: Path) -> list[CsvRow]:
    rows: list[CsvRow] = []
    with open(csv_path, newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        fieldnames = reader.fieldnames or []
        if "tensor" not in fieldnames:
            raise ValueError(f"CSV must contain a 'tensor' column: {csv_path}")
        if "flat_index" not in fieldnames and "tensor_index" not in fieldnames:
            raise ValueError(
                f"CSV must contain 'flat_index' or 'tensor_index': {csv_path}"
            )

        for row_number, row in enumerate(reader):
            tensor_name = row["tensor"].strip()
            if row.get("tensor_index") not in (None, ""):
                index: int | tuple[int, ...] = parse_tensor_index(row["tensor_index"])
            elif row.get("flat_index") not in (None, ""):
                index = int(row["flat_index"])
            else:
                raise ValueError(
                    f"CSV row must include 'flat_index' or 'tensor_index': {csv_path}"
                )
            rows.append(CsvRow(row_number=row_number, tensor_name=tensor_name, index=index))
    return rows


def scalar_from_view(tensor_view: torch.Tensor, index: int | tuple[int, ...]):
    if isinstance(index, int):
        return tensor_view.flatten()[index].item()
    return tensor_view[index].item()


def build_change_entries(
    baseline_sd: dict,
    updated_sd: dict,
    csv_rows: list[CsvRow],
) -> list[ChangeEntry]:
    baseline_cache: dict[str, torch.Tensor] = {}
    updated_cache: dict[str, torch.Tensor] = {}
    quantized_flags: dict[str, bool] = {}
    entries: list[ChangeEntry] = []

    for row in csv_rows:
        if row.tensor_name not in baseline_cache:
            baseline_tensor = get_tensor(baseline_sd, row.tensor_name)
            updated_tensor = get_tensor(updated_sd, row.tensor_name)
            quantized_flags[row.tensor_name] = baseline_tensor.is_quantized
            baseline_cache[row.tensor_name] = (
                baseline_tensor.int_repr() if baseline_tensor.is_quantized else baseline_tensor
            )
            updated_cache[row.tensor_name] = (
                updated_tensor.int_repr() if updated_tensor.is_quantized else updated_tensor
            )

        baseline_value = scalar_from_view(baseline_cache[row.tensor_name], row.index)
        updated_value = scalar_from_view(updated_cache[row.tensor_name], row.index)
        entries.append(
            ChangeEntry(
                row_number=row.row_number,
                tensor_name=row.tensor_name,
                index=row.index,
                changed=values_differ(baseline_value, updated_value),
                is_quantized=quantized_flags[row.tensor_name],
                updated_value=updated_value,
            )
        )

    return entries


def ensure_target_map(
    baseline_path: Path,
    target: BenchmarkTarget,
    overwrite_maps: bool,
) -> None:
    ensure_global_index_map(
        baseline_path=baseline_path,
        model_path=target.model_path,
        csv_path=target.csv_path,
        output_path=target.map_path,
        overwrite=overwrite_maps,
    )


def build_bitmap_payload_bytes(entries: list[ChangeEntry]) -> bytes:
    packed_mask = np.packbits(np.array([entry.changed for entry in entries], dtype=bool))
    int_values_np = np.array(
        [int(entry.updated_value) for entry in entries if entry.changed and entry.is_quantized],
        dtype=np.int8,
    )
    float_values_np = np.array(
        [float(entry.updated_value) for entry in entries if entry.changed and not entry.is_quantized],
        dtype=np.float32,
    )
    return b"".join(
        [
            packed_mask.tobytes(),
            int_values_np.tobytes(),
            float_values_np.tobytes(),
        ]
    )


def packet_count_from_payload_size(total_payload_size_B: int) -> int:
    return (total_payload_size_B + 50) // 51


def summarize_bitmap(entries: list[ChangeEntry]) -> dict[str, int | str]:
    all_bools = [entry.changed for entry in entries]
    int_values_np = np.array(
        [int(entry.updated_value) for entry in entries if entry.changed and entry.is_quantized],
        dtype=np.int8,
    )
    float_values_np = np.array(
        [float(entry.updated_value) for entry in entries if entry.changed and not entry.is_quantized],
        dtype=np.float32,
    )
    packed_mask = np.packbits(np.array(all_bools, dtype=bool))
    payload_bytes = build_bitmap_payload_bytes(entries)

    weights_bits = int((int_values_np.nbytes + float_values_np.nbytes) * 8)
    position_bits = int(packed_mask.nbytes * 8)
    total_bytes = len(payload_bytes)

    return {
        "selected_encoding": "Bitmap",
        "total_payload_size_B": total_bytes,
        "packet_count": packet_count_from_payload_size(total_bytes),
        "weights_size_b": weights_bits,
        "position_encoding_size_b": position_bits,
    }


def build_split_chunking_payload_bytes(entries: list[ChangeEntry]) -> tuple[bytes, dict[str, int]]:
    int_starts: list[int] = []
    int_lengths: list[int] = []
    int_values: list[int] = []
    float_starts: list[int] = []
    float_lengths: list[int] = []
    float_values: list[float] = []
    current_int_start, current_int_length = -1, 0
    current_float_start, current_float_length = -1, 0

    for entry in entries:
        if not entry.changed:
            continue

        if entry.is_quantized:
            if current_int_start != -1 and entry.row_number == current_int_start + current_int_length:
                current_int_length += 1
            else:
                if current_int_start != -1:
                    int_starts.append(current_int_start)
                    int_lengths.append(current_int_length)
                current_int_start, current_int_length = entry.row_number, 1
            int_values.append(int(entry.updated_value))
        else:
            if current_float_start != -1 and entry.row_number == current_float_start + current_float_length:
                current_float_length += 1
            else:
                if current_float_start != -1:
                    float_starts.append(current_float_start)
                    float_lengths.append(current_float_length)
                current_float_start, current_float_length = entry.row_number, 1
            float_values.append(float(entry.updated_value))

    if current_int_start != -1:
        int_starts.append(current_int_start)
        int_lengths.append(current_int_length)
    if current_float_start != -1:
        float_starts.append(current_float_start)
        float_lengths.append(current_float_length)

    int_starts_np = np.array(int_starts, dtype=np.int32)
    int_lengths_np = np.array(int_lengths, dtype=np.int32)
    int_values_np = np.array(int_values, dtype=np.int8)
    float_starts_np = np.array(float_starts, dtype=np.int32)
    float_lengths_np = np.array(float_lengths, dtype=np.int32)
    float_values_np = np.array(float_values, dtype=np.float32)

    payload_bytes = b"".join(
        [
            struct.pack("<I", len(int_starts)),
            int_starts_np.tobytes(),
            int_lengths_np.tobytes(),
            int_values_np.tobytes(),
            struct.pack("<I", len(float_starts)),
            float_starts_np.tobytes(),
            float_lengths_np.tobytes(),
            float_values_np.tobytes(),
        ]
    )
    stats = {
        "int_run_count": len(int_starts),
        "float_run_count": len(float_starts),
        "weights_bits": (int_values_np.nbytes + float_values_np.nbytes) * 8,
        "position_bits": (
            4
            + int_starts_np.nbytes
            + int_lengths_np.nbytes
            + 4
            + float_starts_np.nbytes
            + float_lengths_np.nbytes
        )
        * 8,
    }
    return payload_bytes, stats


def summarize_split_chunking(entries: list[ChangeEntry]) -> dict[str, int | str]:
    payload_bytes, stats = build_split_chunking_payload_bytes(entries)
    total_bytes = len(payload_bytes)

    return {
        "selected_encoding": "Split-Chunking",
        "total_payload_size_B": total_bytes,
        "packet_count": packet_count_from_payload_size(total_bytes),
        "weights_size_b": stats["weights_bits"],
        "position_encoding_size_b": stats["position_bits"],
    }


def choose_position_dtype(max_value: int) -> tuple[np.dtype, int]:
    if max_value <= UINT8_MAX:
        return np.dtype(np.uint8), 1
    if max_value <= UINT16_MAX:
        return np.dtype(np.uint16), 2
    if max_value <= UINT32_MAX:
        return np.dtype(np.uint32), 4
    return np.dtype(np.uint64), 8


def choose_integer_value_dtype(values: list[int]) -> tuple[np.dtype, int]:
    if not values:
        return np.dtype(np.int8), 1

    min_value = min(values)
    max_value = max(values)

    if -128 <= min_value and max_value <= 127:
        return np.dtype(np.int8), 1
    if 0 <= min_value and max_value <= UINT8_MAX:
        return np.dtype(np.uint8), 2
    if -32768 <= min_value and max_value <= 32767:
        return np.dtype(np.int16), 3
    if 0 <= min_value and max_value <= UINT16_MAX:
        return np.dtype(np.uint16), 4
    if -(2**31) <= min_value and max_value <= (2**31) - 1:
        return np.dtype(np.int32), 5
    if 0 <= min_value and max_value <= UINT32_MAX:
        return np.dtype(np.uint32), 6
    return np.dtype(np.int64), 7


def build_delta_position_bytes(position_ids: list[int]) -> tuple[bytes, int]:
    if not position_ids:
        return b"", 0

    deltas = [position_ids[0]]
    deltas.extend(curr - prev for prev, curr in zip(position_ids, position_ids[1:]))
    position_dtype, position_code = choose_position_dtype(max(deltas))
    delta_positions_np = np.array(deltas, dtype=position_dtype)
    header = struct.pack("<BI", position_code, len(position_ids))
    return header + delta_positions_np.tobytes(), (len(header) + delta_positions_np.nbytes) * 8


def build_tuple_pair_stream(
    position_ids: list[int],
    values: list[int | float],
    value_dtype: np.dtype,
    value_code: int,
) -> tuple[bytes, dict[str, int]]:
    if not position_ids:
        return b"", {"count": 0, "weights_bits": 0, "position_bits": 0}

    position_bytes, position_bits = build_delta_position_bytes(position_ids)
    values_np = np.array(values, dtype=value_dtype)
    stream_header = struct.pack("<B", value_code)
    payload_bytes = stream_header + position_bytes + values_np.tobytes()
    return payload_bytes, {
        "count": len(position_ids),
        "weights_bits": values_np.nbytes * 8,
        "position_bits": position_bits + (len(stream_header) * 8),
    }


def build_tuple_pair_payload_bytes(entries: list[ChangeEntry]) -> tuple[bytes, dict[str, int]]:
    int_positions: list[int] = []
    int_values: list[int] = []
    float_positions: list[int] = []
    float_values: list[float] = []

    for entry in entries:
        if not entry.changed:
            continue

        if entry.is_quantized:
            int_positions.append(entry.row_number)
            int_values.append(int(entry.updated_value))
        else:
            float_positions.append(entry.row_number)
            float_values.append(float(entry.updated_value))

    int_value_dtype, int_value_code = choose_integer_value_dtype(int_values)
    int_stream_bytes, int_stats = build_tuple_pair_stream(
        position_ids=int_positions,
        values=int_values,
        value_dtype=int_value_dtype,
        value_code=int_value_code,
    )
    float_stream_bytes, float_stats = build_tuple_pair_stream(
        position_ids=float_positions,
        values=float_values,
        value_dtype=np.dtype(np.float32),
        value_code=8,
    )

    stream_flags = 0
    payload_parts: list[bytes] = []
    if int_positions:
        stream_flags |= 0b01
        payload_parts.append(int_stream_bytes)
    if float_positions:
        stream_flags |= 0b10
        payload_parts.append(float_stream_bytes)

    payload_bytes = bytes([stream_flags]) + b"".join(payload_parts)
    stats = {
        "pair_count": int_stats["count"] + float_stats["count"],
        "weights_bits": int_stats["weights_bits"] + float_stats["weights_bits"],
        "position_bits": 8 + int_stats["position_bits"] + float_stats["position_bits"],
    }
    return payload_bytes, stats


def summarize_tuple_pair(entries: list[ChangeEntry]) -> dict[str, int | str]:
    payload_bytes, stats = build_tuple_pair_payload_bytes(entries)
    total_bytes = len(payload_bytes)

    return {
        "selected_encoding": "Tuple Pair",
        "total_payload_size_B": total_bytes,
        "packet_count": packet_count_from_payload_size(total_bytes),
        "weights_size_b": stats["weights_bits"],
        "position_encoding_size_b": stats["position_bits"],
    }


def benchmark_target(
    baseline_sd: dict,
    target: BenchmarkTarget,
) -> list[dict[str, object]]:
    updated_sd = load_state_dict(target.model_path)
    csv_rows = load_csv_rows(target.csv_path)
    entries = build_change_entries(baseline_sd, updated_sd, csv_rows)
    confirmed_changed = sum(1 for entry in entries if entry.changed)

    summaries = [
        summarize_bitmap(entries),
        summarize_split_chunking(entries),
        summarize_tuple_pair(entries),
    ]
    summaries.sort(key=lambda item: ENCODING_ORDER.index(item["selected_encoding"]))

    rows: list[dict[str, object]] = []
    for summary in summaries:
        rows.append(
            {
                "dataset": target.dataset,
                "fraction": target.fraction,
                "changed_weights_pct": round(target.changed_weights_pct, 4),
                "run_name": target.run_name,
                "model_name": target.model_path.stem,
                "selected_encoding": summary["selected_encoding"],
                "confirmed_changed_weights": confirmed_changed,
                "csv_rows": len(csv_rows),
                "total_payload_size_B": summary["total_payload_size_B"],
                "packet_count": summary["packet_count"],
                "weights_size_b": summary["weights_size_b"],
                "position_encoding_size_b": summary["position_encoding_size_b"],
                "model_path": relative_to_repo(target.model_path),
                "csv_path": relative_to_repo(target.csv_path),
                "global_index_map_path": relative_to_repo(target.map_path),
            }
        )
    return rows


def process_target(
    baseline_path: Path,
    baseline_sd: dict,
    target: BenchmarkTarget,
    overwrite_maps: bool,
) -> list[dict[str, object]]:
    ensure_target_map(
        baseline_path=baseline_path,
        target=target,
        overwrite_maps=overwrite_maps,
    )
    return benchmark_target(baseline_sd, target)


def print_progress(completed: int, total: int, target: BenchmarkTarget) -> None:
    bar_width = 28
    filled = bar_width if total == 0 else int((completed / total) * bar_width)
    bar = "#" * filled + "-" * (bar_width - filled)
    percent = 100.0 if total == 0 else (completed / total) * 100.0
    path_text = relative_to_repo(target.model_path)
    prefix = f"\r[{bar}] {completed}/{total} ({percent:6.2f}%) "
    terminal_width = shutil.get_terminal_size((120, 20)).columns
    max_path_width = max(10, terminal_width - len(prefix) - 1)
    if len(path_text) > max_path_width:
        path_text = "..." + path_text[-(max_path_width - 3) :]
    print(f"{prefix}{path_text}", end="", flush=True)
    if completed == total:
        print()


def main() -> int:
    args = parse_args()
    baseline_path = args.baseline.resolve()
    if not baseline_path.is_file():
        print(f"❌ Missing baseline model: {baseline_path}")
        return 1

    root_names = tuple(args.roots or DEFAULT_ROOTS)
    targets, discovery_errors = discover_targets(root_names)
    if discovery_errors:
        for error in discovery_errors:
            print(f"❌ {error}")
        return 1
    if not targets:
        print("❌ No .pth/.csv pairs found to benchmark.")
        return 1

    targets = limit_targets_by_run_dirs(targets, args.limit_run_dirs)
    if args.limit is not None:
        targets = targets[: args.limit]

    if args.workers < 1:
        print("❌ --workers must be at least 1")
        return 1

    baseline_sd = load_state_dict(baseline_path)
    output_rows: list[dict[str, object]] = []

    print(f"📦 Baseline: {baseline_path.name}")
    print(f"📂 Targets : {len(targets)}")
    print(f"🧵 Workers : {args.workers}")

    if args.workers == 1:
        total_targets = len(targets)
        for completed, target in enumerate(targets, start=1):
            rows = process_target(
                baseline_path=baseline_path,
                baseline_sd=baseline_sd,
                target=target,
                overwrite_maps=args.overwrite_maps,
            )
            output_rows.extend(rows)
            print_progress(completed, total_targets, target)
    else:
        rows_by_index: list[list[dict[str, object]] | None] = [None] * len(targets)
        with ThreadPoolExecutor(max_workers=args.workers) as executor:
            future_to_target = {
                executor.submit(
                    process_target(
                    baseline_path=baseline_path,
                    baseline_sd=baseline_sd,
                    target=target,
                    overwrite_maps=args.overwrite_maps,
                ),
                ): (index, target)
                for index, target in enumerate(targets)
            }

            completed = 0
            total_targets = len(targets)
            for future in as_completed(future_to_target):
                index, target = future_to_target[future]
                rows_by_index[index] = future.result()
                completed += 1
                print_progress(completed, total_targets, target)

        for rows in rows_by_index:
            if rows is not None:
                output_rows.extend(rows)

    output_path = args.output.resolve()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "dataset",
        "fraction",
        "changed_weights_pct",
        "run_name",
        "model_name",
        "selected_encoding",
        "confirmed_changed_weights",
        "csv_rows",
        "total_payload_size_B",
        "packet_count",
        "weights_size_b",
        "position_encoding_size_b",
        "model_path",
        "csv_path",
        "global_index_map_path",
    ]
    with open(output_path, "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(output_rows)

    print(f"✅ Wrote combined benchmark CSV: {output_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
