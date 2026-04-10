#!/usr/bin/env python3
"""
Fill HASQI / HASPI columns in train_list.csv or val_list.csv using intrusive metrics
from pyclarity (Clarity Challenge): hasqi_v2 + haspi_v2.

Each row must have valid `data`, `ref`, and `HL`.
`HL` can be either:
  - a .npy audiogram path, or
  - an inline vector string like "[0 0 0 0 0 0]".
Audiogram must have 6 bands: 250, 500, 1000, 2000, 4000, 6000 Hz.

Install:
  python3 -m pip install -r requirements.txt

Usage:
  python3 tools/fill_hasqi_haspi_labels.py --csv val_list.csv --dry-run
  python3 tools/fill_hasqi_haspi_labels.py --csv val_list.csv --workers 4
  python3 tools/fill_hasqi_haspi_labels.py --csv train_list.csv --output train_list_labeled.csv
"""

from __future__ import annotations

import argparse
import os
import sys
import time
import traceback
import warnings
import re
from pathlib import Path
from typing import Any, Optional, Tuple

import numpy as np
import pandas as pd
import soundfile as sf

warnings.filterwarnings("ignore", category=RuntimeWarning, module="clarity.evaluator.haspi")

FREQS_HZ = np.array([250, 500, 1000, 2000, 4000, 6000], dtype=float)


def _load_mono(path: str) -> Tuple[np.ndarray, int]:
    x, sr = sf.read(path, dtype="float64")
    if x.ndim > 1:
        x = x.mean(axis=1)
    return x, int(sr)


def _resample_to(x: np.ndarray, sr_in: int, sr_out: int) -> np.ndarray:
    if sr_in == sr_out:
        return x
    import librosa

    return librosa.resample(x, orig_sr=sr_in, target_sr=sr_out).astype(np.float64)


def _load_audiogram(hl_path: Any):
    from clarity.utils.audiogram import Audiogram

    # Case 1: HL is a .npy path
    if isinstance(hl_path, str) and hl_path.strip().endswith(".npy") and os.path.exists(hl_path.strip()):
        levels = np.load(hl_path.strip()).astype(float)
        levels = np.squeeze(levels)
    # Case 2: HL is already a list/array-like
    elif isinstance(hl_path, (list, tuple, np.ndarray)):
        levels = np.asarray(hl_path, dtype=float).squeeze()
    else:
        # Case 3: HL is an inline string like "[0 0 0 0 0 0]" or "0,0,0,0,0,0"
        nums = re.findall(r"[-+]?\d*\.?\d+(?:[eE][-+]?\d+)?", str(hl_path))
        levels = np.asarray([float(x) for x in nums], dtype=float)

    if levels.ndim != 1 or levels.shape[0] != 6:
        raise ValueError(f"Expected HL with 6 bands, got shape {levels.shape} from {hl_path}")
    return Audiogram(levels=levels, frequencies=FREQS_HZ)


def compute_hasqi_haspi_for_row(
    data_path: str,
    ref_path: str,
    hl_path: str,
) -> Tuple[float, float]:
    from clarity.evaluator.hasqi.hasqi import hasqi_v2
    from clarity.evaluator.haspi.haspi import haspi_v2

    ref, sr_ref = _load_mono(ref_path)
    proc, sr_proc = _load_mono(data_path)
    proc = _resample_to(proc, sr_proc, sr_ref)
    n = min(len(ref), len(proc))
    if n < 1024:
        raise ValueError(f"Signals too short after alignment: n={n}")
    ref = ref[:n]
    proc = proc[:n]

    audiogram = _load_audiogram(hl_path)

    hq = hasqi_v2(ref, float(sr_ref), proc, float(sr_ref), audiogram)
    hp = haspi_v2(ref, float(sr_ref), proc, float(sr_ref), audiogram)

    hasqi = float(hq[0])
    haspi = float(hp[0])
    if not np.isfinite(hasqi) or not np.isfinite(haspi):
        raise ValueError(f"Non-finite metrics: HASQI={hasqi}, HASPI={haspi}")
    return hasqi, haspi


def _worker_row(payload: Tuple[int, dict[str, Any]]) -> Tuple[int, Optional[float], Optional[float], Optional[str]]:
    idx, row = payload
    try:
        hq, hp = compute_hasqi_haspi_for_row(
            str(row["data"]),
            str(row["ref"]),
            str(row["HL"]),
        )
        return idx, hq, hp, None
    except Exception as e:
        return idx, None, None, f"{type(e).__name__}: {e}\n{traceback.format_exc()}"


def main() -> int:
    ap = argparse.ArgumentParser(description="Fill HASQI/HASPI in CSV using pyclarity intrusive metrics.")
    ap.add_argument("--csv", required=True, help="Path to train_list.csv or val_list.csv")
    ap.add_argument("--output", default=None, help="Output CSV path (default: overwrite --csv)")
    ap.add_argument("--start", type=int, default=0, help="First row index (0-based, inclusive)")
    ap.add_argument("--end", type=int, default=None, help="Last row index (exclusive); default: len(csv)")
    ap.add_argument("--workers", type=int, default=1, help="Parallel workers (1 = sequential)")
    ap.add_argument("--max-rows", type=int, default=None, help="Process at most N rows from start (debug)")
    ap.add_argument("--dry-run", action="store_true", help="Print first 3 rows' metrics and exit")
    args = ap.parse_args()

    csv_path = Path(args.csv).resolve()
    if not csv_path.is_file():
        print(f"ERROR: CSV not found: {csv_path}", file=sys.stderr)
        return 1

    df = pd.read_csv(csv_path)
    for col in ("data", "ref", "HL", "HASQI", "HASPI"):
        if col not in df.columns:
            print(f"ERROR: missing column {col!r} in {csv_path}", file=sys.stderr)
            return 1

    n = len(df)
    start = max(0, args.start)
    end = n if args.end is None else min(args.end, n)
    if args.max_rows is not None:
        end = min(end, start + args.max_rows)

    if args.dry_run:
        for i in range(start, min(start + 3, end)):
            row = df.iloc[i]
            hq, hp = compute_hasqi_haspi_for_row(row["data"], row["ref"], row["HL"])
            print(f"row {i}: HASQI={hq:.6f} HASPI={hp:.6f}")
        print("Dry run OK.")
        return 0

    out_path = Path(args.output).resolve() if args.output else csv_path
    payloads: list[Tuple[int, dict[str, Any]]] = []
    for i in range(start, end):
        payloads.append((i, df.iloc[i].to_dict()))

    errors: list[str] = []

    if args.workers <= 1:
        try:
            from tqdm import tqdm
        except ImportError:
            tqdm = None  # type: ignore
        iterator = payloads
        if tqdm is not None:
            iterator = tqdm(payloads, desc="HASQI/HASPI", unit="row")
        for p in iterator:
            idx, hq, hp, err = _worker_row(p)
            if err:
                errors.append(f"row {idx}: {err}")
                continue
            assert hq is not None and hp is not None
            df.at[idx, "HASQI"] = hq
            df.at[idx, "HASPI"] = hp
    else:
        from multiprocessing import Pool

        t0 = time.time()
        total = len(payloads)
        completed = 0
        last_print = t0
        try:
            from tqdm import tqdm
        except ImportError:
            tqdm = None  # type: ignore

        with Pool(processes=args.workers) as pool:
            iterator = pool.imap_unordered(_worker_row, payloads, chunksize=1)
            if tqdm is not None:
                iterator = tqdm(iterator, total=total, desc="HASQI/HASPI", unit="row")
            for idx, hq, hp, err in iterator:
                completed += 1
                if err:
                    errors.append(f"row {idx}: {err}")
                    continue
                assert hq is not None and hp is not None
                df.at[idx, "HASQI"] = hq
                df.at[idx, "HASPI"] = hp

                # Fallback updates when tqdm is unavailable.
                if tqdm is None and (time.time() - last_print) > 10:
                    elapsed = time.time() - t0
                    print(f"Progress: {completed}/{total} rows (elapsed {elapsed/60:.1f} min)...")
                    last_print = time.time()

    if errors:
        err_path = out_path.with_suffix(".errors.log")
        err_path.write_text("\n\n".join(errors), encoding="utf-8")
        print(f"WARNING: {len(errors)} row(s) failed. Details: {err_path}", file=sys.stderr)

    tmp = out_path.with_suffix(out_path.suffix + ".tmp")
    df.to_csv(tmp, index=False)
    os.replace(tmp, out_path)
    print(f"Wrote {out_path} (rows {start}..{end - 1} updated).")
    return 0 if not errors else 2


if __name__ == "__main__":
    raise SystemExit(main())
