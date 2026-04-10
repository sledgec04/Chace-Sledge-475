#!/usr/bin/env python3
from __future__ import annotations

import argparse
import ast
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd


def _parse_pair(s: str) -> tuple[float, float]:
    try:
        a, b = ast.literal_eval(s)
        return float(a), float(b)
    except Exception:
        return float("nan"), float("nan")


def _read_loss_log(path: Path) -> pd.DataFrame:
    """
    Parse loss.log robustly.
    File has a Pearson_cc field like [a,b] containing a comma, so naive CSV parsing can shift columns.
    """
    rows = []
    with open(path, "r", encoding="utf-8") as f:
        header = f.readline().strip().split(",")
        expected = ["epoch", "train_loss", "HASQI", "HASPI", "valid_loss", "valid_HASQI", "valid_HASPI", "Pearson_cc"]
        if header[:8] != expected:
            # Still continue; parse by position below.
            pass
        for line in f:
            line = line.strip()
            if not line:
                continue
            # Split once from the right to isolate Pearson_cc token.
            if ",[" in line:
                left, pearson_tail = line.rsplit(",[", 1)
                pearson = "[" + pearson_tail
            else:
                left, pearson = line, "nan"
            parts = left.split(",")
            if len(parts) < 7:
                continue
            rows.append(
                {
                    "epoch": parts[0],
                    "train_loss": parts[1],
                    "HASQI": parts[2],
                    "HASPI": parts[3],
                    "valid_loss": parts[4],
                    "valid_HASQI": parts[5],
                    "valid_HASPI": parts[6],
                    "Pearson_cc": pearson,
                }
            )
    return pd.DataFrame(rows)


def main() -> int:
    ap = argparse.ArgumentParser(description="Create preliminary-result figures from HASA-Net loss.log")
    ap.add_argument("--loss-log", type=Path, required=True, help="Path to training loss.log")
    ap.add_argument("--out-dir", type=Path, required=True, help="Output directory for figures")
    args = ap.parse_args()

    df = _read_loss_log(args.loss_log)
    for col in ["epoch", "train_loss", "HASQI", "HASPI", "valid_loss", "valid_HASQI", "valid_HASPI"]:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    df = df.dropna(subset=["epoch"]).copy()
    df["epoch"] = df["epoch"].astype(int)

    pearson = df["Pearson_cc"].astype(str).map(_parse_pair)
    df["pearson_hasqi"] = pearson.map(lambda x: x[0])
    df["pearson_haspi"] = pearson.map(lambda x: x[1])

    out_dir = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    # 1) Overall convergence (train + valid total loss)
    plt.figure(figsize=(8, 5))
    plt.plot(df["epoch"], df["train_loss"], label="Train loss", linewidth=2)
    plt.plot(df["epoch"], df["valid_loss"], label="Valid loss", linewidth=2)
    best_idx = df["valid_loss"].idxmin()
    best_epoch = int(df.loc[best_idx, "epoch"])
    best_val = float(df.loc[best_idx, "valid_loss"])
    plt.scatter([best_epoch], [best_val], color="red", zorder=5, label=f"Best val @ ep {best_epoch}")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.title("HASA-Net Convergence (Total Loss)")
    plt.grid(alpha=0.25)
    plt.legend()
    plt.tight_layout()
    plt.savefig(out_dir / "01_loss_convergence.png", dpi=200)
    plt.close()

    # 2) Task-specific validation losses
    plt.figure(figsize=(8, 5))
    plt.plot(df["epoch"], df["valid_HASQI"], label="Valid HASQI loss", linewidth=2)
    plt.plot(df["epoch"], df["valid_HASPI"], label="Valid HASPI loss", linewidth=2)
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.title("Validation Task Losses")
    plt.grid(alpha=0.25)
    plt.legend()
    plt.tight_layout()
    plt.savefig(out_dir / "02_validation_task_losses.png", dpi=200)
    plt.close()

    # 3) Pearson over epochs
    plt.figure(figsize=(8, 5))
    plt.plot(df["epoch"], df["pearson_hasqi"], label="HASQI Pearson", linewidth=2)
    plt.plot(df["epoch"], df["pearson_haspi"], label="HASPI Pearson", linewidth=2)
    plt.xlabel("Epoch")
    plt.ylabel("Pearson r")
    plt.title("Validation Correlation Over Training")
    plt.grid(alpha=0.25)
    plt.legend()
    plt.tight_layout()
    plt.savefig(out_dir / "03_pearson_over_epochs.png", dpi=200)
    plt.close()

    summary = pd.DataFrame(
        [
            {
                "best_epoch_by_valid_loss": best_epoch,
                "best_valid_loss": best_val,
                "train_loss_at_best": float(df.loc[best_idx, "train_loss"]),
                "valid_hasqi_at_best": float(df.loc[best_idx, "valid_HASQI"]),
                "valid_haspi_at_best": float(df.loc[best_idx, "valid_HASPI"]),
                "pearson_hasqi_at_best": float(df.loc[best_idx, "pearson_hasqi"]),
                "pearson_haspi_at_best": float(df.loc[best_idx, "pearson_haspi"]),
                "latest_epoch": int(df["epoch"].iloc[-1]),
                "latest_valid_loss": float(df["valid_loss"].iloc[-1]),
                "latest_pearson_hasqi": float(df["pearson_hasqi"].iloc[-1]),
                "latest_pearson_haspi": float(df["pearson_haspi"].iloc[-1]),
            }
        ]
    )
    summary.to_csv(out_dir / "summary_metrics.csv", index=False)

    print(f"Wrote figures to: {out_dir}")
    print(f"Best validation loss: {best_val:.6f} at epoch {best_epoch}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

