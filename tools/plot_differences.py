import re
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

def parse_snr_num(s: str) -> int:
    m = re.search(r"(-?\d+)\s*dB", str(s))
    return int(m.group(1)) if m else 0

def pearson_r(x, y):
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    m = np.isfinite(x) & np.isfinite(y)
    x = x[m]; y = y[m]
    if len(x) < 2:
        return np.nan
    if np.std(x) == 0 or np.std(y) == 0:
        return np.nan
    return float(np.corrcoef(x, y)[0, 1])

def group_metrics(df, y_true_col, y_pred_col):
    rows = []
    for (noise, snr), g in df.groupby(["noise_type", "snr_level"], dropna=False):
        y_t = g[y_true_col].to_numpy()
        y_p = g[y_pred_col].to_numpy()
        abs_err = np.abs(y_t - y_p)
        mse = (y_t - y_p) ** 2

        rows.append({
            "noise_type": noise,
            "snr_level": snr,
            "n": len(g),
            "pearson_r": pearson_r(y_t, y_p),
            "mae": float(abs_err.mean()),
            "rmse": float(np.sqrt(mse.mean())),
        })
    out = pd.DataFrame(rows)
    if "snr_level" in out.columns:
        out["snr_num"] = out["snr_level"].apply(parse_snr_num)
        out = out.sort_values(["noise_type", "snr_num"])
    return out

def main():
    df = pd.read_csv("HASA_Net_Results.csv")

    # You have these columns:
    # HASQI, HASPI, predicted_HASQI, predicted_HASPI, noise_type, snr_level
    pairs = [
        ("HASQI", "predicted_HASQI", "HASQI"),
        ("HASPI", "predicted_HASPI", "HASPI"),
    ]

    # Must match `noise_type` values in HASA_Net_Results.csv (filter keys).
    noise_order = ["factory1", "factory2", "volvo", "babble"]
    pretty_noise = {
        "factory1": "Factory 1",
        "factory2": "Factory 2",
        "volvo": "Inside Volvo",
        "babble": "Human Babble",
    }
    snr_order = ["SNR_0dB", "SNR_10dB", "SNR_20dB"]
    snr_color = {"SNR_0dB": "#d62728", "SNR_10dB": "#ff7f0e", "SNR_20dB": "#2ca02c"}

    # 1) Scatter plots: one subplot per noise_type (2x2 layout)
    for y_true_col, y_pred_col, title_tag in pairs:
        fig, axes = plt.subplots(2, 2, figsize=(12, 8), sharex=True, sharey=True)
        axes_flat = axes.flatten()

        for ax, noise in zip(axes_flat, noise_order):
            sub = df[df["noise_type"] == noise]
            ax.set_title(pretty_noise[noise])

            for snr in snr_order:
                g = sub[sub["snr_level"] == snr]
                ax.scatter(
                    g[y_true_col], g[y_pred_col],
                    s=8, alpha=0.6,
                    color=snr_color.get(snr, "gray"),
                    label=snr if noise == noise_order[0] else None
                )

            # y=x reference
            ax.plot([0, 1.1], [0, 1.1], "k--", linewidth=1)
            ax.set_xlim(0, 1.1)
            ax.set_ylim(0, 1.1)
            ax.grid(alpha=0.25)

        axes_flat[0].set_ylabel(f"Predicted {title_tag}")
        axes_flat[2].set_ylabel(f"Predicted {title_tag}")
        for ax in axes_flat:
            ax.set_xlabel(f"True {title_tag}")

        fig.suptitle(f"{title_tag}: true vs predicted (colored by SNR)")
        handles, labels = axes_flat[0].get_legend_handles_labels()
        fig.legend(handles, labels, loc="upper right")
        fig.tight_layout()
        fig.savefig(f"scatter_{title_tag}_by_noise_and_snr.png", dpi=200)
        plt.close(fig)
    
    # 2) Metric summary plots: MAE vs SNR for each noise_type
    for y_true_col, y_pred_col, title_tag in pairs:
        m = group_metrics(df, y_true_col, y_pred_col)

        fig, ax = plt.subplots(figsize=(9, 5))
        for noise in noise_order:
            sub = m[m["noise_type"] == noise].copy()
            ax.plot(sub["snr_level"], sub["mae"], marker="o", label=noise)

        ax.set_title(f"{title_tag}: MAE vs SNR (grouped by noise type)")
        ax.set_xlabel("snr_level")
        ax.set_ylabel("MAE")
        ax.grid(alpha=0.25)
        ax.legend()
        fig.tight_layout()
        fig.savefig(f"mae_{title_tag}_vs_snr_by_noise.png", dpi=200)
        plt.close(fig)

        # Optional: Pearson-r vs SNR
        fig, ax = plt.subplots(figsize=(9, 5))
        for noise in noise_order:
            sub = m[m["noise_type"] == noise].copy()
            ax.plot(sub["snr_level"], sub["pearson_r"], marker="o", label=pretty_noise[noise])

        ax.set_title(f"{title_tag}: Pearson r vs SNR (grouped by noise type)")
        ax.set_xlabel("snr_level")
        ax.set_ylabel("Pearson r")
        ax.grid(alpha=0.25)
        ax.legend()
        fig.tight_layout()
        fig.savefig(f"pearson_{title_tag}_vs_snr_by_noise.png", dpi=200)
        plt.close(fig)

    print("Saved:")
    print(" - scatter_HASQI_by_noise_and_snr.png / scatter_HASPI_by_noise_and_snr.png")
    print(" - mae_HASQI_vs_snr_by_noise.png / mae_HASPI_vs_snr_by_noise.png")
    print(" - pearson_HASQI_vs_snr_by_noise.png / pearson_HASPI_vs_snr_by_noise.png")

if __name__ == "__main__":
    main()