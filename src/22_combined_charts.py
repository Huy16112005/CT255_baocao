from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.dates as mdates

# ==================================================
# 1. THIET LAP DUONG DAN VA DOC DU LIEU
# ==================================================

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "reports" / "test_tuned" / "comparison"
DATA = OUT / "predictions_comparison.csv"

MODELS = ["SARIMA", "XGBoost", "LSTM"]
COLORS = ["#4C78A8", "#F58518", "#54A24B"]

df = pd.read_csv(DATA, parse_dates=["Datetime"])
df = df.sort_values("Datetime").reset_index(drop=True)

cols = ["actual_MW"] + MODELS + [
    f"error_{m}" for m in MODELS
]

if df["Datetime"].duplicated().any():
    raise ValueError("Du lieu bi trung thoi gian")

if not np.isfinite(df[cols].to_numpy()).all():
    raise ValueError("Du lieu co gia tri khong hop le")

if len(df) != 29045:
    raise ValueError(
        f"So quan sat Test khong dung: {len(df)}"
    )

print("So quan sat Test:", len(df))

# ==================================================
# 2. TONG HOP 3 BIEU DO DU BAO
# ==================================================

week = df.tail(168)

fig, axes = plt.subplots(
    3, 1,
    figsize=(14, 10),
    sharex=True,
    sharey=True
)

for ax, model, color in zip(axes, MODELS, COLORS):

    ax.plot(
        week["Datetime"],
        week["actual_MW"],
        color="black",
        linewidth=1.6,
        label="Thực tế"
    )

    ax.plot(
        week["Datetime"],
        week[model],
        color=color,
        linestyle="--",
        linewidth=1.5,
        label=f"Dự báo {model}"
    )

    ax.set_title(model, fontsize=13)
    ax.set_ylabel("Phụ tải (MW)")
    ax.grid(alpha=0.2)
    ax.legend(loc="upper left")

axes[-1].set_xlabel("Thời gian")

axes[-1].xaxis.set_major_locator(
    mdates.DayLocator()
)

axes[-1].xaxis.set_major_formatter(
    mdates.DateFormatter("%d/%m/%Y")
)

fig.autofmt_xdate(rotation=25)

fig.suptitle(
    "Phụ tải thực tế và dự báo của ba mô hình "
    "trong 7 ngày cuối tập Test",
    fontsize=15
)

fig.tight_layout(rect=[0, 0, 1, 0.96])

forecast_path = OUT / "forecast_comparison_subplots.png"

fig.savefig(
    forecast_path,
    dpi=300,
    bbox_inches="tight"
)

plt.close(fig)

print("Da tao:", forecast_path)

# ==================================================
# 3. TONG HOP 3 HISTOGRAM PHAN BO SAI SO
# ==================================================

errors = [
    df[f"error_{model}"].to_numpy()
    for model in MODELS
]

# Su dung chung gioi han truc va khoang chia
limit = max(np.abs(e).max() for e in errors)
bins = np.linspace(-limit, limit, 81)

fig, axes = plt.subplots(
    1, 3,
    figsize=(15, 5),
    sharex=True,
    sharey=True
)

for ax, model, color, e in zip(
    axes, MODELS, COLORS, errors
):

    ax.hist(
        e,
        bins=bins,
        color=color,
        alpha=0.9
    )

    ax.axvline(
        0,
        color="black",
        linestyle="--",
        linewidth=1.2
    )

    ax.set_title(model, fontsize=13)
    ax.set_xlabel("Sai số thực tế - dự báo (MW)")
    ax.set_xlim(-limit, limit)
    ax.grid(axis="y", alpha=0.2)

axes[0].set_ylabel("Tần số")

fig.suptitle(
    "Phân bố sai số dự báo của ba mô hình trên tập Test",
    fontsize=15
)

fig.tight_layout(rect=[0, 0, 1, 0.94])

error_path = OUT / "error_distribution_comparison.png"

fig.savefig(
    error_path,
    dpi=300,
    bbox_inches="tight"
)

plt.close(fig)

print("Da tao:", error_path)

# ==================================================
# 4. THONG BAO KET QUA
# ==================================================

print("\n" + "=" * 60)
print("HOAN THANH TONG HOP BIEU DO")
print("=" * 60)

print("Thu muc ket qua:", OUT)

print("\nDanh sach hinh moi:")
print("- forecast_comparison_subplots.png")
print("- error_distribution_comparison.png")