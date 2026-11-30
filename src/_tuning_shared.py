
"""Shared utilities for official PJME experiments."""

from __future__ import annotations

import json
from pathlib import Path
from functools import lru_cache

import numpy as np
import pandas as pd

from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error
)


ROOT = Path(__file__).resolve().parents[1]

DATA = ROOT / "data/processed/pjme_features.csv"

METADATA = ROOT / "data/processed/imputation_metadata.csv"

TEST_START = pd.Timestamp("2015-04-10 20:00:00")


# =====================================================
# 1. READ OFFICIAL DATA
# =====================================================

def load_data(path=DATA):

    path = Path(path)

    if not path.exists():
        raise FileNotFoundError(path)

    df = pd.read_csv(
        path,
        index_col=0,
        parse_dates=True
    )

    df.index = pd.DatetimeIndex(df.index)

    df.index.name = "Datetime"

    if not df.index.is_monotonic_increasing:
        raise ValueError("Data must be chronological.")

    if df.index.has_duplicates:
        raise ValueError("Duplicate timestamps detected.")

    if df.isna().any().any():
        raise ValueError("Missing values detected.")

    if not np.isfinite(
        df.to_numpy(dtype=float)
    ).all():
        raise ValueError("Non-finite values detected.")

    expected_index = pd.date_range(
        df.index.min(),
        df.index.max(),
        freq="h"
    )

    if not df.index.equals(expected_index):
        raise ValueError("Non-continuous hourly index.")

    return df


# =====================================================
# 2. LOAD TARGET METADATA
# =====================================================

@lru_cache(maxsize=1)
def load_metadata():

    if not METADATA.exists():
        raise FileNotFoundError(METADATA)

    metadata = pd.read_csv(
        METADATA,
        index_col=0,
        parse_dates=True,
        dtype={
            "target_imputed": "boolean",
            "duplicate_timestamp": "boolean",
            "eligible_target": "boolean",
            "eligible_evaluation": "boolean"
        }
    )

    metadata.index = pd.DatetimeIndex(
        metadata.index
    )

    required = [
        "target_imputed",
        "duplicate_timestamp",
        "eligible_target",
        "eligible_evaluation"
    ]

    if metadata.index.has_duplicates:
        raise ValueError("Duplicate metadata timestamps.")

    if metadata[required].isna().any().any():
        raise ValueError("Invalid target metadata.")

    expected = (
        ~metadata["target_imputed"]
        & ~metadata["duplicate_timestamp"]
    )

    if not np.array_equal(
        metadata["eligible_target"].to_numpy(),
        expected.to_numpy()
    ):
        raise ValueError("Invalid eligible_target mask.")

    if not np.array_equal(
        metadata["eligible_evaluation"].to_numpy(),
        expected.to_numpy()
    ):
        raise ValueError("Invalid evaluation mask.")

    return metadata


# =====================================================
# 3. GET ELIGIBLE TARGET MASK
# =====================================================

def eligible_mask(index, evaluation=False):

    index = pd.DatetimeIndex(index)

    metadata = load_metadata()

    missing = index.difference(metadata.index)

    if len(missing) > 0:
        raise ValueError(
            f"Metadata missing {len(missing)} timestamps."
        )

    column = (
        "eligible_evaluation"
        if evaluation
        else "eligible_target"
    )

    mask = metadata[column].reindex(index)

    if mask.isna().any():
        raise ValueError("Invalid aligned target mask.")

    return mask.to_numpy(dtype=bool)


# =====================================================
# 4. TRAIN / VALIDATION / TEST SPLIT
# =====================================================

def get_sets(
    mode="quick",
    val_hours=None,
    data_path=DATA
):

    df = load_data(data_path)

    development = df.loc[
        df.index < TEST_START
    ].copy()

    test = df.loc[
        df.index >= TEST_START
    ].copy()

    train_end = len(development)

    if val_hours is not None:

        val_n = int(val_hours)

    elif mode == "quick":

        val_n = 168

    else:

        val_n = int(train_end * 0.1)

    if not 24 < val_n < train_end - 500:
        raise ValueError("Invalid validation size.")

    train = development.iloc[:-val_n].copy()

    val = development.iloc[-val_n:].copy()

    assert len(test) == 29045

    assert (
        train.index.max()
        < val.index.min()
        < test.index.min()
    )

    assert test.index.min() == TEST_START

    assert int(
        eligible_mask(
            test.index,
            evaluation=True
        ).sum()
    ) == 29039

    return train, val, len(test)


# =====================================================
# 5. EVALUATION METRICS
# =====================================================

def evaluate(y_true, y_pred, *, eligible):

    y = np.asarray(
        y_true,
        dtype=float
    ).ravel()

    pred = np.asarray(
        y_pred,
        dtype=float
    ).ravel()

    mask = np.asarray(
        eligible,
        dtype=bool
    ).ravel()

    if not (
        len(y) == len(pred) == len(mask)
    ):
        raise ValueError(
            "Target, prediction and mask sizes differ."
        )

    if not mask.any():
        raise ValueError("No eligible targets.")

    if not np.isfinite(pred).all():
        raise ValueError("Invalid predictions.")

    y = y[mask]

    pred = pred[mask]

    if not np.isfinite(y).all():
        raise ValueError("Invalid eligible targets.")

    nonzero = y != 0

    if not nonzero.any():
        raise ValueError("MAPE is undefined.")

    mae = mean_absolute_error(y, pred)

    rmse = np.sqrt(
        mean_squared_error(y, pred)
    )

    mape = np.mean(
        np.abs(
            (y[nonzero] - pred[nonzero])
            / y[nonzero]
        )
    ) * 100

    return {
        "MAE": float(mae),
        "RMSE": float(rmse),
        "MAPE (%)": float(mape)
    }


# =====================================================
# 6. TUNING OUTPUT DIRECTORY
# =====================================================

def output_dir(name, mode):

    # Do not reuse tuning results from old data.
    folder = (
        ROOT
        / "reports"
        / "tuning_official"
        / name
        / mode
    )

    folder.mkdir(
        parents=True,
        exist_ok=True
    )

    return folder


# =====================================================
# 7. SAVE RESULTS
# =====================================================

def record_csv(rows, folder):

    pd.DataFrame(rows).to_csv(
        folder / "cac_lan_thu.csv",
        index=False,
        float_format="%.6f"
    )


def finish(rows, folder, meta):

    record_csv(rows, folder)

    good = [
        r for r in rows
        if r.get("status") == "ok"
        and np.isfinite(
            r.get("MAE", np.inf)
        )
    ]

    best = min(
        good,
        key=lambda x: x["MAE"]
    ) if good else None

    best_result = (
        best
        if best is not None
        else {
            "status": "khong_co_cau_hinh_hop_le"
        }
    )

    (
        folder / "sieu_tham_so_tot_nhat.json"
    ).write_text(
        json.dumps(
            best_result,
            ensure_ascii=False,
            indent=2
        ),
        encoding="utf-8"
    )

    (
        folder / "thong_tin_chay.json"
    ).write_text(
        json.dumps(
            meta,
            ensure_ascii=False,
            indent=2
        ),
        encoding="utf-8"
    )

    print("\nHoan tat. Ket qua:", folder)

    print(
        "MAE tot nhat tren VALIDATION:",
        f'{best["MAE"]:.2f} MW'
        if best
        else "Chua co ket qua hop le"
    )

    print(
        "TAP TEST: KHONG SU DUNG "
        "DE CHON SIEU THAM SO"
    )

    return best
