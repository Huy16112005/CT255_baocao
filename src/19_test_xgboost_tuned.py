"""
CT255 - Thuc nghiem XGBoost sau toi uu sieu tham so.
Chay 10 lan voi random seed tu 1 den 10.
"""

from pathlib import Path
import time
import numpy as np
import pandas as pd
import matplotlib

matplotlib.use('Agg')

import matplotlib.pyplot as plt
from xgboost import XGBRegressor
from _tuning_shared import evaluate, eligible_mask, TEST_START


ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / 'data/processed/pjme_features.csv'
OUT = ROOT / 'reports/test_tuned_official/xgboost'

SEEDS = list(range(1, 11))
METRICS = ['MAE', 'RMSE', 'MAPE (%)']

CONFIG = {
    'n_estimators': 500,
    'max_depth': 8,
    'learning_rate': 0.1,
    'subsample': 0.8,
    'n_jobs': 2,
    'objective': 'reg:squarederror',
    'tree_method': 'hist'
}


def main():

    # 1. Doc va kiem tra du lieu
    df = pd.read_csv(
        DATA,
        index_col=0,
        parse_dates=True
    )

    if (
        not df.index.is_monotonic_increasing
        or df.index.has_duplicates
        or df.isna().any().any()
    ):
        raise ValueError('Du lieu khong hop le')

    if not df.index.to_series().diff().dropna().eq(
        pd.Timedelta(hours=1)
    ).all():
        raise ValueError('Chuoi du lieu khong lien tuc')

    # 2. Chia du lieu theo ty le 80/20
    n = int((df.index < TEST_START).sum())

    train = df.iloc[:n]
    test = df.iloc[n:]
    assert len(test) == 29045 and test.index[0] == TEST_START
    train_valid = eligible_mask(train.index)
    test_valid = eligible_mask(test.index, evaluation=True)
    assert int(test_valid.sum()) == 29039
    print("Eligible Train targets:", int(train_valid.sum()))
    print("Eligible Test targets:", int(test_valid.sum()))

    X_train = train.drop(columns=['MW'])
    y_train = train['MW']

    X_test = test.drop(columns=['MW'])
    y_test = test['MW']

    if X_train.shape[1] != 18:
        raise ValueError('So dac trung khong bang 18')

    print(f'Train: {len(train)}')
    print(f'Test: {len(test)}')
    print(f'So dac trung: {X_train.shape[1]}')
    print(f'Train: {train.index[0]} -> {train.index[-1]}')
    print(f'Test: {test.index[0]} -> {test.index[-1]}')
    print(f'Cau hinh: {CONFIG}')
    print(f'Random seeds: {SEEDS}')

    # 3. Tao thu muc luu ket qua
    OUT.mkdir(parents=True, exist_ok=True)

    if any(OUT.iterdir()):
        raise FileExistsError(
            'Thu muc da co ket qua. '
            'Hay sao luu truoc khi chay lai.'
        )

    rows = []
    actual = y_test.to_numpy()

    predictions = pd.DataFrame({
        'Datetime': test.index,
        'actual_MW': actual,
        'eligible_evaluation': test_valid
    })

    # 4. Thuc nghiem 10 lan
    for run, seed in enumerate(SEEDS, start=1):

        print('\n' + '=' * 60)
        print(f'Lan {run}/{len(SEEDS)} - Random seed: {seed}')
        print('=' * 60)

        model = XGBRegressor(
            **CONFIG,
            random_state=seed
        )

        # Huan luyen
        print('Dang huan luyen...', flush=True)

        t = time.monotonic()

        model.fit(X_train.loc[train_valid], y_train.loc[train_valid])

        fit_seconds = time.monotonic() - t

        # Du bao
        print('Dang du bao...', flush=True)

        t = time.monotonic()

        pred = model.predict(X_test)

        predict_seconds = time.monotonic() - t

        # 5. Tinh cac chi so danh gia
        metrics = evaluate(actual, pred, eligible=test_valid)
        error = actual - pred

        row = {
            'model': 'XGBoost',
            'run': run,
            'seed': seed,
            **CONFIG,
            'train_rows': len(train),
            'test_rows': len(test),
            'eligible_train_rows': int(train_valid.sum()),
            'eligible_test_rows': int(test_valid.sum()),
            'n_features': X_train.shape[1],
            'fit_seconds': fit_seconds,
            'predict_seconds': predict_seconds,
            **metrics
        }

        rows.append(row)

        # 6. Luu du bao va sai so tung lan
        result = pd.DataFrame({
            'Datetime': test.index,
            'actual_MW': actual,
            'eligible_evaluation': test_valid,
            'predicted_MW': pred,
            'error_MW': error,
            'absolute_error_MW': np.abs(error),
            'squared_error_MW2': error ** 2
        })

        result.to_csv(
            OUT / f'pred_xgboost_seed_{seed}.csv',
            index=False
        )

        predictions[f'pred_seed_{seed}'] = pred

        # Cap nhat ket qua sau moi lan chay
        pd.DataFrame(rows).to_csv(
            OUT / 'metrics_xgboost.csv',
            index=False
        )

        print(f"MAE: {metrics['MAE']:.6f} MW")
        print(f"RMSE: {metrics['RMSE']:.6f} MW")
        print(f"MAPE: {metrics['MAPE (%)']:.6f}%")
        print(f'Huan luyen: {fit_seconds:.3f} giay')
        print(f'Du bao: {predict_seconds:.3f} giay')

    # 7. Tong hop ket qua 10 lan
    metrics_df = pd.DataFrame(rows)

    summary = metrics_df[
        METRICS + ['fit_seconds', 'predict_seconds']
    ].agg([
        'mean',
        'std',
        'min',
        'max',
        'median'
    ]).T

    summary.index.name = 'metric'

    summary.to_csv(
        OUT / 'summary_xgboost.csv'
    )

    # Luu du bao cua tat ca 10 lan
    predictions.to_csv(
        OUT / 'pred_xgboost_all_runs.csv',
        index=False
    )

    # 8. Chon lan chay dai dien da quy dinh truoc
    # Su dung seed 1, khong chon theo MAE tren Test
    representative_seed = SEEDS[0]

    representative = pd.read_csv(
        OUT / f'pred_xgboost_seed_{representative_seed}.csv',
        parse_dates=['Datetime']
    )

    # 9. Bieu do thuc te va du bao trong 7 ngay cuoi
    week = representative.tail(168)

    fig, ax = plt.subplots(figsize=(13, 5))

    ax.plot(
        week['Datetime'],
        week['actual_MW'],
        label='Thực tế'
    )

    ax.plot(
        week['Datetime'],
        week['predicted_MW'],
        linestyle='--',
        label='Dự báo XGBoost'
    )

    ax.set(
        xlabel='Thời gian',
        ylabel='Phụ tải (MW)',
        title=(
            'Phụ tải thực tế và dự báo XGBoost '
            f'trong 7 ngày cuối tập Test '
            f'(seed {representative_seed})'
        )
    )

    ax.legend()
    ax.grid(alpha=0.2)

    fig.autofmt_xdate()
    fig.tight_layout()

    fig.savefig(
        OUT / 'actual_vs_predicted_7days.png',
        dpi=200
    )

    plt.close(fig)

    # 10. Bieu do phan bo sai so
    fig, ax = plt.subplots(figsize=(9, 5))

    ax.hist(
        representative.loc[representative['eligible_evaluation'], 'error_MW'],
        bins=60
    )

    ax.axvline(0, linestyle='--')

    ax.set(
        xlabel='Sai số thực tế - dự báo (MW)',
        ylabel='Tần số',
        title=(
            'Phân bố sai số dự báo XGBoost '
            f'trên tập Test (seed {representative_seed})'
        )
    )

    fig.tight_layout()

    fig.savefig(
        OUT / 'error_distribution.png',
        dpi=200
    )

    plt.close(fig)

    # 11. Bieu do ket qua qua 10 lan thuc nghiem
    fig, axes = plt.subplots(
        1, 3,
        figsize=(16, 5)
    )

    for ax, metric in zip(axes, METRICS):

        ax.plot(
            metrics_df['run'],
            metrics_df[metric],
            marker='o',
            label='Từng lần chạy'
        )

        ax.axhline(
            metrics_df[metric].mean(),
            linestyle='--',
            label='Trung bình'
        )

        ax.set_title(metric)
        ax.set_xlabel('Lần thực nghiệm')

        ax.set_ylabel(
            '%' if metric == 'MAPE (%)' else 'MW'
        )

        ax.set_xticks(range(1, len(SEEDS) + 1))
        ax.grid(alpha=0.2)
        ax.legend()

    fig.suptitle(
        'Kết quả XGBoost qua 10 lần thực nghiệm'
    )

    fig.tight_layout()

    fig.savefig(
        OUT / 'metrics_10_runs.png',
        dpi=200
    )

    plt.close(fig)

    # 12. Bieu do hop danh gia do on dinh
    fig, axes = plt.subplots(
        1, 3,
        figsize=(12, 5)
    )

    for ax, metric in zip(axes, METRICS):

        ax.boxplot(
            metrics_df[metric].to_numpy(),
            showmeans=True
        )

        ax.set_title(metric)
        ax.set_xticks([1])
        ax.set_xticklabels(['XGBoost'])

        ax.set_ylabel(
            '%' if metric == 'MAPE (%)' else 'MW'
        )

        ax.grid(alpha=0.2)

    fig.suptitle(
        'Phân bố kết quả XGBoost qua 10 lần thực nghiệm'
    )

    fig.tight_layout()

    fig.savefig(
        OUT / 'boxplot_metrics.png',
        dpi=200
    )

    plt.close(fig)

    # 13. Hien thi ket qua tong hop
    print('\n' + '=' * 60)
    print('KET QUA 10 LAN THUC NGHIEM')
    print('=' * 60)

    print(
        metrics_df[
            ['run', 'seed'] + METRICS
        ].to_string(index=False)
    )

    print('\nTHONG KE TONG HOP:')
    print(summary.round(6).to_string())

    print('\nTong thoi gian huan luyen:')
    print(f"{metrics_df['fit_seconds'].sum():.3f} giay")

    print('\nKet qua:', OUT)


if __name__ == '__main__':
    main()
