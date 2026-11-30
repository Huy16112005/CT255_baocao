"""CT255 - SARIMA fixed configuration, held-out test evaluation."""
from pathlib import Path
import time
import warnings
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from statsmodels.tsa.statespace.sarimax import SARIMAX
from _tuning_shared import evaluate, eligible_mask, TEST_START

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / 'data/processed/pjme_features.csv'
OUT = ROOT / 'reports/test_tuned_official/sarima'


def main():
    # 1. Doc va kiem tra du lieu
    df = pd.read_csv(DATA, index_col=0, parse_dates=True)

    if (
        not df.index.is_monotonic_increasing
        or df.index.has_duplicates
        or df.isna().any().any()
    ):
        raise ValueError('Du lieu khong hop le')

    # 2. Chia du lieu theo ty le 80/20
    n = int((df.index < TEST_START).sum())
    w = 8760

    train = df.iloc[:n]
    test = df.iloc[n:]
    assert len(test) == 29045 and test.index[0] == TEST_START
    train_valid = eligible_mask(train.index)
    test_valid = eligible_mask(test.index, evaluation=True)
    assert int(test_valid.sum()) == 29039
    print("Eligible Train targets:", int(train_valid.sum()))
    print("Eligible Test targets:", int(test_valid.sum()))

    y = train['MW'].iloc[-w:].asfreq('h')
    seg = pd.concat([y, test['MW']]).asfreq('h')

    if (
        len(y) != w
        or seg.isna().any()
        or len(seg) != w + len(test)
    ):
        raise ValueError(
            'Chuoi du lieu thieu gio hoac khong lien tuc'
        )

    fit_valid = eligible_mask(y.index)
    y = y.where(fit_valid)
    seg = pd.concat([y, test['MW'].where(test_valid)]).asfreq('h')
    print("Eligible SARIMA fit targets:", int(fit_valid.sum()))

    # 3. Tao thu muc luu ket qua
    OUT.mkdir(parents=True, exist_ok=True)

    if (OUT / 'metrics_sarima.csv').exists():
        raise FileExistsError(
            'Da co ket qua. Hay sao luu truoc khi chay lai.'
        )

    print(
        f'Train: {len(train)} | '
        f'Fit: {len(y)} | Test: {len(test)}',
        flush=True
    )

    print(
        f'Fit: {y.index[0]} -> {y.index[-1]} | '
        f'Test: {test.index[0]} -> {test.index[-1]}',
        flush=True
    )

    # 4. Huan luyen SARIMA voi cau hinh da toi uu
    print('Dang huan luyen SARIMA...', flush=True)

    t = time.monotonic()

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always')

        fit = SARIMAX(
            y,
            order=(2, 0, 1),
            seasonal_order=(1, 0, 1, 24),
            trend='c',
            enforce_stationarity=False,
            enforce_invertibility=False
        ).fit(
            disp=False,
            maxiter=200
        )

    fit_seconds = time.monotonic() - t
    if not fit.mle_retvals.get('converged', False):
        raise RuntimeError('SARIMA did not converge; no official metrics saved.')

    # 5. Du bao truoc mot gio tren tap Test
    print('Dang du bao mot buoc...', flush=True)

    t = time.monotonic()

    pred = fit.apply(
        seg,
        refit=False
    ).get_prediction(
        start=w,
        end=len(seg) - 1,
        dynamic=False
    ).predicted_mean

    predict_seconds = time.monotonic() - t

    if not pred.index.equals(test.index):
        raise ValueError(
            'Moc thoi gian du bao khong khop Test'
        )

    # 6. Tinh cac chi so danh gia
    actual = test['MW'].to_numpy()
    predicted = pred.to_numpy()

    metrics = evaluate(actual, predicted, eligible=test_valid)
    error = actual - predicted

    # 7. Luu gia tri du bao va sai so
    result = pd.DataFrame({
        'Datetime': test.index,
        'actual_MW': actual,
        'eligible_evaluation': test_valid,
        'predicted_MW': predicted,
        'error_MW': error,
        'absolute_error_MW': np.abs(error),
        'squared_error_MW2': error ** 2
    })

    result.to_csv(
        OUT / 'pred_sarima.csv',
        index=False
    )

    # 8. Luu ket qua danh gia va thong tin huan luyen
    row = dict(
        model='SARIMA',
        order='(2,0,1)',
        seasonal_order='(1,0,1,24)',
        trend='c',
        maxiter=200,
        enforce_stationarity=False,
        enforce_invertibility=False,
        train_rows=len(train),
        fit_hours=w,
        test_rows=len(test),
        eligible_train_rows=int(train_valid.sum()),
        eligible_fit_rows=int(fit_valid.sum()),
        eligible_test_rows=int(test_valid.sum()),
        fit_start=str(y.index[0]),
        fit_end=str(y.index[-1]),
        test_start=str(test.index[0]),
        test_end=str(test.index[-1]),
        converged=bool(
            fit.mle_retvals.get('converged', False)
        ),
        iterations=fit.mle_retvals.get('iterations'),
        fit_seconds=fit_seconds,
        predict_seconds=predict_seconds,
        warnings=' | '.join(
            str(x.message) for x in caught
        ),
        **metrics
    )

    pd.DataFrame([row]).to_csv(
        OUT / 'metrics_sarima.csv',
        index=False
    )

    (OUT / 'model_summary.txt').write_text(
        str(fit.summary()),
        encoding='utf-8'
    )

    # 9. Ve bieu do thuc te va du bao trong 7 ngay cuoi
    week = result.tail(168)

    fig, ax = plt.subplots(figsize=(13, 5))

    ax.plot(
        week.Datetime,
        week.actual_MW,
        label='Thực tế'
    )

    ax.plot(
        week.Datetime,
        week.predicted_MW,
        label='Dự báo SARIMA',
        linestyle='--'
    )

    ax.set(
        ylabel='Phụ tải (MW)',
        xlabel='Thời gian',
        title='Phụ tải thực tế và dự báo trong 7 ngày cuối tập Test'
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

    # 10. Ve bieu do phan bo sai so
    fig, ax = plt.subplots(figsize=(9, 5))

    ax.hist(error[test_valid], bins=60)
    ax.axvline(0, linestyle='--')

    ax.set(
        xlabel='Sai số thực tế - dự báo (MW)',
        ylabel='Tần số',
        title='Phân bố sai số dự báo SARIMA trên tập Test'
    )

    fig.tight_layout()

    fig.savefig(
        OUT / 'error_distribution.png',
        dpi=200
    )

    plt.close(fig)

    # 11. Hien thi ket qua
    print(pd.Series(row).to_string())
    print('Ket qua:', OUT)

    if not row['converged']:
        print(
            'CANH BAO: Mo hinh chua hoi tu; '
            'can ghi nhan khi bao cao.'
        )


if __name__ == '__main__':
    main()
