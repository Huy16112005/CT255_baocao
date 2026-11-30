"""
CT255 - Thuc nghiem LSTM sau toi uu sieu tham so.
Chay 10 lan voi random seed tu 1 den 10.
"""

import os
import importlib.util

if importlib.util.find_spec("tensorflow") is None:
    os.environ.setdefault("KERAS_BACKEND", "torch")

os.environ.setdefault("OMP_NUM_THREADS", "2")

from pathlib import Path
import time
import gc
import numpy as np
import pandas as pd
import matplotlib

matplotlib.use('Agg')

import matplotlib.pyplot as plt
import keras

from sklearn.preprocessing import StandardScaler
from _tuning_shared import evaluate, eligible_mask, TEST_START


ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / 'data/processed/pjme_features.csv'
OUT = ROOT / 'reports/test_tuned_official/lstm'

SEEDS = list(range(1, 11))
METRICS = ['MAE', 'RMSE', 'MAPE (%)']

CONFIG = {
    'lookback': 24,
    'units': 16,
    'dense_units': 8,
    'learning_rate': 0.001,
    'batch_size': 64,
    'dropout': 0.0,
    'max_epochs': 15,
    'patience': 3
}

LOOKBACK = CONFIG['lookback']


# 1. Ham tao cua so thoi gian
def make_windows(x):

    return (
        np.lib.stride_tricks.sliding_window_view(
            x,
            LOOKBACK,
            axis=0
        )
        .transpose(0, 2, 1)
        .copy()
    )


# 2. Ham xay dung mo hinh LSTM
def build_model(n_features):

    model = keras.Sequential([
        keras.layers.Input(
            shape=(LOOKBACK, n_features)
        ),

        keras.layers.LSTM(
            CONFIG['units'],
            activation='tanh',
            recurrent_activation='sigmoid',
            dropout=CONFIG['dropout'],
            recurrent_dropout=0.0
        ),

        keras.layers.Dense(
            CONFIG['dense_units'],
            activation='relu'
        ),

        keras.layers.Dense(1)
    ])

    model.compile(
        optimizer=keras.optimizers.Adam(
            learning_rate=CONFIG['learning_rate']
        ),
        loss='mse'
    )

    return model


def main():

    # 3. Doc va kiem tra du lieu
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

    features = [
        col for col in df.columns
        if col != 'MW'
    ]

    if len(features) != 18:
        raise ValueError('So dac trung khong bang 18')

    # 4. Chia Train / Validation / Test
    train_end = int((df.index < TEST_START).sum())
    val_n = int(train_end * 0.1)

    train = df.iloc[:train_end - val_n]
    val = df.iloc[train_end - val_n:train_end]
    test = df.iloc[train_end:]
    assert len(test) == 29045 and test.index[0] == TEST_START
    train_valid = eligible_mask(train.index)
    test_valid = eligible_mask(test.index, evaluation=True)
    assert int(test_valid.sum()) == 29039
    print("Eligible Train targets:", int(train_valid.sum()))
    print("Eligible Test targets:", int(test_valid.sum()))

    print(f'Tong so quan sat: {len(df)}')
    print(f'Train ban dau: {train_end}')
    print(f'Train thuc te: {len(train)}')
    print(f'Validation: {len(val)}')
    print(f'Test: {len(test)}')
    print(f'So dac trung: {len(features)}')

    print(f'Train: {train.index[0]} -> {train.index[-1]}')
    print(f'Validation: {val.index[0]} -> {val.index[-1]}')
    print(f'Test: {test.index[0]} -> {test.index[-1]}')

    print(f'Cau hinh: {CONFIG}')
    print(f'Random seeds: {SEEDS}')
    print(f'Keras backend: {keras.backend.backend()}')

    # 5. Tao thu muc ket qua
    OUT.mkdir(parents=True, exist_ok=True)

    if any(OUT.iterdir()):
        raise FileExistsError(
            'Thu muc da co ket qua. '
            'Hay sao luu truoc khi chay lai.'
        )

    # 6. Chuan hoa du lieu
    # Chi fit scaler tren tap Train
    scaler_x = StandardScaler()
    scaler_y = StandardScaler()
    val_valid = eligible_mask(val.index)
    print('Eligible Validation targets:', int(val_valid.sum()))

    xtr = scaler_x.fit_transform(
        train[features]
    ).astype(np.float32)

    scaler_y.fit(train.loc[train_valid, ['MW']])
    ytr = scaler_y.transform(train[['MW']]).astype(np.float32).ravel()

    xval = scaler_x.transform(
        val[features]
    ).astype(np.float32)

    yval = scaler_y.transform(
        val[['MW']]
    ).astype(np.float32).ravel()

    xtest = scaler_x.transform(
        test[features]
    ).astype(np.float32)

    actual = test['MW'].to_numpy()

    # 7. Tao chuoi dau vao 24 gio
    X_train = make_windows(xtr)
    y_train = ytr[LOOKBACK - 1:]

    # Bo sung 23 gio cuoi Train cho Validation
    val_context = np.concatenate([
        xtr[-(LOOKBACK - 1):],
        xval
    ], axis=0)

    X_val = make_windows(val_context)
    y_val = yval

    # Bo sung 23 gio cuoi Validation cho Test
    test_context = np.concatenate([
        xval[-(LOOKBACK - 1):],
        xtest
    ], axis=0)

    X_test = make_windows(test_context)

    assert len(X_train) == len(y_train)
    assert len(X_val) == len(y_val)
    assert len(X_test) == len(actual)
    window_valid = train_valid[LOOKBACK - 1:]
    X_train = X_train[window_valid]
    y_train = y_train[window_valid]
    X_val = X_val[val_valid]
    y_val = y_val[val_valid]

    print('\nKich thuoc du lieu LSTM:')
    print('X_train:', X_train.shape)
    print('y_train:', y_train.shape)
    print('X_val:', X_val.shape)
    print('y_val:', y_val.shape)
    print('X_test:', X_test.shape)

    rows = []

    predictions = pd.DataFrame({
        'Datetime': test.index,
        'actual_MW': actual,
        'eligible_evaluation': test_valid
    })

    # 8. Thuc nghiem 10 lan
    for run, seed in enumerate(SEEDS, start=1):

        print('\n' + '=' * 60)
        print(f'Lan {run}/{len(SEEDS)} - Random seed: {seed}')
        print('=' * 60)

        # Xoa trang thai mo hinh cu
        keras.backend.clear_session()
        gc.collect()

        # Thiet lap random seed
        keras.utils.set_random_seed(seed)

        model = build_model(len(features))

        if run == 1:

            model.summary()

            with open(
                OUT / 'model_summary.txt',
                'w',
                encoding='utf-8'
            ) as f:

                model.summary(
                    print_fn=lambda line: f.write(
                        line + '\n'
                    )
                )

        # Early Stopping chi dua tren Validation
        early_stopping = keras.callbacks.EarlyStopping(
            monitor='val_loss',
            patience=CONFIG['patience'],
            restore_best_weights=True,
            mode='min'
        )

        # 9. Huan luyen mo hinh
        print('Dang huan luyen...', flush=True)

        t = time.monotonic()

        history = model.fit(
            X_train,
            y_train,
            validation_data=(X_val, y_val),
            epochs=CONFIG['max_epochs'],
            batch_size=CONFIG['batch_size'],
            callbacks=[early_stopping],
            shuffle=True,
            verbose=2
        )

        fit_seconds = time.monotonic() - t

        epochs_run = len(history.history['loss'])

        best_epoch = int(
            np.argmin(history.history['val_loss']) + 1
        )

        best_val_loss = float(
            np.min(history.history['val_loss'])
        )

        # Luu lich su huan luyen
        history_df = pd.DataFrame(history.history)

        history_df.insert(
            0,
            'epoch',
            range(1, epochs_run + 1)
        )

        history_df.to_csv(
            OUT / f'history_lstm_seed_{seed}.csv',
            index=False
        )

        # 10. Du bao tren tap Test
        print('Dang du bao...', flush=True)

        t = time.monotonic()

        pred_scaled = model.predict(
            X_test,
            batch_size=CONFIG['batch_size'],
            verbose=0
        )

        pred = scaler_y.inverse_transform(
            pred_scaled.reshape(-1, 1)
        ).ravel()

        predict_seconds = time.monotonic() - t

        # 11. Tinh cac do do danh gia
        metrics = evaluate(actual, pred, eligible=test_valid)
        error = actual - pred

        row = {
            'model': 'LSTM',
            'run': run,
            'seed': seed,
            **CONFIG,
            'train_rows': len(train),
            'val_rows': len(val),
            'test_rows': len(test),
            'eligible_train_rows': int(train_valid.sum()),
            'eligible_test_rows': int(test_valid.sum()),
            'eligible_val_rows': int(val_valid.sum()),
            'train_windows': len(X_train),
            'n_features': len(features),
            'epochs_run': epochs_run,
            'best_epoch': best_epoch,
            'best_val_loss': best_val_loss,
            'fit_seconds': fit_seconds,
            'predict_seconds': predict_seconds,
            **metrics
        }

        rows.append(row)

        # 12. Luu du bao va sai so tung lan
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
            OUT / f'pred_lstm_seed_{seed}.csv',
            index=False
        )

        predictions[f'pred_seed_{seed}'] = pred

        # Cap nhat ket qua sau moi lan
        pd.DataFrame(rows).to_csv(
            OUT / 'metrics_lstm.csv',
            index=False
        )

        print(f"MAE: {metrics['MAE']:.6f} MW")
        print(f"RMSE: {metrics['RMSE']:.6f} MW")
        print(f"MAPE: {metrics['MAPE (%)']:.6f}%")

        print(f'Epochs da chay: {epochs_run}')
        print(f'Epoch tot nhat: {best_epoch}')
        print(f'Huan luyen: {fit_seconds:.3f} giay')
        print(f'Du bao: {predict_seconds:.3f} giay')

        del model
        del history
        gc.collect()

    # 13. Tong hop ket qua 10 lan
    metrics_df = pd.DataFrame(rows)

    summary = metrics_df[
        METRICS + [
            'fit_seconds',
            'predict_seconds',
            'epochs_run',
            'best_epoch'
        ]
    ].agg([
        'mean',
        'std',
        'min',
        'max',
        'median'
    ]).T

    summary.index.name = 'metric'

    summary.to_csv(
        OUT / 'summary_lstm.csv'
    )

    predictions.to_csv(
        OUT / 'pred_lstm_all_runs.csv',
        index=False
    )

    # 14. Chon seed dai dien
    representative_seed = SEEDS[0]

    representative = pd.read_csv(
        OUT / f'pred_lstm_seed_{representative_seed}.csv',
        parse_dates=['Datetime']
    )

    # 15. Bieu do thuc te va du bao 7 ngay cuoi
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
        label='Dự báo LSTM'
    )

    ax.set(
        xlabel='Thời gian',
        ylabel='Phụ tải (MW)',
        title=(
            'Phụ tải thực tế và dự báo LSTM '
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

    # 16. Bieu do phan bo sai so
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
            'Phân bố sai số dự báo LSTM '
            f'trên tập Test (seed {representative_seed})'
        )
    )

    fig.tight_layout()

    fig.savefig(
        OUT / 'error_distribution.png',
        dpi=200
    )

    plt.close(fig)

    # 17. Bieu do ket qua 10 lan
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
        'Kết quả LSTM qua 10 lần thực nghiệm'
    )

    fig.tight_layout()

    fig.savefig(
        OUT / 'metrics_10_runs.png',
        dpi=200
    )

    plt.close(fig)

    # 18. Bieu do Boxplot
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
        ax.set_xticklabels(['LSTM'])

        ax.set_ylabel(
            '%' if metric == 'MAPE (%)' else 'MW'
        )

        ax.grid(alpha=0.2)

    fig.suptitle(
        'Phân bố kết quả LSTM qua 10 lần thực nghiệm'
    )

    fig.tight_layout()

    fig.savefig(
        OUT / 'boxplot_metrics.png',
        dpi=200
    )

    plt.close(fig)

    # 19. Bieu do Learning Curve cua seed 1
    history_rep = pd.read_csv(
        OUT / f'history_lstm_seed_{representative_seed}.csv'
    )

    best_epoch_rep = int(
        history_rep.loc[
            history_rep['val_loss'].idxmin(),
            'epoch'
        ]
    )

    fig, ax = plt.subplots(figsize=(9, 5))

    ax.plot(
        history_rep['epoch'],
        history_rep['loss'],
        marker='o',
        label='Training Loss'
    )

    ax.plot(
        history_rep['epoch'],
        history_rep['val_loss'],
        marker='s',
        label='Validation Loss'
    )

    ax.axvline(
        best_epoch_rep,
        linestyle='--',
        color='gray',
        label=f'Best epoch: {best_epoch_rep}'
    )

    ax.set(
        xlabel='Epoch',
        ylabel='MSE Loss (dữ liệu chuẩn hóa)',
        title=(
            'Đường cong học tập của mô hình LSTM '
            f'(seed {representative_seed})'
        )
    )

    ax.set_xticks(history_rep['epoch'])
    ax.legend()
    ax.grid(alpha=0.2)

    fig.tight_layout()

    fig.savefig(
        OUT / 'learning_curve.png',
        dpi=200
    )

    plt.close(fig)

    # 20. Hien thi ket qua tong hop
    print('\n' + '=' * 60)
    print('KET QUA 10 LAN THUC NGHIEM')
    print('=' * 60)

    print(
        metrics_df[
            [
                'run',
                'seed',
                'epochs_run',
                'best_epoch'
            ] + METRICS
        ].to_string(index=False)
    )

    print('\nTHONG KE TONG HOP:')
    print(summary.round(6).to_string())

    print('\nTong thoi gian huan luyen:')
    print(f"{metrics_df['fit_seconds'].sum():.3f} giay")

    print('\nKet qua:', OUT)


if __name__ == '__main__':
    main()
