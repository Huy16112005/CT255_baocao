
# So sanh LSTM tren dataset PJME goc va PJME mo rong thoi tiet

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import keras

from sklearn.preprocessing import StandardScaler
from utils import split_time_series, evaluate, save_predictions


# 1. Doc hai bo du lieu

print("Dang doc du lieu...")

df_base = pd.read_csv(
    'data/processed/pjme_features.csv',
    index_col=0,
    parse_dates=True
)

df_weather = pd.read_csv(
    'data/processed/pjme_features_weather.csv',
    index_col=0,
    parse_dates=True
)

# Chi giu cac moc thoi gian xuat hien trong ca hai bo du lieu
common_index = df_base.index.intersection(
    df_weather.index
).sort_values()

df_base = df_base.loc[common_index].copy()
df_weather = df_weather.loc[common_index].copy()

# Kiem tra gia tri muc tieu MW co giong nhau khong
assert np.allclose(
    df_base['MW'].to_numpy(),
    df_weather['MW'].to_numpy()
), "Gia tri MW giua hai dataset khong khop!"

print(f"So moc thoi gian chung: {len(common_index):,}")
print("Hai bo du lieu da duoc can chinh cung moc thoi gian.")


# 2. Cau hinh chung

LOOKBACK = 24
BATCH_SIZE = 256
EPOCHS = 15
SEED = 42

os.makedirs('reports', exist_ok=True)


# 3. Ham huan luyen va danh gia LSTM

def train_lstm(df, dataset_name, file_name):

    print("\n" + "=" * 60)
    print(f"HUAN LUYEN LSTM: {dataset_name}")
    print("=" * 60)

    # Chia train/test theo thu tu thoi gian
    train, test = split_time_series(df)

    features = [c for c in df.columns if c != 'MW']

    X_train = train[features]
    y_train = train['MW']
    X_test = test[features]

    print(f"Train: {len(train):,} dong")
    print(f"Test: {len(test):,} dong")
    print(f"So dac trung: {len(features)}")

    # Lay 10% cuoi train lam validation
    val_start = int(len(train) * 0.9)

    # 4. Chuan hoa du lieu
    print("\nDang chuan hoa du lieu...")

    scaler_X = StandardScaler()
    scaler_y = StandardScaler()

    scaler_X.fit(X_train.iloc[:val_start])

    scaler_y.fit(
        y_train.iloc[:val_start].to_numpy().reshape(-1, 1)
    )

    X_train_scaled = scaler_X.transform(
        X_train
    ).astype('float32')

    X_test_scaled = scaler_X.transform(
        X_test
    ).astype('float32')

    y_train_scaled = scaler_y.transform(
        y_train.to_numpy().reshape(-1, 1)
    ).ravel().astype('float32')

    # 5. Tao chuoi thoi gian
    print("\nDang tao chuoi thoi gian...")

    train_ds = keras.utils.timeseries_dataset_from_array(
        data=X_train_scaled[:val_start],
        targets=y_train_scaled[LOOKBACK - 1:val_start],
        sequence_length=LOOKBACK,
        batch_size=BATCH_SIZE,
        shuffle=False
    )

    val_ds = keras.utils.timeseries_dataset_from_array(
        data=X_train_scaled[val_start - LOOKBACK + 1:],
        targets=y_train_scaled[val_start:],
        sequence_length=LOOKBACK,
        batch_size=BATCH_SIZE,
        shuffle=False
    )

    # 6. Xay dung mo hinh LSTM
    keras.backend.clear_session()
    keras.utils.set_random_seed(SEED)

    print("\nDang xay dung mo hinh LSTM...")

    model = keras.Sequential([
        keras.layers.Input(
            shape=(LOOKBACK, len(features))
        ),
        keras.layers.LSTM(32),
        keras.layers.Dense(16, activation='relu'),
        keras.layers.Dense(1)
    ])

    model.compile(
        optimizer=keras.optimizers.Adam(
            learning_rate=0.001
        ),
        loss='mse'
    )

    model.summary()

    # 7. Huan luyen
    print("\nBat dau huan luyen...")

    early_stopping = keras.callbacks.EarlyStopping(
        monitor='val_loss',
        patience=3,
        restore_best_weights=True
    )

    history = model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=EPOCHS,
        callbacks=[early_stopping],
        verbose=1
    )

    print("\nDa huan luyen xong!")

    # 8. Du bao tren tap test
    print("\nDang du bao tap test...")

    X_test_context = np.concatenate([
        X_train_scaled[-(LOOKBACK - 1):],
        X_test_scaled
    ], axis=0)

    test_ds = keras.utils.timeseries_dataset_from_array(
        data=X_test_context,
        targets=None,
        sequence_length=LOOKBACK,
        batch_size=BATCH_SIZE,
        shuffle=False
    )

    pred_scaled = model.predict(test_ds, verbose=1)

    pred = scaler_y.inverse_transform(
        pred_scaled.reshape(-1, 1)
    ).ravel()

    assert len(pred) == len(test), (
        "So dong du bao khac so dong test!"
    )

    # 9. Danh gia mo hinh
    y_test = test['MW']

    metrics = evaluate(
        y_test,
        pred,
        dataset_name
    )

    print("\nKet qua danh gia:")
    print(metrics)

    # Luu du bao
    save_predictions(
        y_test,
        pred,
        test.index,
        file_name
    )

    # Luu mo hinh
    model.save(
        f'reports/model_{file_name}.keras'
    )

    # Luu learning curve
    plt.figure(figsize=(9, 5))

    plt.plot(
        history.history['loss'],
        label='Train Loss'
    )

    plt.plot(
        history.history['val_loss'],
        label='Validation Loss'
    )

    plt.title(f'Learning Curve - {dataset_name}')
    plt.xlabel('Epoch')
    plt.ylabel('MSE (Normalized)')
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()

    plt.savefig(
        f'reports/LearningCurve_{file_name}.png',
        dpi=150
    )

    plt.close()

    return metrics


# 10. Huan luyen hai mo hinh

results = []

# Mo hinh 1: PJME goc
results.append(
    train_lstm(
        df_base,
        'LSTM_PJME_goc',
        'lstm_pjme_goc'
    )
)

# Mo hinh 2: PJME ket hop thoi tiet
results.append(
    train_lstm(
        df_weather,
        'LSTM_PJME_thoi_tiet',
        'lstm_pjme_thoi_tiet'
    )
)


# 11. Tong hop va luu ket qua

result_df = pd.DataFrame(results)

result_df.to_csv(
    'reports/lstm_weather_comparison.csv',
    index=False
)

print("\n" + "=" * 60)
print("KET QUA SO SANH LSTM")
print("=" * 60)

print(
    result_df.to_string(index=False)
)

print("\nDa luu ket qua vao reports/lstm_weather_comparison.csv")

print("\n========== HOAN THANH SO SANH LSTM ==========")
