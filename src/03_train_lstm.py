
# HUY -> train lstm -> tạo ra reports/pred_lstm.csv

import pandas as pd
from utils import load_data, split_time_series, evaluate, save_predictions

import numpy as np
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler
import keras


df = load_data(); train, test = split_time_series(df)

features = [c for c in df.columns if c != 'MW']

X_train = train[features]
y_train = train['MW']
X_test = test[features]

print(f"Train: {len(train):,} dòng")
print(f"Test: {len(test):,} dòng")
print(f"Số đặc trưng: {len(features)}")

LOOKBACK = 24
BATCH_SIZE = 256
EPOCHS = 15

keras.utils.set_random_seed(42)

# Lấy 10% cuối train làm validation
val_start = int(len(train) * 0.9)


# 2. Chuẩn hóa dữ liệu

print("\nĐang chuẩn hóa dữ liệu...")

scaler_X = StandardScaler()
scaler_y = StandardScaler()

# Fit scaler trên phần train, tránh rò rỉ từ validation/test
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


# 3. Tạo chuỗi thời gian cho LSTM

print("\nĐang tạo chuỗi thời gian...")

# Mỗi chuỗi gồm 24 giờ, dự báo MW ở giờ cuối
train_ds = keras.utils.timeseries_dataset_from_array(
    data=X_train_scaled[:val_start],
    targets=y_train_scaled[LOOKBACK - 1:val_start],
    sequence_length=LOOKBACK,
    batch_size=BATCH_SIZE,
    shuffle=False
)

# Validation dùng thêm 23 giờ trước đó làm ngữ cảnh
val_ds = keras.utils.timeseries_dataset_from_array(
    data=X_train_scaled[val_start - LOOKBACK + 1:],
    targets=y_train_scaled[val_start:],
    sequence_length=LOOKBACK,
    batch_size=BATCH_SIZE,
    shuffle=False
)


# 4. Xây dựng mô hình Keras LSTM

print("\nĐang xây dựng mô hình LSTM...")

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


# 5. Huấn luyện mô hình

print("\nBắt đầu huấn luyện LSTM...")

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

print("\nĐã huấn luyện xong mô hình LSTM!")


# 6. Dự báo trên tập test

print("\nĐang dự báo dữ liệu test...")

# Ghép 23 giờ cuối train để dự báo đủ tập test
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

# Đưa kết quả về đơn vị MW
pred = scaler_y.inverse_transform(
    pred_scaled.reshape(-1, 1)
).ravel()

assert len(pred) == len(test), (
    "Số dòng dự báo khác số dòng test!"
)


# 'pred' mảng chứa kết quả dự báo
y_test = test['MW']

# tính metrics và in ra
metrics = evaluate(y_test, pred, 'LSTM')
print(metrics)

# Lưu file
save_predictions(y_test, pred, test.index, 'lstm')


# 7. Lưu metrics và mô hình

pd.DataFrame([metrics]).to_csv(
    'reports/metrics_lstm.csv',
    index=False
)

model.save('reports/model_lstm.keras')


# 8. Vẽ Learning Curve

plt.figure(figsize=(9, 5))

plt.plot(
    history.history['loss'],
    label='Train Loss'
)

plt.plot(
    history.history['val_loss'],
    label='Validation Loss'
)

plt.title('Learning Curve - LSTM')
plt.xlabel('Epoch')
plt.ylabel('MSE (Normalized)')
plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()

plt.savefig(
    'reports/Hinh_LearningCurve_LSTM.png',
    dpi=150
)

plt.close()

print("\n========== HOÀN THÀNH LSTM ==========")
print("Đã lưu các file trong reports/:")
print("1. pred_lstm.csv")
print("2. metrics_lstm.csv")
print("3. Hinh_LearningCurve_LSTM.png")
print("4. model_lstm.keras")