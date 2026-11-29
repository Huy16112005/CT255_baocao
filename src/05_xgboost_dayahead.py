import pandas as pd
import numpy as np
from xgboost import XGBRegressor
from utils import load_data, evaluate

print("Đang tạo đặc trưng dự báo Day-ahead (trước 24 giờ)...")
df = load_data()

# Bỏ mọi đặc trưng có chứa thông tin của giờ liền trước (lag_1, rolling_* dùng shift(1))
roll = ['rolling_mean_24', 'rolling_mean_168', 'rolling_std_24', 'rolling_std_168']
calendar_features = [c for c in df.columns
                     if c not in ['MW', 'lag_1', 'lag_24', 'lag_168'] + roll]

df_dayahead = df[calendar_features].copy()

# Đặc trưng trễ và cửa sổ trượt dịch chuyển ít nhất 24 giờ
df_dayahead['d_lag_24']  = df['MW'].shift(24)
df_dayahead['d_lag_48']  = df['MW'].shift(48)
df_dayahead['d_lag_168'] = df['MW'].shift(168)
df_dayahead['d_roll_mean_168'] = df['MW'].shift(24).rolling(168).mean()
df_dayahead['MW'] = df['MW']

# Cắt train/test đúng điểm 80/20 của bản 1 giờ, rồi bỏ NaN
n = int(len(df) * 0.8)
train = df_dayahead.iloc[:n].dropna()
test  = df_dayahead.iloc[n:]
assert test.isna().sum().sum() == 0, "Test còn NaN!"
assert len(test) == len(df) - n

features_dayahead = [c for c in df_dayahead.columns if c != 'MW']
X_train, y_train = train[features_dayahead], train['MW']
X_test,  y_test  = test[features_dayahead],  test['MW']
print(f"Train: {len(train):,} | Test: {len(test):,} | Số đặc trưng: {len(features_dayahead)}")

print("Đang huấn luyện mô hình XGBoost Day-ahead...")
model_da = XGBRegressor(n_estimators=300, max_depth=6, learning_rate=0.05,
                        random_state=42, n_jobs=-1)
model_da.fit(X_train, y_train)

pred_da = model_da.predict(X_test)
metrics_da = evaluate(y_test, pred_da, 'XGBoost (Day-ahead)')

# Lưu
from utils import save_predictions
save_predictions(y_test, pred_da, test.index, 'xgboost_dayahead')
pd.DataFrame([metrics_da]).to_csv('reports/metrics_xgboost_dayahead.csv', index=False)

# So sánh với bản dự báo 1 giờ và với Naive 24h
print("\n--- SO SÁNH: TRƯỚC 1 GIỜ vs DAY-AHEAD vs NAIVE 24h ---")
try:
    d1 = pd.read_csv('reports/pred_xgboost.csv', index_col=0, parse_dates=True)
    assert len(d1) == len(test) and (d1.index == test.index).all(), "Hai tập test không khớp!"
    metrics_1h = evaluate(d1['y_true'], d1['y_pred'], 'XGBoost (Trước 1 giờ)')
    metrics_nv = evaluate(y_test, df['MW'].shift(24).iloc[n:], 'Naive 24h')
    print(pd.DataFrame([metrics_1h, metrics_da, metrics_nv]).to_string(index=False))
    print(f"\nMAE tăng từ {metrics_1h['MAE']:.1f} lên {metrics_da['MAE']:.1f} MW "
          f"khi không còn thông tin của giờ liền trước.")
except FileNotFoundError:
    print(pd.DataFrame([metrics_da]).to_string(index=False))
    print("(Hãy chạy 01_train_xgboost.py trước để có số liệu bản 1 giờ.)")