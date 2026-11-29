import time
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from xgboost import XGBRegressor
from sklearn.model_selection import TimeSeriesSplit
from utils import load_data, split_time_series, evaluate, save_predictions
from scipy.stats import norm

# Load dữ liệu
print("Đang load dữ liệu...")
df = load_data()
train, test = split_time_series(df)

# Xác định danh sách features (bỏ cột target 'MW')
features = [c for c in df.columns if c != 'MW']
X_train, y_train = train[features], train['MW']
X_test, y_test = test[features], test['MW']

# chạy 3 SEED (Cấp độ 1)
# ======================
print("\n--- CHẠY 3 SEED ---")
seeds = [42, 123, 2024]
results = []
preds = {}
best_mae = float('inf')

for seed in seeds:
    t0 = time.time()
    model = XGBRegressor(n_estimators=300, max_depth=6, learning_rate=0.05, 
                         subsample=0.8, random_state=seed, n_jobs=-1)
    model.fit(X_train, y_train)
    elapsed = time.time() - t0
    
    pred = model.predict(X_test)
    preds[seed] = pred

    metrics = evaluate(y_test, pred, f'XGBoost_seed{seed}')
    metrics['Time (s)'] = round(elapsed, 2)
    results.append(metrics)
    
    # Lưu lại model tốt nhất để vẽ learning curve
    if metrics['MAE'] < best_mae:
        best_mae = metrics['MAE']
        best_seed = seed
        best_model = model

# In bảng kết quả
df_results = pd.DataFrame(results)
print(df_results.to_string(index=False))
print(f"\nTrung bình MAE: {df_results['MAE'].mean():.2f} ± {df_results['MAE'].std():.2f}")

# Lưu prediction của seed tốt nhất để so sánh
save_predictions(y_test, preds[42], X_test.index, 'xgboost')
df_results.to_csv('reports/metrics_xgboost.csv', index=False)

# LEARNING CURVE (Cấp độ 2A)
# ===================
print("\n--- VẼ LEARNING CURVE ---")
# Train lại với eval_set để lấy lịch sử
model_lc = XGBRegressor(n_estimators=300, max_depth=6, learning_rate=0.05, eval_metric='rmse', random_state=42, n_jobs=-1)

v = int(len(train) * 0.9)
model_lc.fit(
    X_train.iloc[:v], y_train.iloc[:v],
    eval_set=[(X_train.iloc[:v], y_train.iloc[:v]),
              (X_train.iloc[v:], y_train.iloc[v:])], 
    verbose=False
)
results_lc = model_lc.evals_result()

plt.figure(figsize=(10, 5))
plt.plot(results_lc['validation_0']['rmse'], label='Train RMSE')
plt.plot(results_lc['validation_1']['rmse'], label='Validation RMSE')
plt.title('Learning Curve - XGBoost')
plt.xlabel('Boosting Round')
plt.ylabel('RMSE')
plt.legend()
plt.grid(True, linestyle='--', alpha=0.5)
plt.tight_layout()
plt.savefig('reports/Hinh_LearningCurve_XGB.png', dpi=150)
plt.close()
print("Đã lưu hình: reports/Hinh_LearningCurve_XGB.png")

# TIMESERIES SPLIT (Cấp độ 2D)
# =================
print("\n--- CROSS-VALIDATION (TimeSeriesSplit 5 Fold) ---")
tscv = TimeSeriesSplit(n_splits=5)
fold_maes = []

for fold, (train_idx, test_idx) in enumerate(tscv.split(df)):
    tr, te = df.iloc[train_idx], df.iloc[test_idx]
    m = XGBRegressor(n_estimators=300, max_depth=6, learning_rate=0.05, random_state=42, n_jobs=-1)
    m.fit(tr[features], tr['MW'])
    pred = m.predict(te[features])
    
    mae = evaluate(te['MW'], pred)['MAE']
    fold_maes.append(mae)
    print(f"Fold {fold+1}: MAE = {mae:.2f}")

pd.DataFrame({'fold': range(1,6), 'MAE': fold_maes}).to_csv('reports/cv_xgboost.csv', index=False)
print(f"\nTrung bình 5 Fold: {np.mean(fold_maes):.2f} ± {np.std(fold_maes):.2f}")