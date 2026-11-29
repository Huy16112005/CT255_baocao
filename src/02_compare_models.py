# src/02_compare_models.py
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from scipy.stats import norm
from xgboost import XGBRegressor
from utils import load_data, split_time_series, evaluate

df = load_data()
train, test = split_time_series(df)
features = [c for c in df.columns if c != 'MW']

# ABLATION STUDY (Cấp độ 2C)
# ===============
print("\n--- ABLATION STUDY (Đo lường đóng góp đặc trưng) ---")
cal   = ['hour','dayofweek','month','is_weekend']
cyc   = cal + ['hour_sin','hour_cos','month_sin','month_cos','dow_sin','dow_cos']
hol   = cyc + ['is_holiday']
lag   = hol + ['lag_1','lag_24','lag_168']
full  = [c for c in df.columns if c != 'MW']
feature_groups = {
    '1. Lịch': cal, '2. + Chu kỳ': cyc, '3. + Ngày lễ': hol,
    '4. + Lag': lag, '5. + Rolling (đầy đủ)': full,
    '6. Chỉ lag (không lịch)': ['lag_1','lag_24','lag_168'],
}

ablation_results = []
for name, feats in feature_groups.items():
    # Kiểm tra các cột có tồn tại trong dữ liệu hay chưa
    assert all(f in df.columns for f in feats), f"Lỗi: Nhóm '{name}' chứa đặc trưng không có trong DataFrame!"
    m = XGBRegressor(n_estimators=300, max_depth=6, learning_rate=0.05, random_state=42, n_jobs=-1)
    m.fit(train[feats], train['MW'])
    pred = m.predict(test[feats])
    mae = evaluate(test['MW'], pred)['MAE']
    ablation_results.append({'Nhóm đặc trưng': name, 'Số features': len(feats), 'MAE': mae})

df_ablation = pd.DataFrame(ablation_results)
print(df_ablation.to_string(index=False))
df_ablation.to_csv('reports/ablation_result.csv', index=False)


# phtich sai số & DM TEST (Cấp độ 3)
# ============
print("\n--- PHÂN TÍCH SAI SỐ & DM TEST ---")
# Đọc kết quả dự báo
try:
    # Đọc kết quả kèm index thời gian và tự động ép kiểu ngày tháng (parse_dates=True)
    df_xgb = pd.read_csv('reports/pred_xgboost.csv', index_col=0, parse_dates=True)
    df_lstm = pd.read_csv('reports/pred_lstm.csv', index_col=0, parse_dates=True)
    df_sarima = pd.read_csv('reports/pred_sarima.csv', index_col=0, parse_dates=True)
    
    y_test = df_xgb['y_true'].values
    pred_xgb = df_xgb['y_pred'].values
    pred_lstm = df_lstm['y_pred'].values
    pred_sarima = df_sarima['y_pred'].values
    
    # Kiểm tra đồng bộ kích thước dữ liệu kết quả
    if not (len(y_test) == len(pred_lstm) == len(pred_sarima) == len(test)):
        print("Cảnh báo: Kích thước dòng giữa tập test thực tế và file kết quả 03 và 04 không khớp nhau!")
    # Đánh giá các mô hình cơ sở (Naive)
    for name, col in [('Naive 24h','lag_24'), ('Naive 168h','lag_168')]:
        print(f"--- Đánh giá {name} ---")
        print(evaluate(test['MW'], test[col], name))

    # Hàm DM Test
    def dm_test(y, p1, p2, max_lag=24):
        d = ((y-p1)**2 - (y-p2)**2); n = len(d); dc = d - d.mean()
        var = np.sum(dc**2)/n
        for k in range(1, max_lag+1):
            var += 2*(1-k/(max_lag+1))*np.sum(dc[k:]*dc[:-k])/n
        stat = d.mean()/np.sqrt(var/n)
        return stat, 2*(1-norm.cdf(abs(stat)))

    # So sánh XGB vs LSTM
    dm_xgb_lstm, p_xgb_lstm = dm_test(y_test, pred_xgb, pred_lstm)
    print(f"XGBoost vs LSTM: p-value = {p_xgb_lstm:.4f} -> {'CÓ ý nghĩa' if p_xgb_lstm < 0.05 else 'KHÔNG ý nghĩa'}")

    # So sánh XGB vs SARIMA
    dm_xgb_sarima, p_xgb_sarima = dm_test(y_test, pred_xgb, pred_sarima)
    print(f"XGBoost vs SARIMA: p-value = {p_xgb_sarima:.4f} -> {'CÓ ý nghĩa' if p_xgb_sarima < 0.05 else 'KHÔNG ý nghĩa'}")

    # Vẽ MAE theo giờ
    # Tạo DataFrame chứa index thời gian của tập test
    df_err = pd.DataFrame({
        'xgb_ae': np.abs(y_test - pred_xgb),
        'lstm_ae': np.abs(y_test - pred_lstm),
        'sarima_ae': np.abs(y_test - pred_sarima)
    }, index=df_xgb.index)

    err_hour = df_err.groupby(df_err.index.hour).mean()
    err_hour.columns = ['XGBoost', 'LSTM', 'SARIMA']
    
    plt.figure(figsize=(10, 5))
    err_hour.plot(marker='o', ax=plt.gca())
    plt.title('MAE theo giờ trong ngày (Tập Test)')
    plt.xlabel('Giờ trong ngày')
    plt.ylabel('MAE (MW)')
    plt.xticks(range(0, 24))
    plt.grid(True, linestyle='--', alpha=0.7)
    plt.tight_layout()
    plt.savefig('reports/Hinh_ErrorByHour.png', dpi=150)
    plt.close()
    print("Đã lưu hình: reports/Hinh_ErrorByHour.png")

except FileNotFoundError:
    print("Lỗi: Không tìm thấy file pred_lstm.csv hoặc pred_sarima.csv! Hãy kiểm tra lại file 03 hoặc 04")
except Exception as e:
    print(f"Có lỗi phát sinh trong quá trình xử lý: {e}")