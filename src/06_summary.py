# Tổng hợp kết quả cho báo cáo
import pandas as pd, numpy as np
import matplotlib.pyplot as plt
from scipy.stats import norm
from utils import load_data, split_time_series, evaluate

df = load_data(); train, test = split_time_series(df)
y = test['MW']

# Bảng tổng hợp mọi mô hình trên cùng tập test
P = {k: pd.read_csv(f'reports/pred_{k}.csv', index_col=0, parse_dates=True)
     for k in ['sarima', 'xgboost', 'lstm', 'xgboost_dayahead']}
for k, d in P.items():
    assert len(d) == len(test) and (d.index == test.index).all(), f"{k} không khớp tập test"

rows = [evaluate(y, P['sarima']['y_pred'], 'SARIMA (1 giờ)'),
        evaluate(y, P['xgboost']['y_pred'], 'XGBoost (1 giờ)'),
        evaluate(y, P['lstm']['y_pred'], 'LSTM (1 giờ)'),
        evaluate(y, test['lag_24'], 'Naive 24h'),
        evaluate(y, test['lag_168'], 'Naive 168h'),
        evaluate(y, P['xgboost_dayahead']['y_pred'], 'XGBoost (Day-ahead 24h)')]
metrics_all = pd.DataFrame(rows).round(2)
metrics_all.to_csv('reports/metrics_all.csv', index=False)
print(metrics_all.to_string(index=False))

# Kiểm định DM (Newey-West) -> lưu file
def dm_test(y, p1, p2, max_lag=24):
    d = ((y - p1) ** 2 - (y - p2) ** 2); n = len(d); dc = d - d.mean()
    var = np.sum(dc ** 2) / n
    for k in range(1, max_lag + 1):
        var += 2 * (1 - k / (max_lag + 1)) * np.sum(dc[k:] * dc[:-k]) / n
    stat = d.mean() / np.sqrt(var / n)
    return stat, 2 * (1 - norm.cdf(abs(stat)))
yv = y.values
pairs = [('XGBoost', 'LSTM'), ('XGBoost', 'SARIMA'), ('SARIMA', 'LSTM')]
key = {'XGBoost': 'xgboost', 'LSTM': 'lstm', 'SARIMA': 'sarima'}
dm_rows = []
for a, b in pairs:
    s, p = dm_test(yv, P[key[a]]['y_pred'].values, P[key[b]]['y_pred'].values)
    dm_rows.append({'Mô hình A': a, 'Mô hình B': b, 'DM': round(s, 2), 'p-value': round(p, 4),
                    'Kết luận': f"{b if s > 0 else a} chính xác hơn"})
pd.DataFrame(dm_rows).to_csv('reports/dm_results.csv', index=False)
print(pd.DataFrame(dm_rows).to_string(index=False))

# Sai số theo giờ cao điểm / ngày lễ / cuối tuần / tháng
err = pd.DataFrame({k.upper(): (y - P[k]['y_pred']).abs() for k in ['sarima', 'xgboost', 'lstm']})
top = y >= y.quantile(0.95)
tbl = pd.concat({
    'Tất cả': err.mean(),
    '5% giờ tải cao nhất': err[top].mean(),
    'Ngày lễ': err[test['is_holiday'] == 1].mean(),
    'Ngày thường (không lễ)': err[test['is_holiday'] == 0].mean(),
    'Cuối tuần': err[test['is_weekend'] == 1].mean(),
    'Ngày làm việc': err[test['is_weekend'] == 0].mean(),
}, axis=1).T.round(1)
tbl.to_csv('reports/error_breakdown.csv')
print(tbl.to_string())
err.groupby(err.index.month).mean().round(1).to_csv('reports/error_by_month.csv')

# Biểu đồ dự báo vs thực tế trong 1 tuần của tập test
start = test.index[0] + pd.Timedelta(days=60)
w = slice(start, start + pd.Timedelta(days=7))
plt.figure(figsize=(11, 4.5))
plt.plot(y[w], label='Thực tế', color='black', lw=1.6)
plt.plot(P['sarima'].loc[w, 'y_pred'], label='SARIMA', lw=1)
plt.plot(P['xgboost'].loc[w, 'y_pred'], label='XGBoost', lw=1)
plt.plot(P['lstm'].loc[w, 'y_pred'], label='LSTM', lw=1)
plt.title('Dự báo trước 1 giờ so với thực tế (1 tuần của tập test)')
plt.xlabel('Thời gian'); plt.ylabel('Phụ tải (MW)')
plt.legend(); plt.grid(alpha=.3); plt.tight_layout()
plt.savefig('reports/Hinh_Forecast_Week.png', dpi=150); plt.close()
print('Đã lưu: metrics_all.csv, dm_results.csv, error_breakdown.csv, error_by_month.csv, Hinh_Forecast_Week.png')