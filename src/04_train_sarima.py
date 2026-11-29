# Hân: train SARIMA -> tạo ra reports/pred_sarima.csv

import time
import pandas as pd
from statsmodels.tsa.statespace.sarimax import SARIMAX
from utils import load_data, split_time_series, evaluate, save_predictions

#  Đọc dữ liệu
print("Đang đọc dữ liệu...")
df = load_data()

#  Chia dữ liệu train/test theo thứ tự thời gian
train, test = split_time_series(df)

n = len(train)
y_test = test["MW"]
print(f"Số mẫu train: {n}, test: {len(test)}")

W = 24 * 365                                   # fit trên 1 năm cuối của train
fit_y = train["MW"].iloc[-W:].asfreq("h")

print("Đang huấn luyện SARIMA...")
t0 = time.time()
res = SARIMAX(fit_y, order=(2, 0, 1), seasonal_order=(1, 0, 1, 24),
              trend="c", enforce_stationarity=False,
              enforce_invertibility=False).fit(disp=False, maxiter=60)
print(f"Huấn luyện xong sau {time.time() - t0:.0f} giây")

print("Đang dự báo 1 bước...")
seg = df["MW"].iloc[n - W:].asfreq("h")        # 1 năm cuối train + toàn bộ test
res_all = res.apply(seg, refit=False)
pred = res_all.get_prediction(start=W, dynamic=False).predicted_mean
assert len(pred) == len(test), "Số dòng dự báo khác số dòng test!"

#  Tính metrics và in kết quả
metrics = evaluate(y_test, pred.values, "SARIMA")
print("\nKết quả đánh giá SARIMA:")
print(metrics)

#  Lưu kết quả dự báo
save_predictions(y_test, pred.values, test.index, "sarima")
pd.DataFrame([metrics]).to_csv("reports/metrics_sarima.csv", index=False)
print("\nĐã lưu reports/pred_sarima.csv và metrics_sarima.csv")