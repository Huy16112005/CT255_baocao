import pandas as pd
import numpy as np
import holidays
import os

# Đảm bảo thư mục tồn tại
os.makedirs('data/processed', exist_ok=True)

# đọc dữ liệu gốc (đã chạy xong bước làm sạch và lưu thành pjme_clean.csv)
# nếu chưa có file clean đọc trực tiếp từ raw và làm sạch
print("Đang đọc dữ liệu gốc...")
df = pd.read_csv('data/raw/PJME_hourly.csv')
df['Datetime'] = pd.to_datetime(df['Datetime'])
df = df.set_index('Datetime').sort_index()
df = df.rename(columns={'PJME_MW': 'MW'})

# Làm sạch
full_range = pd.date_range(df.index.min(), df.index.max(), freq='h')
# xoá dlieu trùng giờ
df = df[~df.index.duplicated(keep='first')]
df = df.reindex(full_range)
df['MW'] = df['MW'].interpolate(method='linear')

# trích xuất đặc trưnh (FEATURE ENGINEERING)
print("Đang tạo đặc trưng...")

# Đặc trưng lịch cơ bản
df['hour'] = df.index.hour
df['dayofweek'] = df.index.dayofweek
df['month'] = df.index.month
df['is_weekend'] = (df.index.dayofweek >= 5).astype(int)

# Đặc trưng trễ (Lag) & Cửa sổ trượt (Rolling)
df['lag_1'] = df['MW'].shift(1)
df['lag_24'] = df['MW'].shift(24)
df['lag_168'] = df['MW'].shift(168)
df['rolling_mean_24'] = df['MW'].shift(1).rolling(24).mean()
df['rolling_mean_168'] = df['MW'].shift(1).rolling(168).mean()

# Đặc trưng chu kỳ (Cyclical)
df['hour_sin'] = np.sin(2 * np.pi * df.index.hour / 24)
df['hour_cos'] = np.cos(2 * np.pi * df.index.hour / 24)
df['month_sin'] = np.sin(2 * np.pi * df.index.month / 12)
df['month_cos'] = np.cos(2 * np.pi * df.index.month / 12)

# 
df['dow_sin'] = np.sin(2*np.pi*df.index.dayofweek/7)
df['dow_cos'] = np.cos(2*np.pi*df.index.dayofweek/7)
df['rolling_std_24']  = df['MW'].shift(1).rolling(24).std()
df['rolling_std_168'] = df['MW'].shift(1).rolling(168).std()

# Đặc trưng ngày lễ (US Holidays)
print("Đang tìm ngày lễ...")
years = range(df.index.year.min(), df.index.year.max() + 1)
us_holidays = holidays.US(years=years)
df['is_holiday'] = np.isin(df.index.date, list(us_holidays.keys())).astype(int)
print("Số giờ ngày lễ:", df['is_holiday'].sum())   # phải > 0

# Xử lý NaN (do tạo lag 168 giờ sẽ bị NaN 168 dòng đầu tiên)
df = df.dropna()

# lưu file
output_path = 'data/processed/pjme_features.csv'
df.to_csv(output_path)
print(f"Đã lưu file thành công tại: {output_path}")
print(f"Kích thước dữ liệu: {len(df)} dòng, {len(df.columns)} cột")
print("Các cột hiện có:", list(df.columns))