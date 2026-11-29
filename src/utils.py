import pandas as pd
import numpy as np
import os
from sklearn.metrics import mean_absolute_error, mean_squared_error

# Đảm bảo thư mục reports tồn tại
os.makedirs('reports', exist_ok=True)

def load_data():
    """Đọc dữ liệu đã qua Feature Engineering."""
    # Đường dẫn tính từ thư mục gốc chứa file chạy
    path = os.path.join('data', 'processed', 'pjme_features.csv')
    df = pd.read_csv(path, index_col=0, parse_dates=True)
    return df

def split_time_series(df, ratio=0.8):
    """Chia train/test theo thời gian, không shuffle."""
    split_idx = int(len(df) * ratio)
    train = df.iloc[:split_idx]
    test = df.iloc[split_idx:]
    return train, test

def evaluate(y_true, y_pred, model_name=''):
    """Tính 3 metrics chính."""
    y_true, y_pred = np.array(y_true).flatten(), np.array(y_pred).flatten()
    mask = y_true != 0  # tránh chia 0 cho MAPE
    
    return {
        'Model': model_name,
        'MAE': mean_absolute_error(y_true, y_pred),
        'RMSE': np.sqrt(mean_squared_error(y_true, y_pred)),
        'MAPE (%)': np.mean(np.abs((y_true[mask] - y_pred[mask]) / y_true[mask])) * 100,
    }

def save_predictions(y_true, y_pred, time_index, model_name):
    """Lưu dự báo ra file CSV để sau này so sánh."""
    df_pred = pd.DataFrame({'y_true': y_true, 'y_pred': y_pred}, index=time_index)
    df_pred.to_csv(f'reports/pred_{model_name}.csv', index=True)