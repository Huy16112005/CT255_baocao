"""So sanh XGBoost tren PJME goc va PJME + thoi tiet.
Chay tu thu muc goc du an: python src/08_compare_weather_xgboost.py
"""
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from xgboost import XGBRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error

ROOT = Path(__file__).resolve().parents[1]
BASE_PATH = ROOT / 'data' / 'processed' / 'pjme_features.csv'
WEATHER_PATH = ROOT / 'data' / 'processed' / 'pjme_features_weather.csv'
REPORT_DIR = ROOT / 'reports'
REPORT_DIR.mkdir(exist_ok=True)


def metrics(y_true, y_pred, name):
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    return {
        'Dataset': name,
        'MAE': mean_absolute_error(y_true, y_pred),
        'RMSE': np.sqrt(mean_squared_error(y_true, y_pred)),
        'MAPE (%)': np.mean(np.abs((y_true - y_pred) / y_true)) * 100,
    }


def main():
    base = pd.read_csv(BASE_PATH, index_col=0, parse_dates=True)
    extended = pd.read_csv(WEATHER_PATH, index_col=0, parse_dates=True)

    # Chỉ giữ các mốc thời gian xuất hiện ở cả hai bộ để so sánh công bằng.
    common_index = base.index.intersection(extended.index)
    base = base.loc[common_index].copy()
    extended = extended.loc[common_index].copy()
    if not base.index.equals(extended.index):
        raise ValueError('Hai bo du lieu chua duoc can dong bo theo thoi gian.')

    split = int(len(common_index) * 0.8)
    base_train, base_test = base.iloc[:split], base.iloc[split:]
    ext_train, ext_test = extended.iloc[:split], extended.iloc[split:]
    base_features = [c for c in base.columns if c != 'MW']
    ext_features = [c for c in extended.columns if c != 'MW']

    rows = []
    prediction_frames = []
    seeds = [42, 123, 2024]

    for seed in seeds:
        print(f'\nDang chay seed {seed}...')
        model_base = XGBRegressor(
            n_estimators=300, max_depth=6, learning_rate=0.05,
            subsample=0.8, random_state=seed, n_jobs=-1
        )
        model_ext = XGBRegressor(
            n_estimators=300, max_depth=6, learning_rate=0.05,
            subsample=0.8, random_state=seed, n_jobs=-1
        )
        model_base.fit(base_train[base_features], base_train['MW'])
        model_ext.fit(ext_train[ext_features], ext_train['MW'])

        pred_base = model_base.predict(base_test[base_features])
        pred_ext = model_ext.predict(ext_test[ext_features])
        rows.append(metrics(base_test['MW'], pred_base, f'PJME_goc_seed{seed}'))
        rows.append(metrics(ext_test['MW'], pred_ext, f'PJME_thoi_tiet_seed{seed}'))

        if seed == 42:
            prediction_frames = [
                pd.DataFrame({'y_true': base_test['MW'], 'y_pred': pred_base}, index=base_test.index),
                pd.DataFrame({'y_true': ext_test['MW'], 'y_pred': pred_ext}, index=ext_test.index),
            ]
            pd.Series(model_ext.feature_importances_, index=ext_features).sort_values(
                ascending=False
            ).to_csv(REPORT_DIR / 'weather_feature_importance.csv', header=['importance'])

    result = pd.DataFrame(rows)
    result.to_csv(REPORT_DIR / 'weather_comparison_by_seed.csv', index=False)

    summary = result.assign(
        Version=result['Dataset'].str.extract(r'^(PJME_[a-z_]+)_seed')[0]
    ).groupby('Version')[['MAE', 'RMSE', 'MAPE (%)']].agg(['mean', 'std'])
    summary.to_csv(REPORT_DIR / 'weather_comparison_summary.csv')

    prediction_frames[0].to_csv(REPORT_DIR / 'pred_xgboost_base_common.csv')
    prediction_frames[1].to_csv(REPORT_DIR / 'pred_xgboost_weather.csv')

    print('\nKET QUA THEO TUNG SEED:')
    print(result.to_string(index=False))
    print('\nTOM TAT TRUNG BINH VA DO LECH CHUAN:')
    print(summary)
    print('\nDa luu ket qua trong thu muc reports/.')


if __name__ == '__main__':
    main()
