"""
CT255 - Tong hop va doi sanh ket qua thuc nghiem
SARIMA, XGBoost va LSTM sau toi uu sieu tham so.
"""

from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib

matplotlib.use('Agg')

import matplotlib.pyplot as plt


ROOT = Path(__file__).resolve().parents[1]

BASE = ROOT / 'reports/test_tuned_official'
OUT = BASE / 'comparison'

OUT.mkdir(parents=True, exist_ok=True)

MODELS = ['SARIMA', 'XGBoost', 'LSTM']

METRICS = ['MAE', 'RMSE', 'MAPE (%)']

COLORS = ['#4C78A8', '#F58518', '#54A24B']


# 1. Doc ket qua thuc nghiem
sarima = pd.read_csv(
    BASE / 'sarima/metrics_sarima.csv'
)

xgboost = pd.read_csv(
    BASE / 'xgboost/metrics_xgboost.csv'
)

lstm = pd.read_csv(
    BASE / 'lstm/metrics_lstm.csv'
)


# 2. Kiem tra so lan thuc nghiem
if len(sarima) != 1:
    raise ValueError('SARIMA phai co 1 lan chay')

for name, df in [
    ('XGBoost', xgboost),
    ('LSTM', lstm)
]:

    if len(df) != 10:
        raise ValueError(
            f'{name} phai co 10 lan chay'
        )

    if sorted(df['seed'].tolist()) != list(
        range(1, 11)
    ):
        raise ValueError(
            f'{name} phai su dung seed tu 1 den 10'
        )


datasets = {
    'SARIMA': sarima,
    'XGBoost': xgboost,
    'LSTM': lstm
}


for name, df in datasets.items():
    assert (df['eligible_test_rows'] == 29039).all(), name

# 3. Tong hop ket qua tat ca cac lan chay
all_runs = []

for name, df in datasets.items():

    temp = df.copy()
    temp['model'] = name

    if 'run' not in temp.columns:
        temp['run'] = 1

    if 'seed' not in temp.columns:
        temp['seed'] = np.nan

    all_runs.append(temp)


all_runs_df = pd.concat(
    all_runs,
    ignore_index=True
)

all_runs_df.to_csv(
    OUT / 'metrics_all_models.csv',
    index=False
)


# 4. Thong ke tong hop
rows = []

for name, df in datasets.items():

    row = {
        'model': name,
        'runs': len(df)
    }

    for metric in METRICS + [
        'fit_seconds',
        'predict_seconds'
    ]:

        row[f'{metric}_mean'] = df[metric].mean()

        row[f'{metric}_std'] = (
            df[metric].std(ddof=1)
            if len(df) > 1
            else np.nan
        )

        row[f'{metric}_min'] = df[metric].min()
        row[f'{metric}_max'] = df[metric].max()
        row[f'{metric}_median'] = df[metric].median()

    rows.append(row)


summary = pd.DataFrame(rows)

summary.to_csv(
    OUT / 'summary_all_models.csv',
    index=False,
    float_format='%.6f'
)


# 5. Bang so sanh do chinh xac
accuracy = summary[
    [
        'model',
        'runs',
        'MAE_mean',
        'RMSE_mean',
        'MAPE (%)_mean'
    ]
].copy()

accuracy.columns = [
    'Model',
    'Runs',
    'MAE (MW)',
    'RMSE (MW)',
    'MAPE (%)'
]

accuracy.to_csv(
    OUT / 'accuracy_comparison.csv',
    index=False,
    float_format='%.6f'
)


# 6. Bang so sanh do on dinh
stability = summary[
    [
        'model',
        'runs',
        'MAE_std',
        'RMSE_std',
        'MAPE (%)_std'
    ]
].copy()

stability.to_csv(
    OUT / 'stability_comparison.csv',
    index=False,
    float_format='%.6f'
)


# 7. Bang so sanh thoi gian
runtime = summary[
    [
        'model',
        'runs',
        'fit_seconds_mean',
        'fit_seconds_std',
        'predict_seconds_mean',
        'predict_seconds_std'
    ]
].copy()

runtime.to_csv(
    OUT / 'runtime_comparison.csv',
    index=False,
    float_format='%.6f'
)


# 8. Tinh muc giam sai so cua LSTM
improvement_rows = []

for baseline in ['SARIMA', 'XGBoost']:

    for metric in METRICS:

        base_value = datasets[baseline][metric].mean()
        lstm_value = lstm[metric].mean()

        improvement = (
            (base_value - lstm_value)
            / base_value
            * 100
        )

        improvement_rows.append({
            'baseline': baseline,
            'model': 'LSTM',
            'metric': metric,
            'baseline_value': base_value,
            'lstm_value': lstm_value,
            'improvement_percent': improvement
        })


improvement_df = pd.DataFrame(
    improvement_rows
)

improvement_df.to_csv(
    OUT / 'lstm_improvement.csv',
    index=False,
    float_format='%.6f'
)


# 9. Bieu do so sanh do chinh xac
fig, axes = plt.subplots(
    1, 3,
    figsize=(15, 5)
)

for ax, metric in zip(axes, METRICS):

    values = [
        datasets[name][metric].mean()
        for name in MODELS
    ]

    bars = ax.bar(
        MODELS,
        values,
        color=COLORS,
        width=0.55
    )

    decimals = 4 if metric == 'MAPE (%)' else 2

    ax.bar_label(
        bars,
        labels=[
            f'{value:.{decimals}f}'
            for value in values
        ],
        padding=4
    )

    ax.set_title(metric)

    ax.set_ylabel(
        '%' if metric == 'MAPE (%)' else 'MW'
    )

    ax.set_ylim(0, max(values) * 1.2)

    ax.grid(
        axis='y',
        alpha=0.2
    )

fig.suptitle(
    'So sánh độ chính xác dự báo giữa ba mô hình',
    fontsize=15
)

fig.tight_layout()

fig.savefig(
    OUT / 'accuracy_comparison.png',
    dpi=200
)

plt.close(fig)


# 10. Boxplot so sanh XGBoost va LSTM
fig, axes = plt.subplots(
    1, 3,
    figsize=(14, 5)
)

for ax, metric in zip(axes, METRICS):

    bp = ax.boxplot(
        [
            xgboost[metric].to_numpy(),
            lstm[metric].to_numpy()
        ],
        showmeans=True,
        showfliers=True,
        patch_artist=True,
        widths=0.45
    )

    for patch, color in zip(
        bp['boxes'],
        COLORS[1:]
    ):

        patch.set_facecolor(color)
        patch.set_alpha(0.5)

    ax.set_xticks([1, 2])

    ax.set_xticklabels([
        'XGBoost',
        'LSTM'
    ])

    ax.set_title(metric)

    ax.set_ylabel(
        '%' if metric == 'MAPE (%)' else 'MW'
    )

    ax.grid(
        axis='y',
        alpha=0.2
    )

fig.suptitle(
    'So sánh phân bố kết quả XGBoost và LSTM '
    'qua 10 lần thực nghiệm',
    fontsize=14
)

fig.tight_layout()

fig.savefig(
    OUT / 'boxplot_comparison.png',
    dpi=200
)

plt.close(fig)


# 11. Doc du bao cua ba mo hinh
# XGBoost va LSTM su dung seed 1
pred_sarima = pd.read_csv(
    BASE / 'sarima/pred_sarima.csv',
    parse_dates=['Datetime']
)

pred_xgboost = pd.read_csv(
    BASE / 'xgboost/pred_xgboost_seed_1.csv',
    parse_dates=['Datetime']
)

pred_lstm = pd.read_csv(
    BASE / 'lstm/pred_lstm_seed_1.csv',
    parse_dates=['Datetime']
)


# 12. Kiem tra tinh dong nhat cua tap Test
for name, df in [
    ('SARIMA', pred_sarima),
    ('XGBoost', pred_xgboost),
    ('LSTM', pred_lstm)
]:

    if len(df) != 29045:
        raise ValueError(
            f'{name}: So quan sat Test khong dung'
        )

    if df['Datetime'].duplicated().any():
        raise ValueError(
            f'{name}: Trung lap thoi gian'
        )

    if not df['Datetime'].is_monotonic_increasing:
        raise ValueError(
            f'{name}: Sai thu tu thoi gian'
        )

    if not np.isfinite(
        df[['actual_MW', 'predicted_MW']].to_numpy()
    ).all():
        raise ValueError(
            f'{name}: Du lieu du bao khong hop le'
        )


for name, df in [
    ('XGBoost', pred_xgboost),
    ('LSTM', pred_lstm)
]:

    if not pred_sarima['Datetime'].equals(
        df['Datetime']
    ):
        raise ValueError(
            f'{name}: Moc thoi gian khong trung SARIMA'
        )

    if not np.allclose(
        pred_sarima['actual_MW'],
        df['actual_MW'],
        rtol=0,
        atol=1e-6
    ):
        raise ValueError(
            f'{name}: Gia tri thuc te khong trung SARIMA'
        )


for df in [pred_sarima, pred_xgboost, pred_lstm]:
    assert int(df['eligible_evaluation'].sum()) == 29039
    assert df['eligible_evaluation'].equals(pred_sarima['eligible_evaluation'])

# 13. Tong hop du bao cua ba mo hinh
predictions = pd.DataFrame({
    'Datetime': pred_sarima['Datetime'],
    'actual_MW': pred_sarima['actual_MW'],
    'eligible_evaluation': pred_sarima['eligible_evaluation'],
    'SARIMA': pred_sarima['predicted_MW'],
    'XGBoost': pred_xgboost['predicted_MW'],
    'LSTM': pred_lstm['predicted_MW']
})

for name in MODELS:

    predictions[f'error_{name}'] = (
        predictions['actual_MW']
        - predictions[name]
    )

predictions.to_csv(
    OUT / 'predictions_comparison.csv',
    index=False
)


# 14. Bieu do du bao 7 ngay cuoi
week = predictions.tail(168)

fig, ax = plt.subplots(
    figsize=(14, 5)
)

ax.plot(
    week['Datetime'],
    week['actual_MW'],
    color='black',
    linewidth=2,
    label='Thực tế'
)

styles = ['--', '-.', ':']

for name, color, style in zip(
    MODELS,
    COLORS,
    styles
):

    ax.plot(
        week['Datetime'],
        week[name],
        color=color,
        linestyle=style,
        linewidth=1.5,
        label=name
    )

ax.set_title(
    'So sánh phụ tải thực tế và dự báo '
    'của ba mô hình trong 7 ngày cuối tập Test'
)

ax.set_xlabel('Thời gian')
ax.set_ylabel('Phụ tải (MW)')

ax.legend(ncol=4)
ax.grid(alpha=0.2)

fig.autofmt_xdate()
fig.tight_layout()

fig.savefig(
    OUT / 'forecast_comparison_7days.png',
    dpi=200
)

plt.close(fig)


# 15. Bieu do so sanh thoi gian
fig, axes = plt.subplots(
    1, 2,
    figsize=(12, 5)
)

time_metrics = [
    ('fit_seconds', 'Thời gian huấn luyện'),
    ('predict_seconds', 'Thời gian dự báo')
]

for ax, (metric, title) in zip(
    axes,
    time_metrics
):

    values = [
        datasets[name][metric].mean()
        for name in MODELS
    ]

    bars = ax.bar(
        MODELS,
        values,
        color=COLORS,
        width=0.55
    )

    ax.bar_label(
        bars,
        labels=[
            f'{value:.3f}'
            for value in values
        ],
        padding=4
    )

    ax.set_title(title)
    ax.set_ylabel('Giây')

    ax.set_ylim(
        0,
        max(values) * 1.2
    )

    ax.grid(
        axis='y',
        alpha=0.2
    )

fig.suptitle(
    'So sánh thời gian thực nghiệm '
    'giữa ba mô hình',
    fontsize=14
)

fig.tight_layout()

fig.savefig(
    OUT / 'runtime_comparison.png',
    dpi=200
)

plt.close(fig)


# 16. In ket qua ra Terminal
print('\n' + '=' * 70)
print('SO SANH DO CHINH XAC DU BAO')
print('=' * 70)

print(
    accuracy.round(6).to_string(index=False)
)

print('\n' + '=' * 70)
print('SO SANH DO ON DINH')
print('=' * 70)

print(
    stability.round(6).to_string(
        index=False,
        na_rep='N/A'
    )
)

print('\n' + '=' * 70)
print('SO SANH THOI GIAN THUC NGHIEM')
print('=' * 70)

print(
    runtime.round(6).to_string(
        index=False,
        na_rep='N/A'
    )
)

print('\n' + '=' * 70)
print('MUC GIAM SAI SO CUA LSTM')
print('=' * 70)

print(
    improvement_df.round(6).to_string(
        index=False
    )
)

print('\nKiem tra tap Test: Thanh cong')
print('So quan sat chung:', len(predictions))
print('Tong so lan thuc nghiem:', len(all_runs_df))

print('\nThu muc ket qua:', OUT)

print('\nDanh sach file:')

for file in sorted(OUT.iterdir()):
    print('-', file.name)

print('\nHOAN THANH DOI SANH BA MO HINH')
