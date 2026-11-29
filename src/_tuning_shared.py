"""Ham dung chung CHI cho cac chuong trinh tuning moi; khong sua utils.py goc."""
from __future__ import annotations
import json
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / 'data' / 'processed' / 'pjme_features.csv'


def get_sets(mode='quick', val_hours=None):
    """80% dau de train/validation; 20% cuoi khoa lai lam test."""
    if not DATA.exists():
        raise FileNotFoundError(f'Khong tim thay du lieu: {DATA}')
    df = pd.read_csv(DATA, index_col=0, parse_dates=True)
    if not df.index.is_monotonic_increasing or df.index.has_duplicates or df.isna().any().any():
        raise ValueError('Du lieu PJME can sap xep theo thoi gian, khong trung/khuyet')
    train_end = int(len(df) * 0.8)
    val_n = val_hours if val_hours is not None else (168 if mode == 'quick' else int(train_end * 0.1))
    if not 24 < val_n < train_end - 500:
        raise ValueError('val_hours khong hop le')
    train = df.iloc[:train_end - val_n]
    val = df.iloc[train_end - val_n:train_end]
    test = df.iloc[train_end:]
    assert train.index.max() < val.index.min() < test.index.min()
    return train, val, len(test)


def evaluate(y_true, y_pred):
    y, pred = np.asarray(y_true).ravel(), np.asarray(y_pred).ravel()
    if len(y) != len(pred) or not np.isfinite(pred).all():
        raise ValueError('Du bao khong hop le')
    m = y != 0
    return {'MAE':float(mean_absolute_error(y,pred)),
            'RMSE':float(np.sqrt(mean_squared_error(y,pred))),
            'MAPE (%)':float(np.mean(np.abs((y[m]-pred[m])/y[m]))*100)}


def output_dir(name, mode):
    folder = ROOT / 'reports' / 'tuning' / name / mode
    folder.mkdir(parents=True,exist_ok=True)
    return folder


def record_csv(rows, folder):
    pd.DataFrame(rows).to_csv(folder/'cac_lan_thu.csv',index=False,float_format='%.6f')


def finish(rows, folder, meta):
    record_csv(rows,folder)
    good=[r for r in rows if r.get('status')=='ok' and np.isfinite(r.get('MAE',np.inf))]
    best=min(good,key=lambda x:x['MAE']) if good else None
    (folder/'sieu_tham_so_tot_nhat.json').write_text(json.dumps(best if best else {'status':'khong_co_cau_hinh_hop_le'},ensure_ascii=False,indent=2),encoding='utf-8')
    (folder/'thong_tin_chay.json').write_text(json.dumps(meta,ensure_ascii=False,indent=2),encoding='utf-8')
    print('\nHoan tat. Ket qua:',folder)
    print('MAE tot nhat tren VALIDATION:',f'{best["MAE"]:.2f} MW' if best else 'chua co ket qua hop le')
    print('TAP TEST: KHONG SU DUNG DE CHON SIEU THAM SO')
    return best
