# Tối ưu siêu tham số riêng – CT255 PJME

## Nguyên tắc

- **Không sửa** các chương trình nhóm trưởng đã làm: `src/01_train_xgboost.py`, `src/03_train_lstm.py`, `src/04_train_sarima.py`, `src/utils.py` hoặc bất kỳ file hiện có nào.
- Chỉ thêm bốn file Python trong `src/`: `_tuning_shared.py`, `10_gridsearch_sarima.py`, `11_optuna_xgboost.py`, `12_optuna_lstm.py`.
- **Không ghi đè** các file kết quả cũ. Kết quả mới được xuất vào `reports/tuning/<mo_hinh>/<mode>/`.
- Bộ siêu tham số tốt nhất được chọn theo **MAE trên tập validation**; tập test 20% cuối **không được dùng** để tối ưu.

## Cài đặt và chạy

Mở Terminal tại thư mục `Ct255_baocao/` (thư mục chứa `data/`, `src/`, `reports/`).

```bash
python -m pip install optuna
```

Các thư viện khác đã được liệt kê trong `requirements.txt` gốc. Nếu máy không có TensorFlow và chạy bằng Keras 3 trên PyTorch, cài thêm `python -m pip install keras torch`.

Chạy thử nhanh để kiểm tra chương trình:

```bash
python src/10_gridsearch_sarima.py --mode quick
python src/11_optuna_xgboost.py --mode quick
python src/12_optuna_lstm.py --mode quick
```

Chạy phiên bản đầy đủ (có thể tốn nhiều thời gian, nhất là SARIMA và LSTM):

```bash
python src/10_gridsearch_sarima.py --mode full
python src/11_optuna_xgboost.py --mode full --trials 30
python src/12_optuna_lstm.py --mode full --trials 20
```

Mỗi chương trình chạy **riêng biệt**, không cần khởi chạy ba file gốc. Chương trình sẽ in tiến độ và lưu:

- `cac_lan_thu.csv`: từng cấu hình được thử, chỉ số MAE/RMSE/MAPE, trạng thái.
- `sieu_tham_so_tot_nhat.json`: cấu hình có MAE xác thực nhỏ nhất trong số các lượt chạy hợp lệ.
- `thong_tin_chay.json`: cách chia tập, số dòng, điều kiện và giới hạn thử nghiệm.

**Lưu ý khi viết báo cáo:** `quick` dùng cửa sổ huấn luyện rút gọn; không sử dụng kết quả quick để kết luận cấu hình tối ưu toàn bộ PJME. Chế độ full dùng phần dữ liệu huấn luyện nhiều hơn, nhưng kết quả vẫn chỉ là tốt nhất **trong phạm vi các cấu hình đã thử**. Sau khi chọn xong, cần áp dụng cấu hình được chọn trong một chương trình đánh giá riêng để đo chất lượng cuối cùng trên test; không chọn lại bằng điểm test.

**Phương pháp:** SARIMA dùng Grid Search giới hạn `p ∈ {1,2}`, `q ∈ {0,1}`, `P,Q ∈ {0,1}` (ở quick giữ `P=Q=1`), cố định `d=D=0`, `s=24`. XGBoost và LSTM dùng Optuna TPE, thử cấu hình gốc ở lượt đầu tiên. `random_state`/seed giữ là 42 khi tìm siêu tham số; các seed bổ sung của chương trình nhóm trưởng là thí nghiệm độ ổn định riêng.
