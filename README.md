# Dự báo phụ tải điện năng và tiêu thụ năng lượng

Báo cáo học phần CT255 – Nghiệp vụ thông minh, nhóm 10, Trường Công nghệ Thông tin và Truyền thông, Đại học Cần Thơ.

## Mục tiêu

Dự báo phụ tải điện PJME trước một giờ bằng SARIMA, XGBoost và LSTM; so sánh với các phương pháp Naive; đánh giá tác động của đặc trưng thời tiết và kiểm chứng phương pháp xây dựng đặc trưng kế thừa từ nghiên cứu liên quan.

## Tổ chức dự án

| Đường dẫn | Nội dung |
|---|---|
| `src/` | Mã nguồn xử lý dữ liệu, huấn luyện, đánh giá và kiểm thử |
| `data/raw/` | Dữ liệu phụ tải và thời tiết ban đầu |
| `data/processed/` | Hai bộ dữ liệu chính thức và metadata |
| `reports/test_tuned/` | Kết quả thực nghiệm trên PJME cơ sở |
| `reports/test_weather/` | Kết quả đối chứng thời tiết |
| `reports/descriptive_statistics/` | Thống kê mô tả |
| `reports/KT01/KT01_R03/` | Kiểm chứng kết quả chính thức |
| `reports/TN03/TN03_R01/` | Naive Baseline |
| `reports/TN08/TN08_R01/` | Kiểm định Diebold–Mariano và Holm |
| `reports/TN09/TN09_R01/` | Thực nghiệm phương pháp kế thừa |
| `reports/TN15A/` | Kiểm thử dữ liệu và chương trình |
| `reports/TN16/` | Kiểm chứng khả năng tái lập |
| `requirements.txt` | Danh sách thư viện chính |

**Lưu ý:** GitHub lưu mã nguồn và các kết quả được theo dõi bởi Git. Các bộ dữ liệu, một số tệp dự báo chi tiết và nhật ký chạy bị loại trừ bởi `.gitignore`; cần nhận các tệp này từ gói bàn giao đầy đủ. Chỉ sao chép repository từ GitHub chưa đủ để chạy mọi thực nghiệm.

## Môi trường

Môi trường được ghi nhận tại TN16: Python 3.13.0, macOS 15.7.3, Apple M2/ARM64, Keras sử dụng TensorFlow. Phiên bản thư viện và mã SHA-256 được lưu trong `reports/TN16/environment.json`. Đây là thông tin tại thời điểm kiểm chứng, không phải xác nhận hồi cứu toàn bộ môi trường trước đó.

Tạo môi trường ảo và cài đặt các thư viện:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
# Chỉ cần thêm Optuna khi thực hiện chương trình tối ưu siêu tham số
python -m pip install optuna
```

Danh sách requirements hiện chưa khóa phiên bản. Khi cần tái lập, đối chiếu phiên bản đã cài với environment.json và sử dụng phiên bản tương thích; không mặc định rằng bản thư viện mới nhất sẽ tái lập chính xác kết quả.

## Dữ liệu chính thức

- PJME cơ sở: 145.224 quan sát, 18 đặc trưng.
- PJME mở rộng thời tiết: 145.223 quan sát, 22 đặc trưng.
- Test bắt đầu lúc 20:00 ngày 10/04/2015, gồm 29.045 mốc giờ; 29.039 mục tiêu hợp lệ dùng để tính sai số.
- Dữ liệu thiếu được xử lý bằng Forward Fill; đặc trưng thời tiết được dịch trễ hai giờ trên trục thời gian dữ liệu khí tượng.
- XGBoost và LSTM được đánh giá với random seed từ 1 đến 10; SARIMA chạy một lần trong đối sánh chính thức.

Các tệp cần có trong gói bàn giao gồm `data/raw/PJME_hourly.csv`, `data/raw/pjme_weather_hourly.csv`, `data/processed/pjme_features.csv`, `data/processed/pjme_features_weather.csv`, `data/processed/imputation_metadata.csv` và `data/processed/weather_metadata.csv`, cùng các tệp dữ liệu phục vụ kiểm tra trong thư mục data. 

## Hướng dẫn chạy

Thực hiện lệnh từ thư mục gốc của dự án, sau khi khôi phục dữ liệu và các kết quả cần thiết. **Sử dụng bản sao riêng hoặc sao lưu trước khi chạy lại để tránh ghi đè kết quả chính thức.** Không cần chạy lại toàn bộ mô hình nếu chỉ sử dụng kết quả đã bàn giao.

### Thực nghiệm chính thức

```bash
python3 src/18_test_sarima_tuned.py
python3 src/19_test_xgboost_tuned.py
python3 src/20_test_lstm_tuned.py
python3 src/21_summary_test_tuned.py
python3 src/22_test_weather_xgboost.py
python3 src/23_test_weather_lstm.py
python3 src/24_summary_weather.py
python3 src/25_descriptive_statistics.py
```

### Thực nghiệm bổ sung

```bash
python3 src/32_naive_baselines.py
python3 src/33_dm_holm_test.py
python3 src/34_literature_experiment.py
python3 src/35_literature_supplementary_test.py
```

TN09 bổ sung các đặc trưng thống kê trượt 6 và 12 giờ cho XGBoost không thời tiết. Phương án được lựa chọn trên Validation và đánh giá bổ sung trên Test; không thay thế các kết quả chính thức ở mục 4.2 và 4.3.

### Kiểm thử và tái lập

```bash
python3 src/36_test_cases.py
python3 src/37_reproducibility.py
```

TN16 yêu cầu TN15A đạt 14/14 trường hợp và sử dụng các tệp dự báo gốc đã lưu. Chương trình chạy lại SARIMA, XGBoost seed 1 và LSTM seed 1, lưu kết quả riêng trong `reports/TN16/representative/`.

Kết quả đã ghi nhận:
- KT01_R03: kiểm chứng 61 lượt thực nghiệm, đạt 183/183 phép đối chiếu độ đo.
- TN15A: đạt 14/14 trường hợp kiểm thử.
- TN16: đạt 3/3 cấu hình đại diện và 9/9 phép đối chiếu độ đo; các tệp CSV đối chứng và dữ liệu đầu vào được kiểm tra không bị thay đổi.

Chi tiết cấu hình, lệnh chạy, seed và đường dẫn đầu ra: `reports/TN16/experiment_manifest.csv`.

## Phạm vi kết luận

Kết quả phản ánh bài toán dự báo trước một giờ trong điều kiện thực nghiệm hồi cứu. Quy ước múi giờ và thời điểm khả dụng của ERA5 trong vận hành thực tế còn hạn chế. Test đã được sử dụng ở các giai đoạn trước; TN16 không chứng minh khả năng tái lập toàn bộ 61 lượt thực nghiệm hoặc trên mọi nền tảng.

Nhánh lưu trữ mã nguồn chính thức: `main`.
