# Mở rộng PJME bằng dữ liệu thời tiết (Phương án 2)

## Các tệp mới
- `src/07_add_weather.py`: tải thời tiết lịch sử ERA5 từ Open-Meteo, tổng hợp 5 điểm đại diện phía Đông vùng PJM, ghép vào dữ liệu PJME và tạo `data/processed/pjme_features_weather.csv`.
- `src/08_compare_weather_xgboost.py`: so sánh XGBoost trên PJME gốc và PJME mở rộng bằng cùng mốc thời gian, cùng cách chia 80/20 và 3 random seed.

## Cách chạy
1. Giải nén dự án và mở terminal tại thư mục gốc (nơi có `data`, `src`, `reports`).
2. Cài thêm thư viện nếu chưa có: `pip install requests`.
3. Chạy lại tạo đặc trưng gốc nếu cần: `python src/00_create_features.py`.
4. Tải và ghép thời tiết: `python src/07_add_weather.py` (cần Internet).
5. So sánh hai bộ dữ liệu: `python src/08_compare_weather_xgboost.py`.

## Lưu ý phương pháp
- Dữ liệu thời tiết lấy từ Open-Meteo Historical Weather API, mô hình ERA5.
- Các điểm Philadelphia, Harrisburg, Allentown, Wilmington và Atlantic City chỉ là các điểm đại diện gần đúng, không phải trung bình có trọng số theo phụ tải của toàn vùng PJM East. Đây là hạn chế cần nêu trong báo cáo.
- Các biến thời tiết được dịch lùi 1 giờ (`*_lag1`) để dự báo phụ tải tại giờ t chỉ dùng thời tiết đã quan sát đến t-1.
- Mốc giờ lặp được xử lý giữ bản ghi đầu tiên để tương thích với quy trình PJME hiện tại. Các mốc giờ đơn lẻ bị thiếu do chuyển giờ mùa hè được nội suy giới hạn tối đa một giờ; cần nêu rõ đây là cách xử lý đơn giản và có hạn chế liên quan đến DST.
- Không ghi đè `pjme_features.csv`; dữ liệu gốc được giữ nguyên làm baseline.
- Kết quả so sánh mới chỉ áp dụng cho XGBoost. Sau khi xác nhận dataset mở rộng hợp lệ, có thể điều chỉnh LSTM để dùng thêm 4 biến thời tiết. SARIMA hiện tại là mô hình đơn biến nên không dùng trực tiếp các biến thời tiết.
