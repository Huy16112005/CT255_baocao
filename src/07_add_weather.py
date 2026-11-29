"""Tải dữ liệu thời tiết lịch sử và ghép với PJME.
Chạy từ thư mục gốc dự án: python src/07_add_weather.py
Nguồn thời tiết: Open-Meteo Historical Weather API (ERA5).
Các thành phố được dùng làm điểm đại diện gần đúng cho khu vực PJM East,
không phải dữ liệu thời tiết đo trung bình theo tải điện của toàn vùng.
"""
from pathlib import Path
import time
import requests
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW_LOAD = ROOT / 'data' / 'raw' / 'PJME_hourly.csv'
BASE_FEATURES = ROOT / 'data' / 'processed' / 'pjme_features.csv'
WEATHER_RAW_OUT = ROOT / 'data' / 'raw' / 'pjme_weather_hourly.csv'
WEATHER_FEATURE_OUT = ROOT / 'data' / 'processed' / 'pjme_features_weather.csv'

START_DATE = '2002-01-01'
END_DATE = '2018-08-03'
TIMEZONE = 'America/New_York'
API_URL = 'https://archive-api.open-meteo.com/v1/archive'

# Các điểm đại diện ở khu vực phía Đông vùng PJM.
# Có thể điều chỉnh nếu nhóm xác định được phạm vi địa lý chính xác hơn.
LOCATIONS = {
    'Philadelphia': (39.9526, -75.1636),
    'Harrisburg': (40.2732, -76.8867),
    'Allentown': (40.6023, -75.4714),
    'Wilmington': (39.7391, -75.5398),
    'Atlantic_City': (39.3643, -74.4229),
}
WEATHER_VARS = [
    'temperature_2m',
    'relative_humidity_2m',
    'wind_speed_10m',
    'precipitation',
]


def download_one_location(name, latitude, longitude):
    params = {
        'latitude': latitude,
        'longitude': longitude,
        'start_date': START_DATE,
        'end_date': END_DATE,
        'hourly': ','.join(WEATHER_VARS),
        'timezone': TIMEZONE,
        'wind_speed_unit': 'kmh',
        'precipitation_unit': 'mm',
        'temperature_unit': 'celsius',
        'models': 'era5',
    }
    print(f'Dang tai du lieu thoi tiet: {name}...')
    response = requests.get(API_URL, params=params, timeout=180)
    response.raise_for_status()
    payload = response.json()
    if payload.get('error'):
        raise RuntimeError(f"Open-Meteo loi tai {name}: {payload.get('reason')}")
    hourly = payload['hourly']
    frame = pd.DataFrame(hourly)
    frame['time'] = pd.to_datetime(frame['time'])
    frame = frame.set_index('time').sort_index()
    # PJME có một số mốc giờ lặp do quy ước giờ mùa hè.
    # Để khớp cách xử lý hiện tại của dự án, giữ bản ghi đầu tiên tại mốc lặp.
    frame = frame[~frame.index.duplicated(keep='first')]
    return frame[WEATHER_VARS]


def main():
    if not BASE_FEATURES.exists():
        raise FileNotFoundError(
            f'Khong tim thay {BASE_FEATURES}. Hay chay src/00_create_features.py truoc.'
        )

    # Tải từng điểm, sau đó lấy trung bình theo từng giờ.
    location_frames = []
    for name, (lat, lon) in LOCATIONS.items():
        location_frames.append(download_one_location(name, lat, lon))
        time.sleep(1)  # tránh gửi yêu cầu liên tục

    weather = pd.concat(location_frames, axis=1, keys=LOCATIONS.keys())
    # Trung bình các điểm cho mỗi biến thời tiết.
    weather_mean = pd.DataFrame(index=weather.index)
    for variable in WEATHER_VARS:
        weather_mean[variable] = weather.xs(variable, axis=1, level=1).mean(axis=1)

    weather_mean.index.name = 'Datetime'
    # Bổ sung mốc giờ liên tục. Một số ngày chuyển giờ mùa hè (DST) có thể
    # thiếu một giờ theo giờ địa phương; chỉ nội suy các khoảng trống đơn lẻ
    # nằm giữa hai quan sát, không ngoại suy đầu/cuối chuỗi.
    continuous_index = pd.date_range(START_DATE, END_DATE + ' 23:00:00', freq='h')
    weather_mean = weather_mean.reindex(continuous_index)
    weather_mean = weather_mean.interpolate(method='time', limit=1, limit_area='inside')
    WEATHER_RAW_OUT.parent.mkdir(parents=True, exist_ok=True)
    weather_mean.to_csv(WEATHER_RAW_OUT)
    print(f'Da luu du lieu thoi tiet: {WEATHER_RAW_OUT}')

    # Đọc bộ đặc trưng hiện tại, giữ nguyên dataset gốc.
    base = pd.read_csv(BASE_FEATURES, index_col=0, parse_dates=True)
    base.index.name = 'Datetime'
    weather_mean = weather_mean.reindex(base.index)

    missing = weather_mean.isna().sum()
    print('\nSo gia tri thoi tiet thieu sau khi can dong bo:')
    print(missing.to_string())
    if weather_mean.isna().any().any():
        raise ValueError(
            'Con gia tri thoi tiet thieu sau khi ghep. Khong tu dong noi suy; '
            'hay kiem tra mui gio/khoang thoi gian truoc khi tiep tuc.'
        )

    # Dự báo MW tại giờ t: chỉ dùng thời tiết đã quan sát đến giờ t-1.
    weather_lagged = weather_mean.shift(1)
    weather_lagged.columns = [f'{c}_lag1' for c in weather_lagged.columns]
    expanded = base.join(weather_lagged, how='inner').dropna()

    expanded.to_csv(WEATHER_FEATURE_OUT)
    print('\nHOAN THANH!')
    print('Dataset goc:', base.shape)
    print('Dataset mo rong:', expanded.shape)
    print('Cac cot thoi tiet:', list(weather_lagged.columns))
    print('File moi:', WEATHER_FEATURE_OUT)
    print('\nLuu y: cac cot thoi tiet da shift 1 gio de tranh dung thoi tiet tuong lai.')


if __name__ == '__main__':
    main()
