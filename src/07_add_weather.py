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

    import numpy as np

    TEST_START = pd.Timestamp(
        "2015-04-10 20:00:00"
    )

    METADATA = (
        ROOT / "data/processed/imputation_metadata.csv"
    )

    AUDITED_WEATHER = (
        ROOT / "data/raw/weather_audit"
        / "TN02_WEATHER_R01"
        / "weather_mean_before_imputation.csv"
    )

    print("=" * 65)
    print("CREATE OFFICIAL WEATHER FEATURES")
    print("=" * 65)

    base = pd.read_csv(
        BASE_FEATURES,
        index_col=0,
        parse_dates=True
    )

    weather = pd.read_csv(
        WEATHER_RAW_OUT,
        index_col=0,
        parse_dates=True
    )[WEATHER_VARS]

    metadata = pd.read_csv(
        METADATA,
        index_col=0,
        parse_dates=True
    )

    # Validate the weather data against the audit.
    audited = pd.read_csv(
        AUDITED_WEATHER,
        index_col=0,
        parse_dates=True
    )[WEATHER_VARS]

    assert weather.index.equals(audited.index)

    assert np.allclose(
        weather.to_numpy(dtype=float),
        audited.to_numpy(dtype=float),
        rtol=1e-10,
        atol=1e-7
    )

    assert weather.index.is_monotonic_increasing

    assert not weather.index.has_duplicates

    assert not weather.isna().any().any()

    # Preserve the original aligned Base/Weather
    # sample range for comparison.
    target_index = base.index[1:]

    # Conservative weather lag:
    # retrieve weather at timestamp t-2
    # on the fixed UTC-5 weather clock.
    source_index = (
        target_index - pd.Timedelta(hours=2)
    )

    lagged = weather.reindex(
        source_index
    ).copy()

    assert not lagged.isna().any().any()

    lagged.index = target_index

    lagged.columns = [
        f"{c}_lag2"
        for c in WEATHER_VARS
    ]

    expanded = base.loc[
        target_index
    ].join(lagged)

    expanded.index.name = "Datetime"

    assert expanded.shape == (145223, 23)

    assert not expanded.isna().any().any()

    assert not expanded.index.has_duplicates

    assert np.isfinite(
        expanded.to_numpy(dtype=float)
    ).all()

    assert np.allclose(
        expanded[base.columns].to_numpy(dtype=float),
        base.loc[target_index].to_numpy(dtype=float),
        rtol=0,
        atol=1e-8
    )

    # Keep metadata separate from model inputs.
    meta = metadata.reindex(expanded.index)

    assert not meta.isna().any().any()

    train = expanded.index < TEST_START

    test = expanded.index >= TEST_START

    assert int(train.sum()) == 116178

    assert int(test.sum()) == 29045

    assert int(
        meta.loc[train, "eligible_target"].sum()
    ) == 116150

    assert int(
        meta.loc[test, "eligible_target"].sum()
    ) == 29039

    # Save weather timestamp provenance.
    provenance = pd.DataFrame(
        {
            "weather_source_est": source_index,
            "weather_source_utc": (
                source_index + pd.Timedelta(hours=5)
            ),
            "weather_lag_hours": 2
        },
        index=target_index
    )

    provenance.index.name = "Datetime"

    provenance.to_csv(
        ROOT / "data/processed/weather_metadata.csv"
    )

    expanded.to_csv(WEATHER_FEATURE_OUT)

    print("\n===== DATASET SUMMARY =====")

    print("Total rows:", len(expanded))
    print("Columns:", len(expanded.columns))
    print("Features:", len(expanded.columns) - 1)

    print("Train rows:", int(train.sum()))
    print("Test rows:", int(test.sum()))

    print("Eligible Train targets: 116150")
    print("Eligible Test targets: 29039")

    print("\n===== WEATHER FEATURES =====")

    print(list(lagged.columns))

    print("\n===== FILE SAVED =====")

    print(WEATHER_FEATURE_OUT)

    print("\nSTATUS: PASS")
    print("No weather API download required.")
    print("Weather lag: 2 hours on fixed UTC-5 clock.")
    print("PJME timezone convention remains a limitation.")


if __name__ == "__main__":
    main()
