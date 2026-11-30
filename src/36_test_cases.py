"""TN15A: 14 executable data and program tests. No model retraining."""
from functools import lru_cache
import ast
import importlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import log_ndtr
from sklearn.preprocessing import StandardScaler
from statsmodels.stats.multitest import multipletests
from _tuning_shared import load_data, load_metadata, eligible_mask, evaluate, TEST_START

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "reports/TN15A"
DATA = ROOT / "data/processed"
DM = ROOT / "reports/TN08/TN08_R01"
NAIVE = ROOT / "reports/TN03/TN03_R01"
TN09 = ROOT / "reports/TN09/TN09_R01"
SEEDS = list(range(1, 11))
METRICS = ["MAE", "RMSE", "MAPE (%)"]
AUDIT = importlib.import_module("31_verify_official_data")


def require(condition, message):
    if not condition:
        raise AssertionError(message)


def close(a, b, atol=1e-7, rtol=1e-10):
    np.testing.assert_allclose(a, b, atol=atol, rtol=rtol)


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def flags(series):
    mapped = series.astype(str).str.lower().map({"true": True, "false": False, "1": True, "0": False})
    require(mapped.notna().all(), "Invalid boolean flag")
    return mapped.to_numpy(dtype=bool)


@lru_cache(maxsize=1)
def datasets():
    return load_data(), load_data(DATA / "pjme_features_weather.csv")


@lru_cache(maxsize=1)
def reconstruct():
    raw = AUDIT.read_data(ROOT / "data/raw/PJME_hourly.csv").rename(columns={"PJME_MW": "MW"})
    observed = raw.sort_index()
    observed = observed.loc[~observed.index.duplicated(keep="first"), ["MW"]].copy()
    for t, value in AUDIT.DUPLICATE_CHOICES.items():
        require(value in raw.loc[t, "MW"].to_numpy(), f"Invalid duplicate choice {t}")
        observed.loc[t, "MW"] = value
    hourly = observed.reindex(pd.date_range(observed.index.min(), observed.index.max(), freq="h"))
    missing = hourly.MW.isna()
    clock = pd.Series(hourly.index, index=hourly.index)
    source = clock.where(~missing).ffill()
    return raw, hourly.MW.ffill(), missing, source


@lru_cache(maxsize=1)
def official_runs():
    kt = importlib.import_module("28_verify_existing_results")
    kt.runs.clear()
    kt.verification.clear()
    kt.load_sarima()
    for name in ["XGBoost", "LSTM"]:
        kt.load_tuned(name)
        kt.load_weather(name)
    require(len(kt.runs) == 61, "Expected 61 official runs")
    require(len({r["run_id"] for r in kt.runs}) == 61, "Repeated run identifier")
    return kt.runs


def test_frame():
    base, _ = datasets()
    frame = base.loc[base.index >= TEST_START]
    return frame, eligible_mask(frame.index, evaluation=True)


def align(frame, expected, mask=None):
    require(pd.DatetimeIndex(pd.to_datetime(frame.Datetime)).equals(expected.index), "Timestamp mismatch")
    close(frame.actual_MW, expected.MW, atol=1e-8, rtol=0)
    if mask is not None:
        np.testing.assert_array_equal(flags(frame.eligible_evaluation), mask)


def independent_metrics(y, pred, mask):
    y, pred = np.asarray(y, float)[mask], np.asarray(pred, float)[mask]
    e = y - pred
    nonzero = y != 0
    require(nonzero.any(), "MAPE undefined")
    return np.array([np.mean(np.abs(e)), np.sqrt(np.mean(e * e)),
                     100 * np.mean(np.abs(e[nonzero] / y[nonzero]))])


def check_scores(y, pred, mask, stored):
    expected = independent_metrics(y, pred, mask)
    actual = evaluate(y, pred, eligible=mask)
    close([actual[k] for k in METRICS], expected, atol=1e-9, rtol=1e-10)
    close(expected, [float(stored[k]) for k in METRICS], atol=1e-5, rtol=1e-8)
    return expected


def tc01():
    base, weather = datasets()
    require(base.shape == (145224, 19) and weather.shape == (145223, 23), "Unexpected shape")
    require(weather.index.equals(base.index[1:]), "Base/Weather alignment")
    close(weather[base.columns], base.reindex(weather.index))
    # load_data also rejects NaN, nonfinite, duplicate and non-hourly input.
    return "Base 145224x19; Weather 145223x23; finite and aligned"


def tc02():
    base, weather = datasets()
    raw, load, _, _ = reconstruct()
    duplicates = raw.index[raw.index.duplicated(keep=False)].unique()
    require(set(duplicates) == set(AUDIT.DUPLICATE_CHOICES), "Raw duplicate timestamps differ")
    require(int(raw.index.duplicated().sum()) == 4, "Expected four extra records")
    require(not base.index.has_duplicates and not weather.index.has_duplicates, "Processed duplicates")
    meta = load_metadata()
    np.testing.assert_array_equal(meta.duplicate_timestamp.to_numpy(dtype=bool), base.index.isin(duplicates))
    close(base.MW, load.reindex(base.index), rtol=0)
    require(not eligible_mask(duplicates).any(), "Duplicate targets not excluded")
    return "4 extra raw rows; 4 resolved duplicate targets; 0 processed duplicate timestamps"


def tc03():
    base, _ = datasets()
    _, load, missing, source = reconstruct()
    require(int(missing.sum()) == 30, "Expected 30 missing hours")
    close(base.MW, load.reindex(base.index), rtol=0)
    meta = load_metadata()
    np.testing.assert_array_equal(meta.target_imputed.to_numpy(dtype=bool), missing.reindex(base.index).to_numpy())
    np.testing.assert_array_equal(pd.to_datetime(meta.source_timestamp).to_numpy(), source.reindex(base.index).to_numpy())
    require(not eligible_mask(base.index[meta.target_imputed.to_numpy(dtype=bool)]).any(), "Imputed targets included")
    return "30 missing hours reconstructed using Forward Fill; targets excluded"


def tc04():
    base, weather = datasets()
    for frame, n, eligible in [(base, 116179, 116151), (weather, 116178, 116150)]:
        dev = frame.loc[frame.index < TEST_START]
        test = frame.loc[frame.index >= TEST_START]
        val_n = int(len(dev) * .1)
        train, val = dev.iloc[:-val_n], dev.iloc[-val_n:]
        require(len(dev) == n and len(val) == 11617 and len(test) == 29045, "Split size")
        require(train.index.max() < val.index.min() < test.index.min() == TEST_START, "Split order")
        require(int(eligible_mask(dev.index).sum()) == eligible, "Eligible development size")
        require(int(eligible_mask(val.index, evaluation=True).sum()) == 11614, "Eligible validation size")
        require(int(eligible_mask(test.index, evaluation=True).sum()) == 29039, "Eligible test size")
    return "Chronological development/Test and Train/Validation; 29039/29045 eligible Test in both datasets"


def tc05():
    base, _ = datasets()
    _, load, _, _ = reconstruct()
    for lag in [1, 24, 168]:
        close(base[f"lag_{lag}"], load.shift(lag).reindex(base.index))
    return "lag_1, lag_24, lag_168 reproduced on original hourly history"


def tc06():
    base, weather = datasets()
    _, load, _, source = reconstruct()
    clock = pd.Series(source.index, index=source.index)
    require((source <= clock).all(), "Future imputation source")
    for lag in [1, 24, 168]:
        require((source.shift(lag).reindex(base.index).to_numpy() <=
                 (base.index - pd.Timedelta(hours=1)).to_numpy()).all(), "Future lag source")
    for w in [24, 168]:
        for stat in ["mean", "std"]:
            close(base[f"rolling_{stat}_{w}"], getattr(load.shift(1).rolling(w), stat)().reindex(base.index))
    meta = AUDIT.read_data(DATA / "weather_metadata.csv")
    raw = AUDIT.read_data(ROOT / "data/raw/pjme_weather_hourly.csv")[AUDIT.WEATHER_VARS]
    audited = AUDIT.read_data(ROOT / "data/raw/weather_audit/TN02_WEATHER_R01/weather_mean_before_imputation.csv")[AUDIT.WEATHER_VARS]
    require(raw.index.equals(audited.index), "Weather raw/audit time mismatch")
    close(raw, audited)
    src = weather.index - pd.Timedelta(hours=2)
    utc = src + pd.Timedelta(hours=5)
    require(meta.index.equals(weather.index), "Weather metadata alignment")
    np.testing.assert_array_equal(pd.to_datetime(meta.weather_source_est).to_numpy(), src.to_numpy())
    np.testing.assert_array_equal(pd.to_datetime(meta.weather_source_utc).to_numpy(), utc.to_numpy())
    for var in AUDIT.WEATHER_VARS:
        close(weather[f"{var}_lag2"], audited.loc[src, var])
    for offset in [-5, -4]:
        require((utc <= weather.index - pd.Timedelta(hours=offset+1)).all(), "Future weather under assumed offset")
    return "Past-only load/rolling and weather lag2 under UTC-5/-4 assumptions; exact DST and real-time weather availability not established"


def scaler_block(path, name, frame):
    # Execute just the actual scaler statements from the model source, not training.
    tree = ast.parse((ROOT / "src" / path).read_text(encoding="utf-8"))
    fn = next(x for x in tree.body if isinstance(x, ast.FunctionDef) and x.name == name)
    def assignment(stmt, var):
        return isinstance(stmt, ast.Assign) and any(isinstance(t, ast.Name) and t.id == var for t in stmt.targets)
    start = next(i for i, s in enumerate(fn.body) if assignment(s, "scaler_x"))
    end = next(i for i, s in enumerate(fn.body) if i >= start and assignment(s, "xtest"))
    block = fn.body[start:end+1]
    dev = frame.loc[frame.index < TEST_START]
    val_n = int(len(dev) * .1)
    train, val, test = dev.iloc[:-val_n], dev.iloc[-val_n:], frame.loc[frame.index >= TEST_START]
    features = [c for c in frame if c != "MW"]
    train_valid = eligible_mask(train.index)
    env = dict(np=np, pd=pd, StandardScaler=StandardScaler, eligible_mask=eligible_mask,
               train=train, val=val, test=test, features=features,
               train_valid=train_valid, val_valid=eligible_mask(val.index),
               test_valid=eligible_mask(test.index, evaluation=True))
    # No calls to model.fit; only scaler code from the current scripts.
    exec(compile(ast.Module(body=block, type_ignores=[]), path, "exec"), env)
    x = train[features].to_numpy(float)
    y = train.loc[train_valid, "MW"].to_numpy(float)
    xm, xv = x.mean(axis=0), x.var(axis=0)
    ym, yv = y.mean(), y.var()
    close(env["scaler_x"].mean_, xm)
    close(env["scaler_x"].var_, xv, atol=1e-6)
    close(env["scaler_y"].mean_, [ym])
    close(env["scaler_y"].var_, [yv], atol=1e-6)
    scale = np.where(xv > 0, np.sqrt(xv), 1)
    for split, var in [(train, "xtr"), (val, "xval"), (test, "xtest")]:
        close(env[var], (split[features].to_numpy(float)-xm)/scale, atol=2e-6, rtol=1e-6)
    for split, var in [(train, "ytr"), (val, "yval")]:
        close(env[var], (split.MW.to_numpy(float)-ym)/np.sqrt(yv), atol=2e-6, rtol=1e-6)


def tc07():
    base, weather = datasets()
    scaler_block("20_test_lstm_tuned.py", "main", base)
    scaler_block("23_test_weather_lstm.py", "prepare_data", base.reindex(weather.index))
    scaler_block("23_test_weather_lstm.py", "prepare_data", weather)
    return "Executed current scaler blocks for 3 LSTM conditions; X fit on Train, y on eligible Train; Validation/Test transform only"


def tc08():
    runs = official_runs()
    dm = importlib.import_module("33_dm_holm_test")
    for experiment, model, condition, _ in dm.GROUPS:
        actual = sorted(r["seed"] for r in runs if (r["experiment"], r["model"], r["condition"]) == (experiment, model, condition))
        require(actual == ([0] if model == "SARIMA" else SEEDS), f"Invalid seeds {experiment}/{model}/{condition}")
    for name in ["validation_metrics.csv", "test_metrics.csv"]:
        f = pd.read_csv(TN09 / name)
        require(len(f) == 20 and not f.duplicated(["condition", "seed"]).any(), f"Invalid {name}")
        require(set(f.condition) == {"Base", "Inherited"}, f"Invalid conditions {name}")
        for c in ["Base", "Inherited"]:
            require(sorted(f.loc[f.condition == c, "seed"]) == SEEDS, f"Invalid seeds {name}/{c}")
    return "61 official runs and 40 TN09 runs; complete unique seeds 1-10; SARIMA one deterministic run"


def tc09():
    test, mask = test_frame()
    for r in official_runs():
        align(r["data"], test)
        require(np.isfinite(r["data"].predicted_MW).all(), "Nonfinite forecast")
    tuned = ROOT / "reports/test_tuned"
    weather = ROOT / "reports/test_weather"
    align(pd.read_csv(tuned / "sarima/pred_sarima.csv").sort_values("Datetime"), test, mask)
    for model in ["xgboost", "lstm"]:
        frame = pd.read_csv(tuned / model / f"pred_{model}_all_runs.csv").sort_values("Datetime")
        align(frame, test, mask)
        for seed in SEEDS:
            align(pd.read_csv(tuned / model / f"pred_{model}_seed_{seed}.csv").sort_values("Datetime"), test, mask)
        frame = pd.read_csv(weather / model / f"pred_{model}_weather_all_runs.csv")
        for _, group in frame.groupby(["condition", "seed"]):
            align(group.sort_values("Datetime"), test, mask)
    return "61 official runs aligned to 29045 timestamps, actuals and common eligibility; 1771745 forecasts; 1771379 scored"


def tc10():
    # Known hand-computed case: eligible y=10,20,0; errors=2,-4,-3.
    y = np.array([10.,20.,0.,100.])
    p = np.array([8.,24.,3.,0.])
    m = np.array([True,True,True,False])
    result = evaluate(y, p, eligible=m)
    close([result[k] for k in METRICS], [3., np.sqrt(29./3.), 20.])
    test, mask = test_frame()
    for r in official_runs():
        check_scores(test.MW, r["data"].predicted_MW, mask, r["original"])
    return "Hand-computed mask/zero-target example and 183 metric checks across 61 official runs"


@lru_cache(maxsize=1)
def dm_inputs():
    dm = importlib.import_module("33_dm_holm_test")
    test, mask = test_frame()
    runs = official_runs()
    losses = {}
    for experiment, model, condition, label in dm.GROUPS:
        group = [r for r in runs if (r["experiment"],r["model"],r["condition"]) == (experiment,model,condition)]
        require(len(group) == (1 if model == "SARIMA" else 10), "DM group size")
        losses[label] = np.mean(np.stack([np.abs(test.MW.to_numpy()-r["data"].predicted_MW.to_numpy()) for r in group]), axis=0)
    return dm, test, mask, losses, pd.read_csv(DM / "sensitivity_results.csv")


def reference_dm(d, mask, lag):
    valid = d[mask]
    n = len(valid)
    mu = valid.mean()
    z = np.where(mask, d-mu, 0.)
    # Independent direct sums on full hourly grid.
    lrv = np.dot(z,z)/n
    for k in range(1, lag+1):
        lrv += 2*(lag+1-k)/(lag+1)*np.dot(z[k:],z[:-k])/n
    statistic = mu/np.sqrt(lrv/n)
    return statistic, np.log(2.)+log_ndtr(-abs(statistic))


def tc11():
    dm, test, mask, losses, stored = dm_inputs()
    require(len(stored) == 15 and not stored.duplicated(["test_id","hac_lag"]).any(), "DM result count")
    loss_file = pd.read_csv(DM / "loss_differential.csv")
    align(loss_file, test, mask)
    d0 = np.array([1.,2.,100.,3.,4.,5.])
    m0 = np.array([True,True,False,True,True,True])
    for lag in [0, 2]:
        ref, lp = reference_dm(d0,m0,lag)
        actual = dm.dm_test(d0,m0,lag)
        close([actual["dm_statistic"],actual["log_p_value"]],[ref,lp])
    for code, a, b, _ in dm.PAIRS:
        d = losses[a]-losses[b]
        close(loss_file.loc[mask, code], d[mask], atol=1e-7)
        require(loss_file.loc[~mask, code].isna().all(), "Excluded loss differential not missing")
        for lag in dm.LAGS:
            ref, lp = reference_dm(d,mask,lag)
            actual = dm.dm_test(d,mask,lag)
            row = stored.loc[(stored.test_id == code)&(stored.hac_lag == lag)].iloc[0]
            close([actual["dm_statistic"],actual["log_p_value"]],[ref,lp],atol=1e-7)
            close([row.dm_statistic,row.log_p_value],[ref,lp],atol=1e-7)
    return "Synthetic missing-grid example plus all 15 DM statistics and log p-values reproduced"


def tc12():
    dm, _, _, _, stored = dm_inputs()
    p = np.array([.01,.04,.001,.2,.03])
    raw = pd.DataFrame({"log_p_value":np.log(p),"lower_loss_model":["A"]*5})
    adjusted = dm.holm_adjust(raw)
    reject, expected, _, _ = multipletests(p, alpha=.05, method="holm")
    close(adjusted.adjusted_p_value, expected)
    np.testing.assert_array_equal(adjusted.reject_h0_holm.to_numpy(),reject)
    # Test very small probabilities using independent log-domain Holm loop.
    for lag in dm.LAGS:
        rows = stored.loc[stored.hac_lag == lag].copy()
        logs = rows.log_p_value.to_numpy()
        order = np.argsort(logs)
        ref = np.empty(len(logs))
        last = -np.inf
        for rank, i in enumerate(order):
            last = max(last, logs[i]+np.log(len(logs)-rank))
            ref[i] = min(0., last)
        got = dm.holm_adjust(rows)
        close(got.log_adjusted_p_value, ref)
        close(rows.log_adjusted_p_value, ref)
        np.testing.assert_array_equal(flags(rows.reject_h0_holm), ref < np.log(.05))
    return "Holm checked against statsmodels and all 15 stored log-adjusted p-values; underflow handled"


def tc13():
    base, _ = datasets()
    test, mask = test_frame()
    pred = pd.read_csv(NAIVE / "naive_predictions.csv")
    align(pred, test, mask)
    scores = pd.read_csv(NAIVE / "naive_metrics.csv")
    require(len(scores) == 3, "Naive metric rows")
    for lag in [1,24,168]:
        label = f"Naive {lag}h"
        expected = base.MW.shift(lag).reindex(test.index).to_numpy()
        close(pred[label], expected, rtol=0)
        check_scores(test.MW, pred[label], mask, scores.loc[scores.model == label].iloc[0])
    return "3 Naive series, 87135 forecasts, 87117 scored; correct 1/24/168-hour shifts and metrics"


def tc14():
    base, _ = datasets()
    model = importlib.import_module("34_literature_experiment")
    dev = base.loc[base.index < TEST_START]
    val = dev.iloc[-int(len(dev)*.1):]
    test, test_mask = test_frame()
    definition = read_json(TN09 / "inherited_features.json")
    config = read_json(TN09 / "experiment_config.json")
    vs = read_json(TN09 / "summary.json")
    ts = read_json(TN09 / "test_summary.json")
    require(definition["features"] == model.EXTRA and config["config"] == model.CONFIG and ts["config"] == model.CONFIG, "Locked feature/config mismatch")
    require(vs["validation_decision"] == "SELECT_FOR_SUPPLEMENTARY_TEST" and not vs["test_used_for_selection"] and not ts["test_used_for_selection"], "Validation decision")
    require(not ts["official_model_changed"], "Official model changed")
    extended = model.make_features(base)
    for w in [6,12]:
        hist = np.lib.stride_tricks.sliding_window_view(base.MW.to_numpy(float),w)[:-1]
        close(extended[f"rolling_mean_{w}"].iloc[w:],hist.mean(axis=1),atol=1e-6,rtol=1e-9)
        close(extended[f"rolling_std_{w}"].iloc[w:],hist.std(axis=1,ddof=1),atol=1e-5,rtol=1e-7)
    max_csv_delta = 0.0
    max_raw_metric_delta = 0.0
    max_restored_metric_delta = 0.0
    for kind, frame, mask, train_n, train_valid_n, summary_file in [
        ("validation",val,eligible_mask(val.index,evaluation=True),104550,104525,"improvement_summary.csv"),
        ("test",test,test_mask,116167,116139,"test_improvement_summary.csv")]:
        pred = pd.read_csv(TN09 / f"{kind}_predictions.csv")
        align(pred,frame,mask)
        metrics = pd.read_csv(TN09 / f"{kind}_metrics.csv")
        require(len(metrics)==20 and not metrics.duplicated(["condition","seed"]).any(), "TN09 run count")
        require(set(metrics.condition)=={"Base","Inherited"}, "TN09 conditions")
        values = {}
        for condition,nf in [("Base",18),("Inherited",22)]:
            group = metrics.loc[metrics.condition==condition].sort_values("seed")
            require(group.seed.tolist()==SEEDS and (group.n_features==nf).all(), "TN09 seeds/features")
            require((group.train_rows==train_n).all() and (group.eligible_train_rows==train_valid_n).all(), "TN09 training counts")
            checked = []
            # XGBoost predict() produces float32. TN09 stores those arrays
            # directly in CSV; pandas' default float64 read does not restore
            # the exact original binary float32 values.
            # Validation also used float32 targets; Test used float64 targets.
            target = frame.MW.to_numpy(dtype=np.float32 if kind == "validation" else np.float64)
            for seed in SEEDS:
                raw = pred[f"{condition.lower()}_seed_{seed}"].to_numpy(dtype=np.float64)
                restored32 = raw.astype(np.float32)
                restored = restored32.astype(np.float64)
                require(np.isfinite(restored).all(), "Nonfinite TN09 forecast")
                # Verify restoration changes each decimal by at most half
                # of its adjacent float32 spacing (plus float64 roundoff).
                toward = np.where(raw >= restored, np.float32(np.inf), np.float32(-np.inf))
                adjacent = np.nextafter(restored32, toward).astype(np.float64)
                limit = 0.5 * np.abs(adjacent - restored) + 2 * np.abs(np.spacing(raw))
                error = np.abs(raw - restored)
                require((error <= limit).all(), "Invalid float32 restoration")
                max_csv_delta = max(max_csv_delta, float(error.max()))
                stored = group.loc[group.seed == seed].iloc[0]
                original = np.asarray([stored[k] for k in METRICS], dtype=float)
                raw_scores = independent_metrics(target, raw, mask)
                max_raw_metric_delta = max(max_raw_metric_delta, float(np.abs(raw_scores - original).max()))
                # Keep the original numerical comparison tolerances unchanged.
                scores = check_scores(target, restored, mask, stored)
                max_restored_metric_delta = max(max_restored_metric_delta, float(np.abs(scores - original).max()))
                checked.append(scores)
            values[condition] = np.stack(checked)
        delta = values["Base"]-values["Inherited"]
        agg = pd.read_csv(TN09 / summary_file).set_index("metric").loc[METRICS]
        close(agg.base_mean,values["Base"].mean(axis=0),atol=1e-5,rtol=1e-8)
        close(agg.inherited_mean,values["Inherited"].mean(axis=0),atol=1e-5,rtol=1e-8)
        np.testing.assert_array_equal(agg.improved_pairs.to_numpy(),(delta>0).sum(axis=0))
        if kind=="validation":
            require(delta[0,0]>0 and delta[:,0].mean()>0 and (delta[:,0]>0).sum()>=6, "Validation selection rule")
    return ("4 causal inherited features; 40 runs verified; locked Validation selection; no model replacement; "
            f"float32 CSV restoration: max forecast delta={max_csv_delta:.9g} MW; "
            f"max raw metric delta={max_raw_metric_delta:.9g}; "
            f"max restored metric delta={max_restored_metric_delta:.9g}; unchanged atol=1e-5, rtol=1e-8")


CASES = [
("TC01","Read input data","Official base/weather CSV","Correct dimensions, finite hourly data",tc01,"data/processed/pjme_features*.csv"),
("TC02","Duplicate timestamps","Raw load and metadata","4 duplicate extras resolved; no processed duplicate",tc02,"data/raw/PJME_hourly.csv; imputation_metadata.csv"),
("TC03","Missing data","Raw load and metadata","30 missing hours filled from past; excluded targets",tc03,"data/raw/PJME_hourly.csv; imputation_metadata.csv"),
("TC04","Data split","Base/weather and eligibility metadata","Chronological split and expected counts",tc04,"_tuning_shared.py; data/processed"),
("TC05","Lag features","Raw reconstructed load","Lag 1,24,168 equal past values",tc05,"pjme_features.csv"),
("TC06","Leakage checks","Load and weather provenance","Past-only features under stated timezone assumptions",tc06,"weather_metadata.csv; weather_audit/TN02_WEATHER_R01"),
("TC07","Scaling","Current LSTM scaler blocks and datasets","Fit Train only; transform Validation/Test",tc07,"20_test_lstm_tuned.py; 23_test_weather_lstm.py"),
("TC08","Seeds","Official and TN09 metric files","Complete unique seeds; SARIMA once",tc08,"reports/test_tuned; reports/test_weather; reports/TN09"),
("TC09","Forecast alignment","Official prediction CSV files","Same hourly targets and mask",tc09,"reports/test_tuned; reports/test_weather"),
("TC10","MAE RMSE MAPE","Synthetic example and official predictions","Correct independent metrics within tolerance",tc10,"_tuning_shared.py; official metrics CSV"),
("TC11","Diebold-Mariano","Synthetic example and official loss series","15 DM statistics/log p-values match independent HAC",tc11,"33_dm_holm_test.py; reports/TN08"),
("TC12","Holm-Bonferroni","Known p-values and stored log p-values","Reference Holm results and rejection decisions",tc12,"33_dm_holm_test.py; sensitivity_results.csv"),
("TC13","Naive baseline","Official load and TN03 forecasts","Correct lag and scores for 3 baselines",tc13,"reports/TN03/TN03_R01"),
("TC14","Inherited method","TN09 definitions, predictions and metrics","Causal features, matched scores and locked decision",tc14,"reports/TN09/TN09_R01; 34_literature_experiment.py"),
]


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    cases = [{"test_id":i,"name":n,"input":inp,"expected":exp,"evidence":ev} for i,n,inp,exp,fn,ev in CASES]
    pd.DataFrame(cases).to_csv(OUT/"test_cases.csv",index=False)
    rows = []
    print("TN15A - 14 TEST CASES (NO RETRAINING)",flush=True)
    for case, (_,_,_,_,fn,_) in zip(cases,CASES):
        try:
            actual = fn()
            status = "PASS"
        except Exception as exc:
            status = "FAIL"
            actual = f"{type(exc).__name__}: {exc}"[:1500]
        rows.append({**case,"actual":actual,"status":status})
        print(f"[{status}] {case['test_id']} {case['name']}: {actual}",flush=True)
        pd.DataFrame(rows).to_csv(OUT/"test_results.csv",index=False)
    passed = sum(row["status"]=="PASS" for row in rows)
    summary = {"experiment":"TN15A","status":"PASS" if passed==len(CASES) else "FAIL",
               "total_cases":len(CASES),"passed":passed,"failed":len(CASES)-passed,
               "retrained_models":0,"failed_cases":[r["test_id"] for r in rows if r["status"]=="FAIL"],
               "limitations":["Weather causality assumes UTC-5/-4; exact DST and real-time availability unresolved.",
                              "Saved predictions and current code blocks verified; historical training execution not reconstructed.",
                              "Reproduction of representative trained models is handled separately in TN16."]}
    (OUT/"summary.json").write_text(json.dumps(summary,indent=2,ensure_ascii=False),encoding="utf-8")
    print(json.dumps(summary,indent=2,ensure_ascii=False))
    print("Ket qua:",OUT)
    if passed != len(CASES):
        raise SystemExit(1)


if __name__=="__main__":
    main()
