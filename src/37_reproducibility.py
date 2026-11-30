"""TN16: representative reproducibility checks; keep official results unchanged."""
import argparse
import hashlib
import importlib
import importlib.metadata
import json
import os
import platform
import subprocess
import sys
from pathlib import Path
import numpy as np
import pandas as pd
from _tuning_shared import load_data, eligible_mask, evaluate, TEST_START

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "reports/TN16"
TUNED = ROOT / "reports/test_tuned"
METRICS = ["MAE", "RMSE", "MAPE (%)"]
SPECS = [
    ("SARIMA", "18_test_sarima_tuned", "sarima", None),
    ("XGBoost", "19_test_xgboost_tuned", "xgboost", 1),
    ("LSTM", "20_test_lstm_tuned", "lstm", 1),
]
TOLERANCES = {
    "SARIMA": {"absolute": [0.01, 0.01, 0.0001], "relative": 0.0},
    "XGBoost": {"absolute": [0.01, 0.01, 0.0001], "relative": 0.0},
    "LSTM": {"absolute": [0.01, 0.01, 0.0001], "relative": 0.01},
}
SARIMA_CONFIG = {"order":[2,0,1],"seasonal_order":[1,0,1,24],"trend":"c",
                 "enforce_stationarity":False,"enforce_invertibility":False,"maxiter":200,"fit_hours":8760}
XGB_CONFIG = {"n_estimators":500,"max_depth":8,"learning_rate":0.1,"subsample":0.8,
              "n_jobs":2,"objective":"reg:squarederror","tree_method":"hist"}
LSTM_CONFIG = {"lookback":24,"units":16,"dense_units":8,"learning_rate":0.001,
               "batch_size":64,"dropout":0.0,"max_epochs":15,"patience":3,
               "shuffle":True,"loss":"mse","optimizer":"Adam","restore_best_weights":True}
CONFIGS = {"SARIMA":SARIMA_CONFIG,"XGBoost":XGB_CONFIG,"LSTM":LSTM_CONFIG}


def dump(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")


def sha256(path):
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024*1024), b""):
            h.update(chunk)
    return h.hexdigest()


def git(*args):
    try:
        return subprocess.check_output(["git",*args],cwd=ROOT,text=True,stderr=subprocess.DEVNULL).strip()
    except (OSError,subprocess.CalledProcessError):
        return None


def relative(path):
    return str(path.relative_to(ROOT))


def worker(name):
    model, module, folder, seed = next(x for x in SPECS if x[0]==name)
    destination = OUT / "representative" / folder
    destination.mkdir(parents=True, exist_ok=True)
    original = importlib.import_module(module)
    original.OUT = destination
    if seed is not None:
        original.SEEDS = [seed]
    if name == "LSTM":
        dump(OUT/"lstm_runtime.json",{"keras_backend": original.keras.backend.backend(),
                                      "OMP_NUM_THREADS":os.environ.get("OMP_NUM_THREADS"),
                                      "KERAS_BACKEND":os.environ.get("KERAS_BACKEND")})
    original.main()
    # The original scripts label some plots "10 runs". Those are not applicable
    # to this single-seed replay; retain only meaningful individual plots.
    for filename in ["metrics_10_runs.png","boxplot_metrics.png"]:
        path = destination/filename
        if path.exists():
            path.unlink()


def capture_environment():
    packages = {}
    for name in ["numpy","pandas","scipy","scikit-learn","statsmodels","xgboost",
                 "keras","tensorflow","tensorflow-macos","torch","matplotlib","optuna"]:
        try:
            packages[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            packages[name] = None
    files = [
        "data/raw/PJME_hourly.csv","data/raw/pjme_weather_hourly.csv",
        "data/processed/pjme_features.csv","data/processed/pjme_features_weather.csv",
        "data/processed/imputation_metadata.csv","data/processed/weather_metadata.csv",
        "data/raw/weather_audit/TN02_WEATHER_R01/weather_mean_before_imputation.csv",
    ]
    data = {}
    for name in files:
        path = ROOT/name
        data[name] = {"sha256":sha256(path),"bytes":path.stat().st_size} if path.is_file() else None
    return {"python_version":platform.python_version(),"python_executable":sys.executable,
            "os":platform.platform(),"architecture":platform.machine(),
            "processor":platform.processor(),"logical_cpu_count":os.cpu_count(),
            "packages":packages,"git_commit":git("rev-parse","HEAD"),"git_branch":git("branch","--show-current"),
            "git_status_tracked":git("status","--porcelain","--untracked-files=no"),
            "environment_variables":{k:os.environ.get(k) for k in ["KERAS_BACKEND","OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS","PYTHONHASHSEED"]},
            "data":data,"source_sha256":{relative(p):sha256(p) for p in sorted((ROOT/"src").glob("*.py"))},
            "note":"Current environment and data fingerprint at TN16; not a retrospective guarantee of the original environment."}


def manifest():
    rows=[]
    def add(name, script, args="", seed="", config=None, outputs="", purpose=""):
        path=ROOT/"src"/script
        rows.append({"experiment":name,"script":relative(path),"command":f"python3 src/{script} {args}".strip(),
                     "seed":seed,"config":json.dumps(config or {},ensure_ascii=False),
                     "output":outputs,"purpose":purpose,"source_sha256":sha256(path)})
    add("SARIMA tuning","10_gridsearch_sarima.py","--mode full --representative","not applicable",SARIMA_CONFIG,
        "reports/tuning_official","Representative validation comparison; not rerun in TN16")
    add("XGBoost tuning","11_optuna_xgboost.py","--mode full --representative","42",XGB_CONFIG,
        "reports/tuning_official","Representative validation comparison; not rerun in TN16")
    add("LSTM tuning","12_optuna_lstm.py","--mode full --representative","42",LSTM_CONFIG,
        "reports/tuning_official","Representative validation comparison; not rerun in TN16")
    for name,module,folder,seed in SPECS:
        add("Official "+name,module+".py","","not applicable" if seed is None else "1-10",CONFIGS[name],
            "reports/test_tuned/"+folder,"Original full experiment command; TN16 calls same main with isolated output and representative seed")
    add("Weather XGBoost","22_test_weather_xgboost.py","","1-10",XGB_CONFIG,"reports/test_weather/xgboost","Original weather comparison")
    add("Weather LSTM","23_test_weather_lstm.py","","1-10",LSTM_CONFIG,"reports/test_weather/lstm","Original weather comparison")
    for name,script,outputs,seed in [
        ("Official summary","21_summary_test_tuned.py","reports/test_tuned/comparison","1-10"),
        ("Weather summary","24_summary_weather.py","reports/test_weather/comparison","1-10"),
        ("Descriptive statistics","25_descriptive_statistics.py","reports/descriptive_statistics","1-10"),
        ("TN03","32_naive_baselines.py","reports/TN03/TN03_R01","not applicable"),
        ("TN08","33_dm_holm_test.py","reports/TN08/TN08_R01","stored runs"),
        ("TN09 Validation","34_literature_experiment.py","reports/TN09/TN09_R01","1-10"),
        ("TN09 supplementary Test","35_literature_supplementary_test.py","reports/TN09/TN09_R01","1-10"),
        ("TN15A","36_test_cases.py","reports/TN15A","stored runs"),
        ("TN16","37_reproducibility.py","reports/TN16","SARIMA once; XGBoost/LSTM seed 1"),
    ]:
        config = XGB_CONFIG if name.startswith("TN09") else (CONFIGS if name=="TN16" else {})
        add(name,script,"",seed,config,outputs,"Command reference; only TN16 representative replays executed here")
    return pd.DataFrame(rows)


def load_reference(model, folder, seed, test, mask):
    filename = "pred_sarima.csv" if seed is None else f"pred_{folder}_seed_{seed}.csv"
    metricfile = f"metrics_{folder}.csv"
    path = TUNED/folder
    original = pd.read_csv(path/metricfile)
    if seed is not None:
        original = original.loc[original.seed==seed]
    if len(original)!=1:
        raise ValueError("Reference metric row not unique")
    return filename, metricfile, original.iloc[0], read_prediction(path/filename,model,test,mask)


def read_prediction(path,model,test,mask):
    frame = pd.read_csv(path,parse_dates=["Datetime"])
    if not pd.DatetimeIndex(frame.Datetime).equals(test.index):
        raise ValueError(f"Timestamp mismatch: {path}")
    np.testing.assert_allclose(frame.actual_MW,test.MW,rtol=0,atol=1e-8)
    flags=frame.eligible_evaluation.astype(str).str.lower().map({"true":True,"false":False,"1":True,"0":False})
    if flags.isna().any():
        raise ValueError("Invalid eligibility flag")
    np.testing.assert_array_equal(flags.to_numpy(dtype=bool),mask)
    raw=frame.predicted_MW.to_numpy(dtype=float)
    if not np.isfinite(raw).all():
        raise ValueError("Nonfinite prediction")
    return raw if model=="SARIMA" else raw.astype(np.float32).astype(float)


def scores_from_csv(test,pred,mask,stored):
    actual=evaluate(test.MW,pred,eligible=mask)
    np.testing.assert_allclose([actual[k] for k in METRICS],[float(stored[k]) for k in METRICS],rtol=1e-8,atol=1e-5)
    return actual


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    tn15=json.loads((ROOT/"reports/TN15A/summary.json").read_text(encoding="utf-8"))
    if tn15["status"]!="PASS" or tn15["passed"]!=14:
        raise ValueError("TN15A must PASS before TN16")
    print("TN16 - KIEM CHUNG KHA NANG TAI LAP",flush=True)
    print("Fixed representatives: SARIMA once; XGBoost seed 1; LSTM seed 1.",flush=True)
    print("Fixed tolerance:",json.dumps(TOLERANCES),flush=True)
    env=capture_environment()
    dump(OUT/"environment.json",env)
    manifest().to_csv(OUT/"experiment_manifest.csv",index=False)
    data=load_data()
    test=data.loc[data.index>=TEST_START]
    mask=eligible_mask(test.index,evaluation=True)
    assert len(test)==29045 and int(mask.sum())==29039
    rows=[]
    model_results=[]
    # Snapshot reference hashes before all replays to detect any modification.
    originals={p:sha256(p) for _,_,folder,_ in SPECS for p in (TUNED/folder).glob("*.csv")}
    for model,module,folder,seed in SPECS:
        print("\n"+"="*60+"\nREPRODUCE "+model+"\n"+"="*60,flush=True)
        status="FAIL"
        error=None
        command=[sys.executable,str(Path(__file__).resolve()),"--worker",model]
        dest=OUT/"representative"/folder
        dest.mkdir(parents=True,exist_ok=True)
        log=dest/"run.log"
        try:
            filename,metricfile,reference_row,reference_pred=load_reference(model,folder,seed,test,mask)
            original_scores=scores_from_csv(test,reference_pred,mask,reference_row)
            # Remove stale replay outputs so a failed replay cannot appear successful.
            for file in [dest/filename,dest/metricfile]:
                if file.exists():
                    file.unlink()
            with log.open("w",encoding="utf-8") as fp:
                process=subprocess.Popen(command,cwd=ROOT,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,
                                         text=True,encoding="utf-8",errors="replace",bufsize=1)
                for line in process.stdout:
                    fp.write(line)
                    fp.flush()
                    print(line,end="",flush=True)
                code=process.wait()
            if code!=0:
                raise RuntimeError(f"Replay exited with code {code}; see {relative(log)}")
            replay=pd.read_csv(dest/metricfile)
            if len(replay)!=1 or (seed is not None and int(replay.iloc[0].seed)!=seed):
                raise ValueError("Invalid representative metric row")
            replay_pred=read_prediction(dest/filename,model,test,mask)
            replay_scores=scores_from_csv(test,replay_pred,mask,replay.iloc[0])
            diffs=replay_pred[mask]-reference_pred[mask]
            forecast_mae=float(np.abs(diffs).mean())
            forecast_max=float(np.abs(diffs).max())
            exact=bool(np.array_equal(replay_pred,reference_pred))
            local=[]
            for j,k in enumerate(METRICS):
                a,b=float(original_scores[k]),float(replay_scores[k])
                difference=abs(b-a)
                tol=max(TOLERANCES[model]["absolute"][j],abs(a)*TOLERANCES[model]["relative"])
                local.append({"model":model,"seed":seed if seed is not None else "NA",
                              "metric":k,"original":a,"reproduced":b,"absolute_difference":difference,
                              "relative_difference_percent":100*difference/abs(a) if a else None,
                              "allowed_difference":tol,"status":"PASS" if difference<=tol else "FAIL",
                              "prediction_mae_difference_MW":forecast_mae,"prediction_max_difference_MW":forecast_max,
                              "predictions_exact_equal":exact,"log":relative(log)})
            rows.extend(local)
            status="PASS" if all(r["status"]=="PASS" for r in local) else "FAIL"
            print(pd.DataFrame(local)[["metric","original","reproduced","absolute_difference","allowed_difference","status"]].to_string(index=False),flush=True)
        except Exception as exc:
            error=f"{type(exc).__name__}: {exc}"
            rows.append({"model":model,"seed":seed if seed is not None else "NA","metric":"execution","status":"FAIL","error":error,"log":relative(log)})
            print(error,flush=True)
        model_results.append({"model":model,"seed":seed,"status":status,"error":error})
        pd.DataFrame(rows).to_csv(OUT/"reproduction_results.csv",index=False)
    unchanged=all(p.is_file() and sha256(p)==h for p,h in originals.items())
    data_unchanged=all(info is None or ((ROOT/name).is_file() and sha256(ROOT/name)==info["sha256"]) for name,info in env["data"].items())
    runtime=OUT/"lstm_runtime.json"
    if runtime.is_file():
        env["lstm_runtime"]=json.loads(runtime.read_text(encoding="utf-8"))
    dump(OUT/"environment.json",env)
    passed=sum(r["status"]=="PASS" for r in model_results)
    summary={"experiment":"TN16","status":"PASS" if passed==3 and unchanged and data_unchanged else "FAIL",
             "representative_models":3,"passed_models":passed,"failed_models":3-passed,
             "metric_checks":sum(r["metric"] in METRICS for r in rows),
             "passed_metric_checks":sum(r["metric"] in METRICS and r["status"]=="PASS" for r in rows),
             "test_rows":len(test),"eligible_test_rows":int(mask.sum()),
             "fixed_tolerances":TOLERANCES,"models":model_results,"official_csv_unchanged":unchanged,
             "input_data_unchanged":data_unchanged,
             "scope":"Representative metric repeatability under current environment; not proof of all 61 runs or cross-platform bitwise determinism."}
    dump(OUT/"summary.json",summary)
    print("\nTONG HOP TN16")
    print(json.dumps(summary,indent=2,ensure_ascii=False))
    print("Ket qua:",OUT)
    if summary["status"]!="PASS":
        raise SystemExit(1)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--worker",choices=[x[0] for x in SPECS])
    args=parser.parse_args()
    if args.worker:
        worker(args.worker)
    else:
        main()
