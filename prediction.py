# -*- coding: utf-8 -*-
"""
prediction_core.py
单场站预测核心：构造卫星特征、加载 sat2tower 蒸馏模型、输出 CSV。
"""

import json
from pathlib import Path
from typing import Sequence, Dict, List, Optional

import numpy as np
import pandas as pd
import joblib
import lightgbm as lgb  # 为了反序列化 LGBM 模型

BASE_DIR = Path(__file__).resolve().parent
RESULTS_DIR = BASE_DIR / "results"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

_CFG_CACHE: Optional[dict] = None


# ----------------------------------------------------------------------
#   特征构造 & 物理约束
# ----------------------------------------------------------------------
def build_satellite_features_with_multi_scale(
    sat_df: pd.DataFrame,
    win_hours_list: Sequence[int] = (6, 24, 72),
) -> pd.DataFrame:
    """与训练阶段一致的卫星特征。"""
    df = sat_df.copy()
    if "time" not in df.columns:
        raise ValueError("卫星/气象 CSV 中必须包含 'time' 列")
    df["time"] = pd.to_datetime(df["time"], errors="coerce")

    def find_col(substring: str) -> str:
        for c in df.columns:
            if substring in c:
                return c
        raise ValueError("未找到包含 '%s' 的列" % substring)

    temp_col = find_col("temperature_2m")
    rh_col = find_col("relative_humidity_2m")
    pres_col = find_col("surface_pressure")
    ws10_col = find_col("wind_speed_10m")
    ws100_col = find_col("wind_speed_100m")
    wd10_col = find_col("wind_direction_10m")
    wd100_col = find_col("wind_direction_100m")

    df["temp"] = pd.to_numeric(df[temp_col], errors="coerce")
    df["rh"] = pd.to_numeric(df[rh_col], errors="coerce")
    df["pressure"] = pd.to_numeric(df[pres_col], errors="coerce")
    df["ws10"] = pd.to_numeric(df[ws10_col], errors="coerce")
    df["ws100"] = pd.to_numeric(df[ws100_col], errors="coerce")
    df["wd10"] = pd.to_numeric(df[wd10_col], errors="coerce")
    df["wd100"] = pd.to_numeric(df[wd100_col], errors="coerce")

    feats = pd.DataFrame(index=df.index)

    # 基础风速
    feats["ws10"] = df["ws10"]
    feats["ws100"] = df["ws100"]
    feats["ws_diff"] = df["ws100"] - df["ws10"]
    feats["ws_avg"] = (df["ws10"] + df["ws100"]) / 2.0

    # 剪切比 & alpha
    ratio = df["ws100"] / (df["ws10"] + 1e-6)
    feats["ws_shear_ratio"] = ratio
    alpha = pd.Series(np.nan, index=df.index, dtype="float64")
    valid = ratio > 0
    alpha[valid] = np.log(ratio[valid]) / np.log(100.0 / 10.0)
    feats["alpha"] = alpha

    # 温度 / 湿度 / 压强
    feats["temp"] = df["temp"]
    feats["rh"] = df["rh"]
    feats["pressure"] = df["pressure"]

    # 空气密度 + 功率相关
    pressure_pa = df["pressure"] * 100.0
    temp_k = df["temp"] + 273.15
    air_density = pressure_pa / (287.05 * temp_k + 1e-6)
    feats["air_density"] = air_density

    feats["ws10_cubed"] = df["ws10"] ** 3
    feats["ws100_cubed"] = df["ws100"] ** 3
    feats["rho_ws10_cubed"] = feats["air_density"] * feats["ws10_cubed"]
    feats["rho_ws100_cubed"] = feats["air_density"] * feats["ws100_cubed"]

    # 风向 sin/cos
    for prefix, col in [("wd10", "wd10"), ("wd100", "wd100")]:
        rad = np.deg2rad(df[col])
        feats["%s_sin" % prefix] = np.sin(rad)
        feats["%s_cos" % prefix] = np.cos(rad)

    # 时间特征
    feats["hour"] = df["time"].dt.hour
    feats["month"] = df["time"].dt.month
    feats["dayofyear"] = df["time"].dt.dayofyear
    feats["sin_month"] = np.sin(2 * np.pi * feats["month"] / 12.0)
    feats["cos_month"] = np.cos(2 * np.pi * feats["month"] / 12.0)
    feats["sin_doy"] = np.sin(2 * np.pi * feats["dayofyear"] / 365.0)
    feats["cos_doy"] = np.cos(2 * np.pi * feats["dayofyear"] / 365.0)

    # 多尺度 rolling
    roll_base_cols = [
        "ws10", "ws100", "ws_diff", "ws_avg",
        "temp", "rh", "pressure",
        "air_density",
        "ws10_cubed", "ws100_cubed",
        "rho_ws10_cubed", "rho_ws100_cubed",
    ]
    roll_feats = {}
    for win_h in win_hours_list:
        win = int(win_h * 4)   # 15min*4 = 1h
        for col in roll_base_cols:
            r = feats[col].rolling(win, min_periods=1)
            roll_feats["%s_roll_mean_%dh" % (col, win_h)] = r.mean().values
            roll_feats["%s_roll_std_%dh" % (col, win_h)] = r.std().fillna(0.0).values
            roll_feats["%s_roll_min_%dh" % (col, win_h)] = r.min().values
            roll_feats["%s_roll_max_%dh" % (col, win_h)] = r.max().values

    for win_h in win_hours_list:
        win = int(win_h * 4)
        for col in ["wd10_sin", "wd10_cos", "wd100_sin", "wd100_cos"]:
            roll_feats["%s_roll_mean_%dh" % (col, win_h)] = (
                feats[col].rolling(win, min_periods=1).mean().values
            )

    if roll_feats:
        roll_df = pd.DataFrame(roll_feats, index=feats.index)
        feats = pd.concat([feats, roll_df], axis=1)

    feats["time"] = df["time"]
    return feats


def apply_sat2tower_to_sat_feats(
    sat_feats: pd.DataFrame,
    sat2tower_models: Dict[str, lgb.LGBMRegressor],
    sat_feature_cols: List[str],
) -> pd.DataFrame:
    """使用 sat2tower 模型在卫星特征上生成 sat2tower_* 伪塔风速。"""
    feats = sat_feats.copy()
    missing = [c for c in sat_feature_cols if c not in feats.columns]
    if missing:
        raise ValueError("缺少 sat2tower 输入特征列: %s" % missing)
    X_all = feats[sat_feature_cols].values
    for ws_col, model in sat2tower_models.items():
        new_col = "sat2tower_%s" % ws_col
        print("[SAT2TOWER] 生成伪塔特征列:", new_col)
        feats[new_col] = model.predict(X_all)
    return feats


def apply_physical_constraints(pred: np.ndarray, capacity: float) -> np.ndarray:
    pred = np.asarray(pred, dtype=float)
    pred = np.maximum(pred, 0.0)
    pred = np.minimum(pred, float(capacity))
    return pred


# ----------------------------------------------------------------------
#   config / 天气 / 模型加载
# ----------------------------------------------------------------------
def load_config(base_dir: Path) -> dict:
    candidates = [base_dir / "config.json", base_dir / "config"]
    cfg_path = None
    for p in candidates:
        if p.exists():
            cfg_path = p
            break
    if cfg_path is None:
        raise FileNotFoundError("未找到 config.json 或 config")
    with open(cfg_path, "r", encoding="utf-8") as f:
        return json.load(f)


def get_cfg_cached() -> dict:
    global _CFG_CACHE
    if _CFG_CACHE is None:
        _CFG_CACHE = load_config(BASE_DIR)
    return _CFG_CACHE


def load_future_weather(weather_root: Path, station_id: str) -> pd.DataFrame:
    cand = sorted(weather_root.glob("%s_15min.csv" % station_id))
    if not cand:
        raise FileNotFoundError("[%s] weather 中未找到 %s_15min.csv" % (station_id, station_id))
    fpath = cand[0]
    print("[%s] 使用未来气象文件: %s" % (station_id, fpath.name))
    df_raw = pd.read_csv(fpath)

    if "time" in df_raw.columns:
        df_raw["time"] = pd.to_datetime(df_raw["time"])
    elif "DATE_TIME" in df_raw.columns:
        df_raw["DATE_TIME"] = pd.to_datetime(df_raw["DATE_TIME"])
        df_raw = df_raw.rename(columns={"DATE_TIME": "time"})
    else:
        raise ValueError("[%s] 未来气象 CSV 中缺少 'time' 或 'DATE_TIME' 列" % station_id)

    feats = build_satellite_features_with_multi_scale(df_raw, win_hours_list=(6, 24, 72))
    feats["time"] = df_raw["time"]
    feats = feats.dropna().reset_index(drop=True)
    return feats


def load_trained_model(param_root: Path, station_id: str):
    pkl_path = param_root / ("lightgbm_sat2tower_distill_optuna_contract_%s.pkl" % station_id)
    if not pkl_path.exists():
        raise FileNotFoundError("[%s] 未找到模型文件: %s" % (station_id, pkl_path.name))
    print("[%s] 使用模型文件: %s" % (station_id, pkl_path.name))
    bundle = joblib.load(pkl_path)

    if isinstance(bundle, dict):
        if "student_model" in bundle and "student_feature_cols" in bundle:
            return (
                bundle["student_model"],
                bundle["student_feature_cols"],
                bundle.get("sat2tower_models", {}),
                bundle.get("sat2tower_feature_cols", []),
            )
        if "model" in bundle and "feature_cols" in bundle:
            # 纯卫星模型
            return bundle["model"], bundle["feature_cols"], {}, []

    raise TypeError("[%s] pkl 结构不符合预期" % station_id)


# ----------------------------------------------------------------------
#   单场站预测 & 生成 CSV
# ----------------------------------------------------------------------
def predict_for_station(station_id: str, cfg: dict, base_dir: Path = BASE_DIR) -> None:
    """对单个场站进行预测，并生成 2 个 CSV。"""
    if "stations" not in cfg:
        raise KeyError("config 中缺少 'stations' 字段")
    stations_cfg = cfg["stations"]
    if station_id not in stations_cfg:
        raise KeyError("config 中未找到场站 %s 配置" % station_id)

    scfg = stations_cfg[station_id]
    capacity = scfg.get("capacity")
    if capacity is None:
        raise KeyError("场站 %s 未设置 capacity" % station_id)
    target_col = scfg.get("target_col", "ACTIVE_POWER")

    weather_root = base_dir / "forecast_data"
    param_root = base_dir / "parameter"

    # 1) 卫星特征
    sat_feats = load_future_weather(weather_root, station_id)

    # 2) 模型
    student_model, student_feature_cols, sat2tower_models, sat2tower_feature_cols = \
        load_trained_model(param_root, station_id)

    # 3) sat2tower 伪塔特征
    print("[%s] 应用 sat2tower 映射 ..." % station_id)
    feats_enh = apply_sat2tower_to_sat_feats(
        sat_feats=sat_feats,
        sat2tower_models=sat2tower_models,
        sat_feature_cols=sat2tower_feature_cols,
    )

    # 4) Student 输入
    missing = [c for c in student_feature_cols if c not in feats_enh.columns]
    if missing:
        raise ValueError("[%s] 缺少 Student 特征列: %s" % (station_id, missing))
    X_pred = feats_enh[student_feature_cols].values

    # 5) 预测
    print("[%s] 预测样本数=%d, 特征数=%d" % (station_id, len(feats_enh), len(student_feature_cols)))
    y_pred = student_model.predict(X_pred)
    y_pred = apply_physical_constraints(y_pred, capacity)

    out_df = pd.DataFrame({"data": feats_enh["time"], "pred_ACTIVE_POWER": y_pred})


    # 中短期 & 超短期
    MT_POINTS = 1056
    SS_POINTS = 40
    n_total = len(out_df)

    if n_total >= MT_POINTS:
        mt_df = out_df.iloc[:MT_POINTS].copy()
    else:
        print("[%s] WARNING: 样本不足 1056，中短期写入所有 %d 点" % (station_id, n_total))
        mt_df = out_df.copy()
    mt_path = RESULTS_DIR / ("%s_forecast_medium_term_%s.csv" % (station_id, target_col))
    mt_df.to_csv(mt_path, index=False, encoding="utf-8-sig")
    print("[%s] 中短期预测已保存: %s" % (station_id, mt_path))

    if n_total >= SS_POINTS:
        ss_df = out_df.iloc[:SS_POINTS].copy()
    else:
        print("[%s] WARNING: 样本不足 40，超短期写入所有 %d 点" % (station_id, n_total))
        ss_df = out_df.copy()
    ss_path = RESULTS_DIR / ("%s_forecast_super_shortterm_%s.csv" % (station_id, target_col))
    ss_df.to_csv(ss_path, index=False, encoding="utf-8-sig")
    print("[%s] 超短期预测已保存: %s" % (station_id, ss_path))
