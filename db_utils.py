# -*- coding: utf-8 -*-
"""
db_utils.py（模式 B 版）

中短期 medium_term：
    - 与合同一致：
        DATA_DATE = 当天
        DATA_TIME = 固定 05:00:00
        PRE_DATE_TIME 从“明天 00:00”起每 15min 递增 1056 条；
    - CREATE_TIME：
        优先使用调用方传入的 create_time；
        若未传，则使用 datetime.now()（整包相同）。

超短期 super_shortterm：
    - 调用 upload_forecast_to_mysql 时传入：
        data_time   = DATA_TIME[0]（起报时间）
        create_time = CREATE_TIME[0]（生成时间）
    - 在本函数中构造：
        对 i=0..n-1：
            data_dt_i   = data_time   + i*15min
            pre_dt_i    = (data_time + 15min) + i*15min
            create_dt_i = create_time + i*15min
      并拆成 DATA_DATE / DATA_TIME / PRE_DATE_TIME / CREATE_TIME。

NWP（天气）：
    - 从 forecast_data/ 读取 15min 插值后的 CSV；
    - DATA_DATE / DATA_TIME 由 df["time"] 拆分；
    - PRE_DATE_TIME = df["time"] + 1 天（与中短期一样，从“次日”开始，且精确到 15min）。
"""

import os
from pathlib import Path
from datetime import datetime, timedelta

import pandas as pd
from sqlalchemy import create_engine, text
from sqlalchemy.engine import URL

BASE_DIR = Path(__file__).resolve().parent
RESULTS_DIR = BASE_DIR / "results"

# ---------------- 数据库配置 ----------------
# 生产环境通过环境变量注入，请勿在此硬编码凭据
DB_CONFIG = {
    "host": os.getenv("MYSQL_HOST", "127.0.0.1"),
    "port": int(os.getenv("MYSQL_PORT", "3306")),
    "user": os.getenv("MYSQL_USER", ""),
    "password": os.getenv("MYSQL_PASSWORD", ""),
    "db": os.getenv("MYSQL_DB", ""),
    "charset": "utf8mb4",
}


# =====================================================================
# 数据库连接
# =====================================================================
def get_engine():
    url = URL.create(
        drivername="mysql+pymysql",
        username=DB_CONFIG["user"],
        password=DB_CONFIG["password"],
        host=DB_CONFIG["host"],
        port=DB_CONFIG["port"],
        database=DB_CONFIG["db"],
        query={"charset": DB_CONFIG["charset"]},
    )
    return create_engine(url, echo=False, future=True)


# =====================================================================
# 表名
# =====================================================================
def get_forecast_table_name(station_id: str, forecast_type: str) -> str:
    prefix = f"huanbeidl_{station_id}_zdata_wind_power_"
    if forecast_type == "medium_term":
        return prefix + "dq_result"
    elif forecast_type == "super_shortterm":
        return prefix + "cdq_result"
    else:
        raise ValueError(f"未知 forecast_type：{forecast_type}")


def get_weather_table_name(station_id: str) -> str:
    return f"huanbeidl_{station_id}_zdata_nwp_result"


def ensure_forecast_table(engine):
    return


def ensure_weather_table(engine):
    return


# =====================================================================
# CSV 加载
# =====================================================================
def load_result_csv(station_id: str, forecast_type: str, n_rows: int) -> pd.DataFrame:
    if forecast_type == "medium_term":
        fname = f"{station_id}_forecast_medium_term_ACTIVE_POWER.csv"
    else:
        fname = f"{station_id}_forecast_super_shortterm_ACTIVE_POWER.csv"

    csv_path = RESULTS_DIR / fname
    if not csv_path.exists():
        raise FileNotFoundError(f"[{station_id}] CSV 未找到: {csv_path}")

    df = pd.read_csv(csv_path).iloc[:n_rows].copy()

    rename_map = {}
    if "data" in df.columns:
        rename_map["data"] = "forecast_time"
    if "pred_ACTIVE_POWER" in df.columns:
        rename_map["pred_ACTIVE_POWER"] = "pred_active_power"
    df.rename(columns=rename_map, inplace=True)

    if "forecast_time" in df.columns:
        df["forecast_time"] = pd.to_datetime(df["forecast_time"], errors="coerce")

    return df


# =====================================================================
# 批量写入
# =====================================================================
def _bulk_upsert_dataframe(engine, table_name, df, key_cols=None, mode="ignore"):
    if df.empty:
        return

    # NaN -> None
    df = df.where(pd.notnull(df), None)
    cols = list(df.columns)
    col_str = ", ".join(cols)
    placeholders = ", ".join([f":{c}" for c in cols])

    if mode == "ignore":
        sql = text(f"INSERT IGNORE INTO {table_name} ({col_str}) VALUES ({placeholders})")
    elif mode == "insert_only":
        sql = text(f"INSERT INTO {table_name} ({col_str}) VALUES ({placeholders})")
    else:
        raise ValueError("mode 仅支持 ignore / insert_only")

    with engine.begin() as conn:
        conn.execute(sql, df.to_dict(orient="records"))


# =====================================================================
# 功率预测上传（核心逻辑）
# =====================================================================
def upload_forecast_to_mysql(
    engine,
    station_id: str,
    forecast_type: str,
    n_rows: int,
    data_time: datetime,
    create_time: datetime = None,
):
    """
    data_time:
        - medium_term：合同起报时间（当天 05:00）
        - super_shortterm：本包 DATA_TIME[0]
    create_time:
        - 若传入，则整包以此为 CREATE_TIME[0]；
        - 若不传，则使用 datetime.now()。
    """
    df = load_result_csv(station_id, forecast_type, n_rows)
    table_name = get_forecast_table_name(station_id, forecast_type)

    db_df = pd.DataFrame(index=df.index)

    # ==================== 中短期 ====================
    if forecast_type == "medium_term":
        data_date = data_time.date()
        data_time_only = data_time.time()

        if create_time is None:
            create_time = datetime.now()

        db_df["DATA_DATE"] = data_date
        db_df["DATA_TIME"] = data_time_only
        db_df["CREATE_TIME"] = create_time  # 整包相同

        # PRE_DATE_TIME：从“明天 00:00”起，每 15min 1 点，共 len(db_df) 条
        next_day = data_date + timedelta(days=1)
        start_pre = datetime(next_day.year, next_day.month, next_day.day, 0, 0, 0)
        db_df["PRE_DATE_TIME"] = [
            start_pre + timedelta(minutes=15 * i)
            for i in range(len(db_df))
        ]

    # ==================== 超短期（模式 B） ====================
    elif forecast_type == "super_shortterm":
        if create_time is None:
            create_time = datetime.now()

        n = len(df)

        # DATA_TIME 序列：从 data_time 起，每 15min 递增
        data_dt_list = [
            data_time + timedelta(minutes=15 * i) for i in range(n)
        ]

        # PRE_DATE_TIME 序列：从 data_time + 15min 起，每 15min 递增
        first_pre = data_time + timedelta(minutes=15)
        pre_dt_list = [
            first_pre + timedelta(minutes=15 * i) for i in range(n)
        ]

        # CREATE_TIME 序列：从 create_time 起，每 15min 递增
        create_dt_list = [
            create_time + timedelta(minutes=15 * i) for i in range(n)
        ]

        db_df["DATA_DATE"] = [dt.date() for dt in data_dt_list]
        db_df["DATA_TIME"] = [dt.time() for dt in data_dt_list]
        db_df["PRE_DATE_TIME"] = pre_dt_list
        db_df["CREATE_TIME"] = create_dt_list

    else:
        raise ValueError(f"未知 forecast_type：{forecast_type}")

    # 公共字段
    db_df["ACTIVE_POWER"] = df["pred_active_power"]
    db_df["OPEN_CAP"] = None
    db_df["OBJ_ID"] = station_id

    key_cols = ["OBJ_ID", "DATA_DATE", "DATA_TIME", "PRE_DATE_TIME"]

    _bulk_upsert_dataframe(
        engine,
        table_name,
        db_df,
        key_cols=key_cols,
        mode="ignore",
    )

    print(f"[{station_id}] {forecast_type} 写入 {len(db_df)} 条 → {table_name}")
    print(
        f"  DATA_TIME[0]={db_df['DATA_TIME'].iloc[0]}, "
        f"PRE_DATE_TIME[0]={db_df['PRE_DATE_TIME'].iloc[0]}, "
        f"CREATE_TIME[0]={db_df['CREATE_TIME'].iloc[0]}"
    )


# =====================================================================
# NWP 上传（已改：PRE_DATE_TIME 为 15min 分辨率完整时间）
# =====================================================================
def upload_weather_to_mysql(engine, station_id: str, data_time: datetime):
    """
    data_time：
        - 仍作为“本包起报时间”传入，但在当前实现中仅用于日志 / 对齐，
          PRE_DATE_TIME 不再简单等于 data_time，而是使用
          df['time'] + 1 天（与中短期一样从“次日时间轴”开始）。

    ⚠ 注意：
        - 要在 MySQL 中将 PRE_DATE_TIME 字段类型设置为 DATETIME，
          否则会被截断为仅日期。
    """
    weather_root = BASE_DIR / "forecast_data"
    files = list(weather_root.glob(f"{station_id}_15min.csv"))
    if not files:
        print(f"[{station_id}] 未找到天气文件")
        return

    df = pd.read_csv(files[0])
    if "time" in df.columns:
        df["time"] = pd.to_datetime(df["time"])
    elif "DATE_TIME" in df.columns:
        df["time"] = pd.to_datetime(df["DATE_TIME"])
    else:
        raise ValueError("天气文件缺少 time / DATE_TIME 列")

    table_name = get_weather_table_name(station_id)

    up = pd.DataFrame(index=df.index)
    # 观测 / 预报的原始时间轴
    up["DATA_DATE"] = df["time"].dt.date
    up["DATA_TIME"] = df["time"].dt.time

    # PRE_DATE_TIME：以 df['time'] 为基础整体 +1 天，
    # 且保留 15min 分辨率（与中短期 PRE_DATE_TIME 一致为“次日时间轴”）。
    up["PRE_DATE_TIME"] = df["time"] + pd.Timedelta(days=1)

    up["OBJ_ID"] = station_id

    # 气象要素映射
    base_map = {
        "T_2": "temperature_2m",
        "H_2": "relative_humidity_2m",
        "P": "surface_pressure",
    }
    for db_col, csv_col in base_map.items():
        if csv_col in df.columns:
            up[db_col] = df[csv_col]

    for h in [10, 20, 40, 60, 80, 100, 120, 140]:
        ws_csv = f"wind_speed_{h}m"
        wd_csv = f"wind_direction_{h}m"
        if ws_csv in df.columns:
            up[f"WS_{h}"] = df[ws_csv]
        if wd_csv in df.columns:
            up[f"WD_{h}"] = df[wd_csv]

    key_cols = ["OBJ_ID", "DATA_DATE", "DATA_TIME", "PRE_DATE_TIME"]

    _bulk_upsert_dataframe(
        engine,
        table_name,
        up,
        key_cols=key_cols,
        mode="ignore",
    )

    print(f"[{station_id}] 天气 NWP 写入 {len(up)} 条 → {table_name}")
    print(
        f"  NWP 示例：DATA_TIME[0]={up['DATA_DATE'].iloc[0]} {up['DATA_TIME'].iloc[0]}, "
        f"PRE_DATE_TIME[0]={up['PRE_DATE_TIME'].iloc[0]}"
    )
