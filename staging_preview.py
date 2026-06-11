# -*- coding: utf-8 -*-
"""
staging_preview.py

作用：
  - 在“不碰甲方 MySQL”的前提下，先把功率预测结果
    按照正式入库的字段规则，生成一张“中间表”，
    写入本地 SQLite 文件 (forecast_preview.db) 里；
  - 用来检查：
        DATA_DATE / DATA_TIME / PRE_DATE_TIME / CREATE_TIME
    是否符合合同 + 业务要求。

支持：
  - medium_term      （中短期 11 天 1056 点）
  - super_shortterm  （超短期 10 小时 40 点，模式 B：三列时间均按 15min 递增）

用法示例：
  python staging_preview.py medium_term FD0002 2025-12-09T05:00:00
  python staging_preview.py super_shortterm FD0002 2025-12-09T00:30:00
  python staging_preview.py super_shortterm FD0002 2025-12-09T00:30:00 2025-12-09T00:15:50

说明：
  - 第 4 个参数 data_time 是 DATA_TIME[0]（起报时间）；
  - 可选第 5 个参数 create_time 是 CREATE_TIME[0]；
    若未提供，则默认 create_time = data_time - 15min + 50 秒，
    对应“合同里 0/15/30/45 分 50 秒生成结果”的关系。
"""

import sys
from pathlib import Path
from datetime import datetime, timedelta

import pandas as pd
from sqlalchemy import create_engine

from db_utils import load_result_csv

BASE_DIR = Path(__file__).resolve().parent
SQLITE_PATH = BASE_DIR / "forecast_preview.db"


def build_forecast_df_for_staging(
    station_id: str,
    forecast_type: str,
    n_rows: int,
    data_time: datetime,
    create_time: datetime = None,
) -> pd.DataFrame:
    df = load_result_csv(station_id, forecast_type, n_rows)
    db_df = pd.DataFrame(index=df.index)

    # ==================== 中短期 ====================
    if forecast_type == "medium_term":
        data_date = data_time.date()
        data_time_only = data_time.time()

        if create_time is None:
            create_time = datetime(
                data_date.year, data_date.month, data_date.day, 6, 0, 0
            )

        db_df["DATA_DATE"] = data_date
        db_df["DATA_TIME"] = data_time_only

        next_day = data_date + timedelta(days=1)
        start_pre = datetime(next_day.year, next_day.month, next_day.day, 0, 0, 0)
        db_df["PRE_DATE_TIME"] = [
            start_pre + timedelta(minutes=15 * i) for i in range(len(db_df))
        ]

        db_df["CREATE_TIME"] = create_time

    # ==================== 超短期（模式 B） ====================
    elif forecast_type == "super_shortterm":
        if create_time is None:
            # 默认按照：CREATE_TIME[0] = DATA_TIME[0] - 15min + 50s
            create_time = (data_time - timedelta(minutes=15)).replace(second=50, microsecond=0)

        n = len(db_df)

        # DATA_TIME 序列
        data_dt_list = [
            data_time + timedelta(minutes=15 * i) for i in range(n)
        ]

        # PRE_DATE_TIME 序列
        first_pre = data_time + timedelta(minutes=15)
        pre_dt_list = [
            first_pre + timedelta(minutes=15 * i) for i in range(n)
        ]

        # CREATE_TIME 序列
        create_dt_list = [
            create_time + timedelta(minutes=15 * i) for i in range(n)
        ]

        db_df["DATA_DATE"] = [dt.date() for dt in data_dt_list]
        db_df["DATA_TIME"] = [dt.time() for dt in data_dt_list]
        db_df["PRE_DATE_TIME"] = pre_dt_list
        db_df["CREATE_TIME"] = create_dt_list

    else:
        raise ValueError(f"未知 forecast_type: {forecast_type}")

    db_df["ACTIVE_POWER"] = df["pred_active_power"]
    db_df["OPEN_CAP"] = None
    db_df["OBJ_ID"] = station_id

    return db_df


def save_to_sqlite(db_df: pd.DataFrame, station_id: str, forecast_type: str):
    sqlite_url = f"sqlite:///{SQLITE_PATH}"
    engine = create_engine(sqlite_url, echo=False)

    table_name = f"stg_{forecast_type}_{station_id}"
    db_df.to_sql(table_name, engine, if_exists="replace", index=False)

    print(f"\n已写入本地 SQLite 文件：{SQLITE_PATH}")
    print(f"表名：{table_name}（如需查询，可用 SQLite 浏览器或命令行查看）")


def check_time_continuity(df: pd.DataFrame, col: str, title: str):
    times = pd.to_datetime(df[col]).sort_values().reset_index(drop=True)
    diffs = times.diff().dropna()
    ok = (diffs == pd.Timedelta(minutes=15)).all()

    print(f"\n[时间步检查 - {title} / {col}]")
    print(f"  总点数：{len(times)}")
    if len(times) > 0:
        print(f"  最小 {col}：{times.iloc[0]}")
        print(f"  最大 {col}：{times.iloc[-1]}")
    print(f"  相邻时间步是否全部为 15 分钟：{bool(ok)}")

    if not ok:
        print("  ⚠ 检测到存在非 15 分钟间隔的时间步，你可以进一步排查 diffs.value_counts() ：")
        print(diffs.value_counts())


def main():
    if len(sys.argv) not in (4, 5):
        print(
            "用法：python staging_preview.py "
            "<forecast_type> <station_id> <data_time> [create_time]\n"
            "  forecast_type : medium_term 或 super_shortterm\n"
            "  station_id    : 例如 FD0002\n"
            "  data_time     : DATA_TIME[0]，如 2025-12-09T00:30:00\n"
            "  create_time   : (可选) CREATE_TIME[0]，如 2025-12-09T00:15:50\n\n"
            "示例：\n"
            "  python staging_preview.py medium_term FD0002 2025-12-09T05:00:00\n"
            "  python staging_preview.py super_shortterm FD0002 2025-12-09T00:30:00\n"
            "  python staging_preview.py super_shortterm FD0002 2025-12-09T00:30:00 2025-12-09T00:15:50\n"
        )
        sys.exit(1)

    forecast_type = sys.argv[1].strip()
    station_id = sys.argv[2].strip()
    data_time_str = sys.argv[3].strip()
    create_time_str = sys.argv[4].strip() if len(sys.argv) == 5 else None

    if forecast_type not in ("medium_term", "super_shortterm"):
        print("forecast_type 只能是 medium_term 或 super_shortterm")
        sys.exit(1)

    try:
        data_time = datetime.fromisoformat(data_time_str)
    except Exception as e:
        print(f"解析 data_time 失败：{e}")
        sys.exit(1)

    create_time = None
    if create_time_str is not None:
        try:
            create_time = datetime.fromisoformat(create_time_str)
        except Exception as e:
            print(f"解析 create_time 失败：{e}")
            sys.exit(1)

    n_rows = 1056 if forecast_type == "medium_term" else 40

    print(
        f"\n[预览构建] type={forecast_type}, station={station_id}, "
        f"n_rows={n_rows}, data_time={data_time}"
        + (f", create_time={create_time}" if create_time is not None else "")
    )

    db_df = build_forecast_df_for_staging(
        station_id=station_id,
        forecast_type=forecast_type,
        n_rows=n_rows,
        data_time=data_time,
        create_time=create_time,
    )

    print("\n=== 预览前 5 行 ===")
    print(db_df.head())

    print("\n=== 预览后 5 行 ===")
    print(db_df.tail())

    # 检查三列时间是否都按 15min 递增
    check_time_continuity(db_df, "DATA_TIME", "DATA_TIME")
    check_time_continuity(db_df, "PRE_DATE_TIME", "PRE_DATE_TIME")
    check_time_continuity(db_df, "CREATE_TIME", "CREATE_TIME")

    save_to_sqlite(db_df, station_id, forecast_type)


if __name__ == "__main__":
    main()
