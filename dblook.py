# -*- coding: utf-8 -*-
"""
inspect_tables.py
查看数据库中某个场站的三个结果表的前 10 条记录（按时间顺序）。
"""

import pandas as pd
from sqlalchemy import create_engine
from sqlalchemy.engine import URL

# ---------------------
# 数据库配置（与部署保持一致）
# ---------------------
DB_CONFIG = {
    "host": "100.111.6.101",
    "port": 3306,
    "user": "huanbeidl",
    "password": "Hd@123456",
    "db": "znrh_power_standard_huanbeidl",
    "charset": "utf8mb4",
}


def get_engine():
    """构造 SQLAlchemy Engine"""
    url_object = URL.create(
        drivername="mysql+pymysql",
        username=DB_CONFIG["user"],
        password=DB_CONFIG["password"],
        host=DB_CONFIG["host"],
        port=DB_CONFIG["port"],
        database=DB_CONFIG["db"],
        query={"charset": DB_CONFIG["charset"]},
    )
    return create_engine(url_object, echo=False, future=True)


# ---------------------
# 按时间顺序读取前 n_rows 行
# ---------------------
def read_first_rows_in_time_order(
    engine,
    table_name: str,
    n_rows: int = 10,
) -> pd.DataFrame:
    """
    按“时间顺序”从指定表中取前 n_rows 行。

    时间顺序优先级：
        1) 若存在 DATA_DATE, DATA_TIME, PRE_DATE_TIME：
               ORDER BY DATA_DATE ASC, DATA_TIME ASC, PRE_DATE_TIME ASC
        2) 若存在 DATA_DATE, DATA_TIME：
               ORDER BY DATA_DATE ASC, DATA_TIME ASC
        3) 若存在 PRE_DATE_TIME：
               ORDER BY PRE_DATE_TIME ASC
        4) 若存在 CREATE_TIME：
               ORDER BY CREATE_TIME ASC
        5) 否则：
               ORDER BY OBJ_ID ASC
    """
    # 检查表字段
    cols = pd.read_sql(f"SHOW COLUMNS FROM {table_name}", engine)["Field"].tolist()

    if all(c in cols for c in ["DATA_DATE", "DATA_TIME", "PRE_DATE_TIME"]):
        order_by = "DATA_DATE ASC, DATA_TIME ASC, PRE_DATE_TIME ASC"
    elif all(c in cols for c in ["DATA_DATE", "DATA_TIME"]):
        order_by = "DATA_DATE ASC, DATA_TIME ASC"
    elif "PRE_DATE_TIME" in cols:
        order_by = "PRE_DATE_TIME ASC"
    elif "CREATE_TIME" in cols:
        order_by = "CREATE_TIME ASC"
    else:
        order_by = "OBJ_ID ASC"

    sql = f"SELECT * FROM {table_name} ORDER BY {order_by} LIMIT {n_rows}"
    df = pd.read_sql(sql, engine)

    # ---- 美化 TIME 显示，去掉 '0 days' ----
    # MySQL TIME 经常被 pandas 读成 timedelta64[ns]，显示成 '0 days 05:00:00'
    for col in df.columns:
        if str(df[col].dtype) == "timedelta64[ns]":
            # 转成 'HH:MM:SS' 字符串
            df[col] = df[col].astype(str).str.replace(" days ", " ").str[-8:]

    return df


def inspect_station_tables(station_id: str, n_rows: int = 10):
    """查看单个场站的三个表（按时间顺序的前 n_rows 行）"""
    engine = get_engine()

    tables = {
        "中短期功率预测表": f"huanbeidl_{station_id}_zdata_wind_power_dq_result",
        "超短期功率预测表": f"huanbeidl_{station_id}_zdata_wind_power_cdq_result",
        "天气 NWP 表":      f"huanbeidl_{station_id}_zdata_nwp_result",
    }

    for name, table in tables.items():
        print("\n========================================")
        print(f"【{name}】 {table} — 按时间顺序的前 {n_rows} 行：")
        print("========================================")

        try:
            df = read_first_rows_in_time_order(engine, table, n_rows)
            print(df)
        except Exception as e:
            print(f"读取失败：{e}")


if __name__ == "__main__":
    station = input("请输入场站 ID（例如 FD0002）: ").strip()
    inspect_station_tables(station)
