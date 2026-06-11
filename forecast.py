# -*- coding: utf-8 -*-
"""
weather_pipeline_cn.py
数值天气预报生成模块（Open-Meteo → 15min 插值 → 多高度外推）

特性：
- 直接从 Open-Meteo 获取 1h 预报（timezone=Asia/Shanghai）
- 插值到 15min
- 使用 10m/80m 风速计算风切变指数 alpha，外推到 20/40/60/80/100/120/140m
- 对 10m/100m 风速&风向做特别保留（功率预测 + 数据库上传使用）
- 只在 forecast_data/ 目录下生成最终 CSV：{站号}_15min.csv
- 本文件不再自带定时器和命令行入口，外部通过 run_weather_pipeline_once() 调用
"""

import os
import logging
from datetime import datetime

import numpy as np
import pandas as pd
import requests
import pytz
from typing import Optional
# ----------------- 日志配置 -----------------
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s",
)
logger = logging.getLogger(__name__)

# ----------------- 时区：北京时间 -----------------
CN_TZ = pytz.timezone("Asia/Shanghai")


class WeatherDataPipeline:
    """数值天气预报全流程：下载 → 插值 → 外推 → 保存最终文件"""

    def __init__(self):
        self.base_url = "https://api.open-meteo.com/v1/forecast"

        # 10 个场站坐标
        self.coordinates = [
            {"name": "FD0002", "lat": 39.55291667, "lon": 117.8288056},
            {"name": "FD0007", "lat": 39.57647222, "lon": 117.75075},
            {"name": "FD0064", "lat": 36.3817,  "lon": 121.3753},
            {"name": "FD0065", "lat": 36.48508333, "lon": 121.2276667},
            {"name": "FD0066", "lat": 37.83701934, "lon": 117.4311572},
            {"name": "FD0067", "lat": 36.58068104, "lon": 121.652492},
            {"name": "FD0068", "lat": 36.0795, "lon": 119.9194},
            {"name": "FD0069", "lat": 36.192697, "lon": 119.046263},
            {"name": "FD0070", "lat": 37.35694444, "lon": 117.2344444},
            {"name": "FD0071", "lat": 35.03180556, "lon": 115.5919444},
        ]

        # 只保留最终输出目录
        self.forecast_dir = "forecast_data"
        os.makedirs(self.forecast_dir, exist_ok=True)

    # ==================================================================
    # 1. 获取 1h 原始数据（北京时间）
    # ==================================================================
    def fetch_hourly_data(self, lat: float, lon: float) -> Optional[pd.DataFrame]:
        params = {
            "latitude": lat,
            "longitude": lon,
            "forecast_days": 14,
            "hourly": [
                "temperature_2m",
                "relative_humidity_2m",
                "surface_pressure",
                "wind_speed_10m",
                "wind_speed_80m",
                "wind_speed_120m",
                "wind_direction_10m",
                "wind_direction_80m",
                "wind_direction_120m",
            ],
            "wind_speed_unit": "ms",
            "timezone": "Asia/Shanghai",  # ★ 输出时间直接是北京时间
        }

        try:
            resp = requests.get(self.base_url, params=params, timeout=30)
            resp.raise_for_status()
            data = resp.json()
            if "hourly" not in data:
                logger.error("API 响应缺少 'hourly' 字段")
                return None

            h = data["hourly"]
            df = pd.DataFrame(
                {
                    "time": h["time"],
                    "temperature_2m": h["temperature_2m"],
                    "relative_humidity_2m": h["relative_humidity_2m"],
                    "surface_pressure": h["surface_pressure"],
                    "wind_speed_10m": h["wind_speed_10m"],
                    "wind_speed_80m": h["wind_speed_80m"],
                    "wind_speed_120m": h["wind_speed_120m"],
                    "wind_direction_10m": h["wind_direction_10m"],
                    "wind_direction_80m": h["wind_direction_80m"],
                    "wind_direction_120m": h["wind_direction_120m"],
                }
            )
            df["time"] = pd.to_datetime(df["time"])  # 已是 Asia/Shanghai
            return df

        except Exception as e:
            logger.error(f"请求 Open-Meteo 失败: {e}")
            return None

    # ==================================================================
    # 2. 1h → 15min 插值（含风向）
    # ==================================================================
    def interpolate_to_15min(self, df_hourly: pd.DataFrame) -> pd.DataFrame:
        df = df_hourly.copy()
        df = df.set_index("time")

        # 找到风向列
        dir_cols = [c for c in df.columns if "wind_direction" in c]

        # 角度 → sin/cos
        for col in dir_cols:
            rad = np.deg2rad(df[col])
            df[col + "_cos"] = np.cos(rad)
            df[col + "_sin"] = np.sin(rad)
        df = df.drop(columns=dir_cols)

        # 15min 时间轴
        start, end = df.index.min(), df.index.max()
        new_index = pd.date_range(start=start, end=end, freq="15min", name="time")

        df_reindexed = df.reindex(new_index)
        interp = pd.DataFrame(index=new_index)

        # 对所有标量列插值（数值型）
        for col in df_reindexed.columns:
            s = df_reindexed[col].dropna()
            if len(s) >= 4:
                interp[col] = df_reindexed[col].interpolate(method="linear")
            else:
                interp[col] = df_reindexed[col]

        # 恢复风向
        for col in dir_cols:
            cos_col = col + "_cos"
            sin_col = col + "_sin"
            angle_rad = np.arctan2(interp[sin_col], interp[cos_col])
            interp[col] = (np.degrees(angle_rad) + 360) % 360
            interp.drop(columns=[cos_col, sin_col], inplace=True)

        interp = interp.reset_index().rename(columns={"index": "time"})

        # 适当保留精度
        num_cols = [c for c in interp.columns if c != "time"]
        for c in num_cols:
            if "temperature" in c:
                interp[c] = interp[c].round(1)
            else:
                interp[c] = interp[c].round(2)

        return interp

    # ==================================================================
    # 3. 多高度外推（风速 + 风向）
    # ==================================================================
    def extrapolate_wind(self, df_15min: pd.DataFrame) -> pd.DataFrame:
        df = df_15min.copy()

        # 计算风切变指数 alpha（基于 10m/80m）
        with np.errstate(divide="ignore", invalid="ignore"):
            df["alpha"] = np.log(df["wind_speed_80m"] / df["wind_speed_10m"]) / np.log(
                80.0 / 10.0
            )
        df["alpha"] = df["alpha"].replace([np.inf, -np.inf], np.nan)
        df["alpha"] = df["alpha"].fillna(df["alpha"].mean())

        # 目标高度
        target_heights = [20, 40, 60, 100, 140]

        # 风速外推
        for h in target_heights:
            col = f"wind_speed_{h}m"
            df[col] = df["wind_speed_10m"] * (h / 10.0) ** df["alpha"]
            df[col] = df[col].round(2)

        # 风向外推（在圆上做线性插值）
        base_dirs = {
            10: "wind_direction_10m",
            80: "wind_direction_80m",
            120: "wind_direction_120m",
        }

        for h in target_heights:
            if h <= 80:
                h1, h2 = 10, 80
            else:
                h1, h2 = 80, 120

            d1 = df[base_dirs[h1]].values
            d2 = df[base_dirs[h2]].values
            weight = (h - h1) / (h2 - h1)

            diff = (d2 - d1 + 180) % 360 - 180  # -180~180
            dir_h = (d1 + weight * diff + 360) % 360
            df[f"wind_direction_{h}m"] = dir_h.round(2)

        # 明确保留 10m & 100m（100m 来自外推）
        df["wind_speed_100m"] = df["wind_speed_100m"].round(2)
        df["wind_direction_100m"] = df["wind_direction_100m"].round(2)

        # 输出列顺序
        cols = [
            "time",
            "temperature_2m",
            "relative_humidity_2m",
            "surface_pressure",
            "wind_speed_10m",
            "wind_speed_20m",
            "wind_speed_40m",
            "wind_speed_60m",
            "wind_speed_80m",
            "wind_speed_100m",
            "wind_speed_120m",
            "wind_speed_140m",
            "wind_direction_10m",
            "wind_direction_20m",
            "wind_direction_40m",
            "wind_direction_60m",
            "wind_direction_80m",
            "wind_direction_100m",
            "wind_direction_120m",
            "wind_direction_140m",
        ]

        existing = [c for c in cols if c in df.columns]
        return df[existing]

    # ==================================================================
    # 4. 保存最终文件
    # ==================================================================
    def save_forecast(self, station_name: str, df_final: pd.DataFrame) -> None:
        fname = f"{station_name}_15min.csv"  # 与 prediction_core/load_future_weather 约定一致
        fpath = os.path.join(self.forecast_dir, fname)
        df_final.to_csv(fpath, index=False, encoding="utf-8-sig", float_format="%.2f")
        logger.info(f"✓ {station_name} 预报文件已保存: {fpath}")

    # ==================================================================
    # 5. 整体流程
    # ==================================================================
    def run_pipeline(self) -> bool:
        """执行一轮完整 NWP 流程，返回是否至少成功处理一个场站。"""
        now_cn = datetime.now(CN_TZ)
        logger.info("=" * 70)
        logger.info(
            f"启动 NWP 流程（北京时间）: {now_cn.strftime('%Y-%m-%d %H:%M:%S')}"
        )

        # 当天起报时间：05:00:00（仅打印，实际 DATA_TIME 由上传脚本使用）
        today = now_cn.date()
        data_time = datetime(today.year, today.month, today.day, 5, 0, 0)
        data_time = CN_TZ.localize(data_time)
        logger.info(
            f"本次数值天气起报时间 DATA_TIME = "
            f"{data_time.strftime('%Y-%m-%d %H:%M:%S %Z')}"
        )

        success = 0
        for loc in self.coordinates:
            name = loc["name"]
            lat, lon = loc["lat"], loc["lon"]
            logger.info("-" * 60)
            logger.info(f"处理场站 {name} (lat={lat}, lon={lon})")

            # 步骤 1: 获取 1h 数据
            df_hourly = self.fetch_hourly_data(lat, lon)
            if df_hourly is None:
                logger.warning(f"{name}: 获取数据失败，跳过")
                continue

            # 步骤 2: 1h → 15min
            df_15min = self.interpolate_to_15min(df_hourly)

            # 步骤 3: 风速/风向外推
            df_final = self.extrapolate_wind(df_15min)

            # 步骤 4: 保存
            self.save_forecast(name, df_final)
            success += 1

        logger.info("=" * 70)
        logger.info(f"NWP 流程结束，成功处理 {success}/{len(self.coordinates)} 个场站")
        logger.info(f"输出目录：{self.forecast_dir}/")
        logger.info("=" * 70)

        return success > 0


# =====================================================================
# 对外入口函数（供 jobs.py 等模块调用）
# =====================================================================
def run_weather_pipeline_once() -> bool:
    """
    外部调用入口：

    - 执行一轮完整的 Open-Meteo → 15min 插值 → 多高度外推流程；
    - 在 forecast_data/ 下生成 {FDXXXX}_15min.csv 文件；
    - 返回值：至少成功处理一个场站则为 True，否则 False。
    """
    pipeline = WeatherDataPipeline()
    try:
        return pipeline.run_pipeline()
    except Exception:
        logger.exception("NWP 流程执行异常")
        return False
