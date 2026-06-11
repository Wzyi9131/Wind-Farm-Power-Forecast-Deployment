# -*- coding: utf-8 -*-
"""
main.py
入口脚本：可以选择
  - --mode schedule : 启动正式定时调度（数值天气 + 中短期 + 超短期）
  - --mode once     : 单次功率预测一个场站，用于调试
  - --mode weather  : 单次跑一轮数值天气预报（只生成 forecast_data）
"""

import argparse

from prediction import BASE_DIR, get_cfg_cached, predict_for_station
from jobs import start_scheduler, job_weather_daily


def cli_main():
    parser = argparse.ArgumentParser(
        description="风电场功率预测部署脚本（数值天气 + 卫星蒸馏 + 定时上传）"
    )
    parser.add_argument(
        "--mode",
        choices=["schedule", "once", "weather"],
        default="schedule",
        help=(
            "schedule=正式定时任务(默认), "
            "once=单次功率预测调试, "
            "weather=单次数值天气生成"
        ),
    )
    parser.add_argument(
        "--station",
        "-s",
        dest="station_id",
        help="在 --mode once 时指定场站 ID，例如 FD0064",
    )
    args = parser.parse_args()

    if args.mode == "schedule":
        # 正式：天气 + 中短期 + 超短期 全部按北京时间定时执行
        start_scheduler()

    elif args.mode == "weather":
        # 只跑一次数值天气流程（生成 forecast_data/FDXXXX_15min.csv）
        job_weather_daily()

    else:
        # 单次功率预测
        station_id = args.station_id
        if not station_id:
            station_id = input("请输入场站 ID (例如 FD0064): ").strip()
        cfg = get_cfg_cached()
        predict_for_station(station_id, cfg, BASE_DIR)
        print("\n========== 单次预测完成 ==========")


if __name__ == "__main__":
    cli_main()
