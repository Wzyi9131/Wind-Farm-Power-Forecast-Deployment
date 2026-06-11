# -*- coding: utf-8 -*-
"""
jobs.py
按合同时间的数值天气 / 中短期 / 超短期定时任务。
⚠ 所有时间统一使用北京时区 (Asia/Shanghai)，不依赖服务器本地时区。

中短期（合同 / 业务要求）：
    - 每日生成一次；
    - 起报时间字段：
          DATA_DATE = 当天日期（YYYY-MM-DD）
          DATA_TIME = 固定 '05:00:00'
      PRE_DATE_TIME：
          从 DATA_DATE 的下一天 00:00:00 开始，
          按 15 分钟间隔生成 1056 个预测点（共 11 天）；
    - CREATE_TIME：
          使用“本次中短期任务的调度触发时间”，整包 1056 条相同。

超短期（合同 / 新约定，模式 B）：
    - 预测结果生成时间：每小时的
          0 分 50 秒、15 分 50 秒、30 分 50 秒、45 分 50 秒各生成一次；
    - 例如在 H:15:50 触发一包：
          CREATE_TIME[0]  = H:15:50
          DATA_TIME[0]    = H:30:00   （“30 分预测包”）
          PRE_DATE_TIME[0]= H:45:00   （第一个时间点）
      同一包内 40 条记录均满足：
          CREATE_TIME[i]  = CREATE_TIME[0]  + i * 15min
          DATA_TIME[i]    = DATA_TIME[0]    + i * 15min
          PRE_DATE_TIME[i]= PRE_DATE_TIME[0]+ i * 15min
      共覆盖未来 10 小时。
"""

from datetime import datetime, timedelta

import pytz
from apscheduler.schedulers.blocking import BlockingScheduler

from prediction import (
    BASE_DIR,
    get_cfg_cached,
    predict_for_station,
)
from db_utils import (
    get_engine,
    ensure_forecast_table,
    ensure_weather_table,
    upload_forecast_to_mysql,
    upload_weather_to_mysql,
)
from forecast import run_weather_pipeline_once  # 数值天气入口

# ---------------- 北京时区配置 ----------------
CST = pytz.timezone("Asia/Shanghai")


def now_cst():
    """返回带时区信息的北京时间 datetime（tz-aware）。"""
    return datetime.now(CST)


# 需要统一调度的场站
STATIONS = [
    "FD0002",
    # "FD0007",
    # "FD0064",
    # "FD0065",
    # "FD0066",
    # "FD0067",
    # "FD0068",
    # "FD0069",
    # "FD0070",
    # "FD0071",
]


# ======================================================================
# 数值天气预报（日任务）
# ======================================================================
def job_weather_daily():
    """
    每天一次数值天气预报流程：
      - 从 Open-Meteo 拉取各场站的 NWP；
      - 1h → 15min 插值；
      - 多高度风速/风向外推；
      - 在 forecast_data/ 下生成 {FDXXXX}_15min.csv。

    ⚠ 只负责“生成天气文件”，不上传数据库；
      上传在超短期任务里由 upload_weather_to_mysql 统一完成。
    """
    now = now_cst()
    print(
        "\n[%s] 开始【数值天气】生成 ..."
        % now.strftime("%Y-%m-%d %H:%M %Z")
    )

    ok = run_weather_pipeline_once()

    end = now_cst()
    if ok:
        print(
            "[%s] 【数值天气】生成完成（至少成功处理一个场站）。"
            % end.strftime("%Y-%m-%d %H:%M %Z")
        )
    else:
        print(
            "[%s] 【数值天气】生成失败或全部场站失败，请检查日志。"
            % end.strftime("%Y-%m-%d %H:%M %Z")
        )


# ======================================================================
# 中短期任务（日任务）
# ======================================================================
def job_medium_term():
    """
    中短期 11 天（1056 点），每天触发一次。

    起报时间（上报时间）= 当天 05:00:00 北京时间；
    入库拆分为：
        DATA_DATE = 当天日期
        DATA_TIME = '05:00:00'
    PRE_DATE_TIME：
        = DATA_DATE 的下一天 00:00:00 起，
          按 15 分钟间隔生成 1056 个预测点。
    CREATE_TIME：
        = 本次任务的调度触发时间（整包相同，例如每天 00:15 左右）。
    """
    now = now_cst()
    print(
        "\n[%s] 开始【中短期】批量预测+上传 ..."
        % now.strftime("%Y-%m-%d %H:%M %Z")
    )

    engine = get_engine()
    ensure_forecast_table(engine)
    ensure_weather_table(engine)
    cfg = get_cfg_cached()

    # ------- 按合同生成起报时间：当天 05:00:00 北京时间 -------
    today = now.date()
    cst_dt = CST.localize(datetime(today.year, today.month, today.day, 5, 0, 0))
    data_time = cst_dt.replace(tzinfo=None)  # naive 北京时间，写入 DATA_TIME

    # ------- 真实生成时间：当前调度触发时间（例如 00:15） -------
    create_time = now.replace(tzinfo=None)

    # ------- 仅用于日志：PRE_DATE_TIME 序列起点（明天 00:00:00） -------
    pre_date = today + timedelta(days=1)
    pre_start_cst_dt = CST.localize(
        datetime(pre_date.year, pre_date.month, pre_date.day, 0, 0, 0)
    )

    print(
        "本轮中短期 起报时间 DATA_DATE = %s, DATA_TIME = %s"
        % (today.strftime("%Y-%m-%d"), "05:00:00")
    )
    print(
        "本轮中短期 预报功率起始 PRE_DATE_TIME(北京) = %s (之后每 15 分钟 1 点，共 1056 点)"
        % pre_start_cst_dt.strftime("%Y-%m-%d %H:%M %Z")
    )
    print(
        "本轮中短期 CREATE_TIME（整包相同）= %s"
        % create_time.strftime("%Y-%m-%d %H:%M:%S")
    )

    for sid in STATIONS:
        try:
            predict_for_station(sid, cfg, BASE_DIR)

            upload_forecast_to_mysql(
                engine,
                station_id=sid,
                forecast_type="medium_term",
                n_rows=1056,
                data_time=data_time,      # 合同字段：05:00
                create_time=create_time,  # 实际生成时间：本次调度触发时间
            )
        except Exception as e:
            print("[%s] 中短期任务出错: %s" % (sid, e))

    end = now_cst()
    print(
        "[%s] 【中短期】批量任务结束。"
        % end.strftime("%Y-%m-%d %H:%M %Z")
    )


# ======================================================================
# 超短期任务（每 15 分钟一次，秒=50）
# ======================================================================
def job_super_shortterm():
    """
    超短期预测任务（模式 B：同一包内三种时间均按 15min 递增）。

    对于当前调度时刻 now （接近 H:0/15/30/45:50）：
        - 对齐生成时刻 CREATE_TIME[0] = H:m:50
        - 起报时间 DATA_TIME[0] = H:(m+15)（跨小时自动进位）
        - 第一个预测点 PRE_DATE_TIME[0] = DATA_TIME[0] + 15min
      之后每条记录在三者的基础上再 +15min，一共 40 条。
    """
    now = now_cst()  # tz-aware

    # 1) 对齐到所在 0/15/30/45 段的 50 秒（生成时间）
    base_min = (now.minute // 15) * 15
    create_cst0 = now.replace(
        minute=base_min, second=50, microsecond=0
    )

    # 2) 起报时间 DATA_TIME[0] = 下一 0/15/30/45 整分
    data_min = base_min + 15
    data_hour = create_cst0.hour
    data_date = create_cst0.date()
    if data_min >= 60:
        data_min -= 60
        data_hour += 1
        if data_hour == 24:
            data_hour = 0
            data_date = data_date + timedelta(days=1)

    data_cst0 = CST.localize(
        datetime(
            data_date.year, data_date.month, data_date.day,
            data_hour, data_min, 0
        )
    )

    # 3) 第一个预测点 PRE_DATE_TIME[0] = DATA_TIME[0] + 15min
    pre_cst0 = data_cst0 + timedelta(minutes=15)

    # 写库用 naive 北京时间
    data_time0 = data_cst0.replace(tzinfo=None)
    create_time0 = create_cst0.replace(tzinfo=None)

    print(
        f"\n[{now.strftime('%Y-%m-%d %H:%M:%S %Z')}] 开始【超短期】批量预测+上传 ..."
    )
    print(f"  CREATE_TIME[0]   = {create_cst0.strftime('%Y-%m-%d %H:%M:%S %Z')}")
    print(f"  DATA_TIME[0]     = {data_cst0.strftime('%Y-%m-%d %H:%M:%S %Z')}")
    print(f"  PRE_DATE_TIME[0] = {pre_cst0.strftime('%Y-%m-%d %H:%M:%S %Z')}")

    engine = get_engine()
    ensure_forecast_table(engine)
    ensure_weather_table(engine)
    cfg = get_cfg_cached()

    for sid in STATIONS:
        try:
            predict_for_station(sid, cfg, BASE_DIR)

            upload_forecast_to_mysql(
                engine,
                station_id=sid,
                forecast_type="super_shortterm",
                n_rows=40,
                data_time=data_time0,
                create_time=create_time0,
            )

            # 天气上传：PRE_DATE_TIME 在 db_utils.upload_weather_to_mysql 中按 df['time']+1d 构造
            upload_weather_to_mysql(engine, sid, data_time0)

        except Exception as e:
            print(f"[{sid}] 超短期任务出错: {e}")

    print(
        f"[{now_cst().strftime('%Y-%m-%d %H:%M:%S %Z')}] 【超短期】批量任务结束。\n"
    )


# ======================================================================
# 调度器入口
# ======================================================================
def start_scheduler():
    """启动 APScheduler，严格按照北京时间调度。"""
    scheduler = BlockingScheduler(
        timezone=CST,
        job_defaults={"coalesce": True, "max_instances": 1},
    )

    # 数值天气：每天 北京时间 05:50 先跑一轮 NWP
    scheduler.add_job(job_weather_daily, "cron", hour=5, minute=50)

    # 中短期：按当前需要的时间设置（这里为每天 00:15）
    scheduler.add_job(job_medium_term, "cron", hour=0, minute=15)

    # 超短期：每小时 北京时间 0/15/30/45 分 50 秒触发
    scheduler.add_job(
        job_super_shortterm,
        "cron",
        minute="0,15,30,45",
        second=50,
    )

    print("========== 调度器已启动（时区：Asia/Shanghai，北京时间） ==========")
    print("  数值天气：每天 05:50 触发 (生成 forecast_data/FDXXXX_15min.csv)")
    print("  中短期 ：每天 00:15 触发 (11 天 1056 点 + 上传，起报时间=当天 05:00:00)")
    print("  超短期 ：每小时 0/15/30/45 分 50 秒触发 (10 小时 40 点 + 天气上传)")
    print("请保持此进程持续运行。\n")

    try:
        scheduler.start()
    except (KeyboardInterrupt, SystemExit):
        print("调度器已停止。")
