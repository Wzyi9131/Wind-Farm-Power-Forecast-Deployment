# Wind Farm Power Forecast Deployment

面向风电场的功率预测系统部署实现，支持中短期（11 天）和超短期（4 小时）两类预测任务，覆盖 10 个场站（河北、河南、山东、内蒙古）。

## 系统架构

```
Open-Meteo API (NWP 数据源)
        │
        ▼
 forecast.py          ← 数值天气预报：1h → 15min 插值 → 7 层高度风场外推
        │
        ▼
 prediction.py         ← LightGBM 卫星-测风塔蒸馏模型 (student-teacher)
        │
        ├─→ results/*_medium_term.csv   (中短期, 1056 点)
        └─→ results/*_super_shortterm.csv (超短期, 40 点)
                │
                ▼
 db_utils.py           ← SQLAlchemy: SQLite 本地暂存 → MySQL 远程入库
        │
        ▼
 jobs.py               ← APScheduler 定时调度 (北京时区)
```

## 调度任务

| 任务 | 频率 | 描述 |
|------|------|------|
| 数值天气 | 每日 05:50 | 从 Open-Meteo 拉取 1h 预报，插值至 15min，外推 7 层风场 |
| 中短期预测 | 每日 00:15 | 11 天 × 1056 点（15min 间隔），起报时间 05:00 |
| 超短期预测 | 每 15min（96 次/天） | 未来 4 小时 × 40 点（15min 间隔） |

## 技术栈

Python / PyTorch / LightGBM / SQLAlchemy / APScheduler / MySQL / SQLite / Open-Meteo API

## 快速开始

```bash
# 安装依赖
pip install torch lightgbm pandas sqlalchemy pymysql apscheduler pytz requests

# 设置数据库环境变量
export MYSQL_HOST=your_host
export MYSQL_PORT=3306
export MYSQL_USER=your_user
export MYSQL_PASSWORD=your_password
export MYSQL_DB=your_database

# 运行调度器
python jobs.py
```

## 目录结构

```
├── forecast.py          # 数值天气预报管线 (NWP)
├── prediction.py        # LightGBM 预测核心
├── db_utils.py          # MySQL/SQLite 数据库工具
├── dblook.py            # 数据库查询辅助
├── jobs.py              # APScheduler 定时调度入口
├── staging_preview.py   # SQLite 本地暂存预览
├── config.json          # 场站与模型配置
└── parameter/           # 训练好的 LightGBM 模型文件 (.pkl)
```

## 许可证

仅供学术研究与学习参考，生产部署请联系相关方获取授权。
