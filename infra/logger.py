"""统一日志 — 终端 + 文件双写

用法:
    from infra.logger import log
    log("iv_calc", "开始", "读取数据", {"rows": 372223})
    log("iv_calc", "异常", "文件未找到", exc)

输出格式:
    [2026-05-24 12:00:00][iv_calc][开始] 读取数据 | {'rows': 372223}
"""

import os
import sys
from datetime import datetime

_PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_LOG_DIR = os.path.join(_PROJECT_ROOT, "logs")
_LOG_FILE = os.path.join(_LOG_DIR, "agent.log")


def _ensure_log_dir():
    os.makedirs(_LOG_DIR, exist_ok=True)


def _ts() -> str:
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")


def _format(skill_name: str, stage: str, message: str, data=None) -> str:
    parts = [f"[{_ts()}]", f"[{skill_name}]", f"[{stage}]", message]
    if data is not None:
        parts.append(f"| {data}")
    return " ".join(parts)


def log(skill_name: str, stage: str, message: str, data=None):
    """输出日志到终端和文件

    Args:
        skill_name: 模块名，如 iv_calc / psi_filter
        stage: 阶段标签，开始 / 进度 / 完成 / 异常
        message: 日志正文
        data: 可选的附加数据（dict 或可转为 str 的对象）
    """
    line = _format(skill_name, stage, message, data)

    # 终端
    print(line, flush=True)

    # 文件
    try:
        _ensure_log_dir()
        with open(_LOG_FILE, "a", encoding="utf-8") as f:
            f.write(line + "\n")
    except Exception as e:
        print(f"[logger 异常] 写文件失败: {e}", flush=True)
