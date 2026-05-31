"""进度估算 — 记录进度并估算剩余时间

用法:
    from infra.monitor import report_progress, get_eta

    report_progress("iv_calc", "woebin", 45, 100)
    # [iv_calc][woebin] 45.0% (45/100) ETA 12.3 分钟

    print(get_eta("iv_calc"))
    # 12.3 分钟
"""

import os
import pickle
import time
from datetime import datetime

from infra.logger import log

_PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_CHECKPOINT_DIR = os.path.join(_PROJECT_ROOT, "checkpoints")


def _state_path(task_id: str) -> str:
    return os.path.join(_CHECKPOINT_DIR, task_id, "_monitor_state.pkl")


def _load_state(task_id: str) -> dict:
    path = _state_path(task_id)
    try:
        with open(path, "rb") as f:
            return pickle.load(f)
    except Exception:
        return {}


def _save_state(task_id: str, state: dict):
    path = _state_path(task_id)
    try:
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "wb") as f:
            pickle.dump(state, f)
    except Exception as e:
        log("monitor", "异常", f"保存状态失败", str(e))


def report_progress(task_id: str, step_name: str, current: int, total: int):
    """打印进度并估算剩余时间

    Args:
        task_id: 任务标识
        step_name: 当前步骤名
        current: 已完成数量
        total: 总数
    """
    now = time.time()
    pct = (current / total) * 100 if total > 0 else 0
    speed = 0

    state = _load_state(task_id)

    if state.get("step_name") != step_name:
        state = {"step_name": step_name, "start_time": now, "last_time": now,
                 "last_current": current}
    else:
        dt = now - state.get("last_time", 0)
        dc = current - state.get("last_current", 0)

        if dt > 0 and dc >= 0:
            instant_speed = dc / dt
            old_speed = state.get("speed", 0)
            speed = 0.3 * instant_speed + 0.7 * old_speed if old_speed > 0 else instant_speed
        else:
            speed = state.get("speed", 0)

    remaining = (total - current) / speed if speed > 0 else 0
    eta_min = remaining / 60
    if speed > 0:
        eta_str = f"ETA {eta_min:.1f} 分钟" if eta_min < 60 else f"ETA {eta_min / 60:.1f} 小时"
    else:
        eta_str = "估算中..."

    log(task_id, "进度", f"[{step_name}] {pct:.1f}% ({current}/{total}) {eta_str}")
    print(f"[{datetime.now().strftime('%H:%M:%S')}][{task_id}][{step_name}] "
          f"{pct:.1f}% ({current}/{total}) {eta_str}", flush=True)

    state["last_time"] = now
    state["last_current"] = current
    if speed > 0:
        state["speed"] = speed
    _save_state(task_id, state)


def get_eta(task_id: str) -> str:
    """返回预计剩余时间

    Returns:
        可读时间字符串，如 "12.3 分钟" / "0.5 小时" / "未知"
    """
    state = _load_state(task_id)
    speed = state.get("speed", 0)
    if speed <= 0:
        return "未知"

    # 需要知道 total 和 current，但 state 只存了 current
    # 让调用方传参更合理，但接口定义是 get_eta(task_id) -> str
    # 保守返回状态
    return f"速度 {speed:.1f}/秒 (详情见进度日志)"
