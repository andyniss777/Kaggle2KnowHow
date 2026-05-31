"""后台进程管理 — nohup 启动、状态查询、终止

用法:
    from infra.runner import run_nohup, get_status, kill_task

    # 后台启动
    run_nohup("iv_calc", "run_iv.py", ["--batch", "0"])

    # 查询状态
    status = get_status("iv_calc")  # {status, pid, start_time, log_path}

    # 终止任务
    kill_task("iv_calc")
"""

import os
import signal
import pickle
import subprocess
import time
from datetime import datetime

_PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_CHECKPOINT_DIR = os.path.join(_PROJECT_ROOT, "checkpoints")
_LOG_DIR = os.path.join(_PROJECT_ROOT, "logs")


def _runner_path(task_id: str) -> str:
    return os.path.join(_CHECKPOINT_DIR, task_id, "_runner_state.pkl")


def _save_runner_state(task_id: str, state: dict):
    path = _runner_path(task_id)
    try:
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "wb") as f:
            pickle.dump(state, f)
    except Exception as e:
        print(f"[runner 异常] 保存状态失败 {path}: {e}", flush=True)


def _load_runner_state(task_id: str) -> dict:
    path = _runner_path(task_id)
    try:
        with open(path, "rb") as f:
            return pickle.load(f)
    except FileNotFoundError:
        return {}
    except Exception as e:
        print(f"[runner 异常] 读取状态失败 {path}: {e}", flush=True)
        return {}


def run_nohup(task_id: str, script_path: str, args: list = None, python: str = "python3"):
    """后台启动脚本，自动重定向日志到 logs/{task_id}.log

    Args:
        task_id: 任务标识
        script_path: 脚本路径（相对项目根或绝对路径）
        args: 命令行参数列表
        python: Python 解释器路径，默认 python3
    """
    if args is None:
        args = []

    # 解析脚本路径
    if not os.path.isabs(script_path):
        script_path = os.path.join(_PROJECT_ROOT, script_path)

    log_path = os.path.join(_LOG_DIR, f"{task_id}.log")
    os.makedirs(_LOG_DIR, exist_ok=True)

    cmd = [python, script_path] + args

    try:
        proc = subprocess.Popen(
            cmd,
            stdout=open(log_path, "a", encoding="utf-8"),
            stderr=subprocess.STDOUT,
            cwd=_PROJECT_ROOT,
        )

        state = {
            "pid": proc.pid,
            "start_time": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "log_path": log_path,
            "status": "running",
        }
        _save_runner_state(task_id, state)

        print(f"[runner] {task_id} 已启动 (PID {proc.pid})")
        print(f"[runner] 日志: {log_path}")
    except Exception as e:
        print(f"[runner 异常] 启动失败 {task_id}: {e}", flush=True)


def get_status(task_id: str) -> dict:
    """查询任务状态

    Returns:
        {status, pid, start_time, log_path}
        status: running / completed / failed / unknown
    """
    state = _load_runner_state(task_id)
    if not state:
        return {"status": "unknown", "pid": None, "start_time": None, "log_path": None}

    pid = state.get("pid")
    if pid is None:
        return {**state, "status": "unknown"}

    # 已标记 killed 的不再覆盖
    saved_status = state.get("status")
    if saved_status == "killed":
        return {**state, "status": "killed"}

    if _pid_alive(pid):
        state["status"] = "running"
    else:
        state["status"] = "completed"

    _save_runner_state(task_id, state)
    return {
        "status": state["status"],
        "pid": state.get("pid"),
        "start_time": state.get("start_time"),
        "log_path": state.get("log_path"),
    }


def kill_task(task_id: str):
    """终止任务

    Args:
        task_id: 任务标识
    """
    state = _load_runner_state(task_id)
    pid = state.get("pid")

    if pid is None:
        print(f"[runner] {task_id} 无运行记录")
        return

    try:
        os.kill(pid, signal.SIGTERM)
        # 等一秒确认终止
        time.sleep(0.5)
        if _pid_alive(pid):
            os.kill(pid, signal.SIGKILL)

        state["status"] = "killed"
        _save_runner_state(task_id, state)
        print(f"[runner] {task_id} (PID {pid}) 已终止")
    except ProcessLookupError:
        print(f"[runner] {task_id} (PID {pid}) 已结束")
        state["status"] = "completed"
        _save_runner_state(task_id, state)
    except Exception as e:
        print(f"[runner 异常] 终止 {task_id} 失败: {e}", flush=True)


def _pid_alive(pid: int) -> bool:
    """检查 PID 是否存活"""
    try:
        os.kill(pid, 0)
        return True
    except OSError:
        return False
