"""断点续跑 — 序列化上下文到 pkl 文件

用法:
    from infra.checkpoint import save_checkpoint, load_checkpoint, has_checkpoint

    # 保存进度
    save_checkpoint("iv_calc", "woebin_batch_0", {"cols": [...], "status": "done"})

    # 恢复进度
    ctx = load_checkpoint("iv_calc", "woebin_batch_0")

    # 判断是否已跑完
    if has_checkpoint("iv_calc", "woebin_batch_0"):
        skip_batch()
"""

import os
import pickle

_PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_CHECKPOINT_DIR = os.path.join(_PROJECT_ROOT, "checkpoints")


def _path(task_id: str, step_name: str) -> str:
    return os.path.join(_CHECKPOINT_DIR, task_id, f"{step_name}.pkl")


def _ensure_dir(path: str):
    os.makedirs(os.path.dirname(path), exist_ok=True)


def save_checkpoint(task_id: str, step_name: str, context):
    """保存当前状态到 checkpoint 文件

    Args:
        task_id: 任务标识，如 iv_calc
        step_name: 步骤名，如 woebin_batch_0
        context: 任意可 pickle 的对象（dict 最佳）
    """
    path = _path(task_id, step_name)
    try:
        _ensure_dir(path)
        with open(path, "wb") as f:
            pickle.dump(context, f)
    except Exception as e:
        print(f"[checkpoint 异常] 保存失败 {path}: {e}", flush=True)


def load_checkpoint(task_id: str, step_name: str):
    """读取上次保存的状态，文件损坏或不存在返回 None

    Args:
        task_id: 任务标识
        step_name: 步骤名

    Returns:
        之前保存的 context，不存在或无法读取时返回 None
    """
    path = _path(task_id, step_name)
    try:
        with open(path, "rb") as f:
            return pickle.load(f)
    except FileNotFoundError:
        return None
    except Exception as e:
        print(f"[checkpoint 异常] 读取失败 {path}: {e}", flush=True)
        return None


def has_checkpoint(task_id: str, step_name: str) -> bool:
    """判断指定步骤是否有存档"""
    return os.path.isfile(_path(task_id, step_name))
