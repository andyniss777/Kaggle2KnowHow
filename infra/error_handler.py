"""异常分类与 safe_run 装饰器

用法:
    from infra.error_handler import AgentError, RetryableError, FatalError, safe_run

    @safe_run("iv_calc", "woebin", max_retry=3)
    def run(context, config):
        ...
"""

import os
import json
import functools
from datetime import datetime

from infra.logger import log
from infra.checkpoint import save_checkpoint, load_checkpoint, has_checkpoint


_PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


# ========== 异常体系 ==========

class AgentError(Exception):
    """建模 agent 异常基类"""
    def __init__(self, message: str, context: dict = None):
        self.message = message
        self.context = context or {}
        self.timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        super().__init__(self._format())

    def _format(self) -> str:
        parts = [f"[{self.timestamp}] {self.message}"]
        if self.context:
            safe = _sanitize_context(self.context)
            parts.append(f"| context: {safe}")
        return " ".join(parts)


class RetryableError(AgentError):
    """可重试异常 — 网络抖动、临时 OOM"""
    pass


class FatalError(AgentError):
    """致命异常 — 数据问题、参数错误、重试耗尽"""
    pass


# ========== context 脱敏 ==========

_SENSITIVE_SUFFIXES = ("password", "secret", "api_key", "token", "key")


def _is_sensitive_key(key: str) -> bool:
    lower = key.lower()
    return any(lower.endswith(s) or lower.endswith("_" + s) for s in _SENSITIVE_SUFFIXES)


def _sanitize_context(context: dict, max_len: int = 500) -> str:
    """脱敏 context 中的敏感字段，截断为 max_len"""
    if not isinstance(context, dict):
        return str(context)[:max_len]

    cleaned = {}
    for k, v in context.items():
        if _is_sensitive_key(str(k)):
            cleaned[k] = "***"
        elif isinstance(v, dict):
            cleaned[k] = _sanitize_context(v, max_len)
        else:
            cleaned[k] = v

    try:
        text = json.dumps(cleaned, ensure_ascii=False, default=str)
    except Exception:
        text = str(cleaned)

    return text[:max_len]


# ========== safe_run 装饰器 ==========

def safe_run(task_id: str, step_name: str, max_retry: int = 3):
    """装饰器：包裹 skill 的 run()，提供异常管理和自动重试

    Args:
        task_id: 任务标识
        step_name: 步骤名
        max_retry: RetryableError 最大重试次数，超过后转 FatalError
    """
    def decorator(func):
        @functools.wraps(func)
        def wrapper(context: dict, config, *args, **kwargs):
            context_snapshot = _sanitize_context(context if isinstance(context, dict) else {})

            log(task_id, "开始", f"[{step_name}] 开始执行", {"max_retry": max_retry})

            while True:
                try:
                    result = func(context, config, *args, **kwargs)
                    save_checkpoint(task_id, step_name, {"status": "done"})
                    log(task_id, "完成", f"[{step_name}] 执行成功")
                    return result

                except RetryableError as e:
                    retry_key = f"{step_name}_retry"
                    retry_count = load_checkpoint(task_id, retry_key) or 0

                    if retry_count < max_retry:
                        retry_count += 1
                        save_checkpoint(task_id, retry_key, retry_count)
                        log(task_id, "进度", f"[{step_name}] 重试 {retry_count}/{max_retry}",
                            {"reason": e.message, "context": context_snapshot})
                        # 继续循环重试
                    else:
                        log(task_id, "异常", f"[{step_name}] 重试耗尽 ({max_retry} 次)",
                            {"reason": e.message, "context": context_snapshot})
                        save_checkpoint(task_id, step_name, {"status": "failed"})
                        raise FatalError(
                            f"[{task_id}/{step_name}] 重试 {max_retry} 次后失败: {e.message}",
                            context,
                        ) from e

                except FatalError:
                    save_checkpoint(task_id, step_name, {"status": "failed"})
                    log(task_id, "异常", f"[{step_name}] 致命错误",
                        {"context": context_snapshot})
                    raise

                except Exception as e:
                    save_checkpoint(task_id, step_name, {"status": "failed"})
                    log(task_id, "异常", f"[{step_name}] 未捕获异常 → FatalError",
                        {"reason": str(e), "type": type(e).__name__,
                         "context": context_snapshot})
                    raise FatalError(
                        f"[{task_id}/{step_name}] {type(e).__name__}: {e}",
                        context,
                    ) from e

        return wrapper
    return decorator
