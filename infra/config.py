"""统一配置管理 — yaml + 环境变量

用法:
    from infra.config import config

    config.get("iv_threshold")         # 读取参数
    config.get("vif_threshold", 5)     # 带默认值
    config.get("model.lgb.num_leaves") # 嵌套 key 用点号
    config.env                          # 当前环境 dev/prod

规则:
  - 读取项目根目录 config.yaml
  - ENV 环境变量切换 dev/prod 配置块，缺省 dev
  - get() 先查 yaml 配置，再查环境变量（环境变量名 = key 全大写转下划线）
  - 敏感信息（password/secret/key/token）只走环境变量，不进 yaml
"""

import os
import sys

_PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

try:
    import yaml
except ImportError:
    yaml = None


def _load_yaml(path: str) -> dict:
    if yaml is None:
        raise ImportError("需要 pyyaml 库: pip install pyyaml")
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def _flatten(d: dict, prefix: str = "") -> dict:
    """递归展开嵌套 dict

    {"model": {"lgb": {"lr": 0.01}}} → {"model.lgb.lr": 0.01}
    """
    result = {}
    for k, v in d.items():
        key = f"{prefix}.{k}" if prefix else k
        if isinstance(v, dict):
            result.update(_flatten(v, key))
        else:
            result[key] = v
    return result


def _env_var_name(key: str) -> str:
    """config key 转环境变量名: model.lgb.lr → MODEL_LGB_LR"""
    return key.upper().replace(".", "_")


def _is_sensitive(key: str) -> bool:
    """判断 key 是否可能包含敏感信息"""
    sensitive_suffixes = ("password", "secret", "api_key", "token", "key")
    lower = key.lower()
    return any(lower.endswith(s) or lower.endswith("_" + s) for s in sensitive_suffixes)


class Config:
    """配置管理单例"""

    def __init__(self):
        self._cfg = {}
        self._env = "dev"
        self._loaded = False

    def _ensure_loaded(self):
        if self._loaded:
            return

        # 确定环境
        self._env = os.environ.get("ENV", "dev")

        # 读取 yaml
        yaml_path = os.path.join(_PROJECT_ROOT, "config.yaml")
        if os.path.isfile(yaml_path):
            try:
                raw = _load_yaml(yaml_path)
                block = raw.get(self._env, {})
                self._cfg = _flatten(block)
            except Exception as e:
                print(f"[config 警告] 读取 config.yaml 失败: {e}", file=sys.stderr)
        else:
            print(f"[config 提示] 未找到 config.yaml, 仅使用环境变量", file=sys.stderr)

        self._loaded = True

    @property
    def env(self) -> str:
        self._ensure_loaded()
        return self._env

    def get(self, key: str, default=None):
        """读取配置值

        查找顺序:
          1. 环境变量（敏感字段只查环境变量）
          2. yaml 配置
          3. 默认值

        Args:
            key: 配置键，支持点号嵌套 (model.lgb.lr)
            default: 查不到时返回的默认值
        """
        self._ensure_loaded()

        # 敏感字段只走环境变量
        if _is_sensitive(key):
            return os.environ.get(_env_var_name(key), default)

        # 环境变量优先
        env_val = os.environ.get(_env_var_name(key))
        if env_val is not None:
            return self._cast(env_val)

        # yaml 配置
        if key in self._cfg:
            return self._cfg[key]

        return default

    @staticmethod
    def _cast(val: str):
        """环境变量值都是字符串，尝试转成合理类型"""
        # bool
        if val.lower() in ("true", "1", "yes"):
            return True
        if val.lower() in ("false", "0", "no"):
            return False
        # int
        try:
            return int(val)
        except ValueError:
            pass
        # float
        try:
            return float(val)
        except ValueError:
            pass
        return val


config = Config()
