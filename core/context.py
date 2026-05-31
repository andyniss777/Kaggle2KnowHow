"""运行上下文 — 每次运行创建独立输出目录，记录配置和状态"""

import os
import json
import shutil
from datetime import datetime


class RunContext:
    """一次运行的上下文，管理输出目录和运行状态"""

    def __init__(self, config: dict, output_root: str, run_name: str = None):
        self.config = config
        self.project_name = config.get("project", {}).get("name", "unnamed")

        # 创建带时间戳的运行目录
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        run_id = run_name or f"{timestamp}"
        self.run_dir = os.path.join(output_root, self.project_name, run_id)
        os.makedirs(self.run_dir, exist_ok=True)

        # 记录各步骤输出路径
        self._artifacts = {}
        self._guardrail_log = []
        self._meta = {}

        # 保存本次运行的配置副本
        config_copy_path = os.path.join(self.run_dir, "config.yaml")
        if not os.path.exists(config_copy_path):
            import yaml
            with open(config_copy_path, "w", encoding="utf-8") as f:
                yaml.dump(config, f, allow_unicode=True, default_flow_style=False)

    @property
    def artifact_dir(self) -> str:
        return self.run_dir

    def register_artifact(self, name: str, filename: str):
        """注册一个产出文件"""
        path = os.path.join(self.run_dir, filename)
        self._artifacts[name] = path
        return path

    def get_artifact(self, name: str) -> str:
        return self._artifacts.get(name)

    def log_guardrail(self, level: str, check: str, message: str):
        """记录安全检查日志"""
        entry = {"level": level, "check": check, "message": message}
        self._guardrail_log.append(entry)

    def set_meta(self, key: str, value):
        """记录运行级元信息。"""
        self._meta[key] = value

    def write_summary(self):
        """写入运行摘要"""
        summary = {
            "project": self.project_name,
            "artifacts": self._artifacts,
            "guardrails": self._guardrail_log,
            "meta": self._meta,
        }
        path = os.path.join(self.run_dir, "summary.json")
        with open(path, "w", encoding="utf-8") as f:
            json.dump(summary, f, ensure_ascii=False, indent=2)

    def write_report_csv(self, df, name: str):
        """将 DataFrame 输出为 CSV 并注册"""
        path = self.register_artifact(name, f"{name}.csv")
        df.to_csv(path, index=False)
        return path
