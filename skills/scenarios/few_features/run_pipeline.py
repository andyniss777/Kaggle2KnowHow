"""两特征场景 workflow 入口。

当前采取轻量封装：复用现有 ModelingAgent 的 phase1 / phase2 / report，
将其显式暴露为 few_features 场景的可接管入口。
"""

from agents_lib.modeling_agent import ModelingAgent


def run(agent: ModelingAgent):
    """执行 few_features workflow。"""
    agent.phase1()
    agent.phase2()
    agent.ctx.write_summary()
    agent.generate_report(variant=None)


def main(config: dict):
    """独立运行入口。"""
    agent = ModelingAgent(config, auto_yes=False)
    run(agent)
