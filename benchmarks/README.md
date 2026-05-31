# Benchmark Template

Use this folder to compare three execution modes:

- baseline workflow
- KaggleAgent
- ScenarioAgent

Recommended dimensions:

- main metric: AUC / KS / RMSE / Sharpe
- train-oot gap or backtest generalization gap
- runtime
- feature count
- human effort saved

## Suggested Workflow

1. Pick one public task.
2. Run the same dataset through baseline, KaggleAgent, and ScenarioAgent.
3. Fill in [benchmark_template.md](benchmarks/benchmark_template.md).
4. Export final results to CSV if you want a leaderboard-style table.
