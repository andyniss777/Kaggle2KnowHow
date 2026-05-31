# Quickstart Demo

This folder provides a minimal public demo for the dual-agent workflow.

## Files

- [demo_config.yaml](examples/quickstart_demo/demo_config.yaml): config for both KaggleAgent and ScenarioAgent
- [generate_demo_data.py](examples/quickstart_demo/generate_demo_data.py): generates a small public CSV dataset
- `data/demo_train.csv`: created after running the generator

## Usage

### Generate demo data

```bash
python examples/quickstart_demo/generate_demo_data.py
```

### Kaggle playbook

```bash
python cli.py kaggle recommend -c examples/quickstart_demo/demo_config.yaml
```

### Scenario package

```bash
python cli.py scenario recommend -c examples/quickstart_demo/demo_config.yaml
```

### Full run

```bash
python cli.py scenario run-task -c examples/quickstart_demo/demo_config.yaml
```

The generated data is synthetic and only meant for workflow verification, not for model quality claims.
