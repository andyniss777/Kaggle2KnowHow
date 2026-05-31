# Contributing

## Development Flow

1. Create or update code only inside this repository copy.
2. Run the quick demo before submitting changes:

```bash
python examples/quickstart_demo/generate_demo_data.py
python cli.py kaggle recommend -c examples/quickstart_demo/demo_config.yaml
python cli.py scenario recommend -c examples/quickstart_demo/demo_config.yaml
python cli.py scenario run-task -c examples/quickstart_demo/demo_config.yaml
```

3. If you add new vertical know-how, update both:

- `agents_lib/scenario_registry.py`
- the corresponding files under `rag/`

4. If you add a new reusable local capability, place it under `skills/` and keep the API stable.

## Pull Request Checklist

- clear scope
- quick demo still passes
- README updated when user-facing behavior changes
- benchmark template updated if evaluation logic changes
