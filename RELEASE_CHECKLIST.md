# Release Checklist

Use this checklist before publishing Kaggle2KnowHow to GitHub.

## Repository Readiness

- README reflects the current repo structure
- LICENSE is present
- CONTRIBUTING guide is present
- ROADMAP is present
- `.gitignore` excludes runtime and local artifacts

## Demo Readiness

- `python examples/quickstart_demo/generate_demo_data.py` passes
- `python cli.py kaggle recommend -c examples/quickstart_demo/demo_config.yaml` passes
- `python cli.py scenario recommend -c examples/quickstart_demo/demo_config.yaml` passes
- `python cli.py scenario run-task -c examples/quickstart_demo/demo_config.yaml` passes
- demo output paths are not accidentally committed unless intended

## Kaggle Knowledge Pipeline Readiness

- raw assets needed for public repo are present under `raw/`
- extracted JSON assets needed for public repo are present under `extracted_jsons/` and `extracted_jsons_quant/`
- collection and synthesis scripts are present and runnable
- private credentials such as `kaggle.json` are not included

## Documentation Readiness

- screenshots are added if available
- benchmark template exists
- at least one benchmark result is planned or documented
- publishing scope is clearly explained

## Final Sanity Checks

- no private logs or secrets included
- no unwanted outputs committed
- repository name, README title, and positioning are aligned
- first-time user can understand the repo in under 5 minutes
