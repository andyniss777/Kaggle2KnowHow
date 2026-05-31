"""Shared helpers for notebook analysis pipelines."""
import json
from pathlib import Path


def extract_notebook_content(filepath: Path) -> str:
    if filepath.suffix == ".ipynb":
        return extract_ipynb(filepath)
    if filepath.suffix == ".py":
        return filepath.read_text(encoding="utf-8", errors="replace")
    return ""


def extract_ipynb(filepath: Path) -> str:
    import nbformat

    with open(filepath, encoding="utf-8", errors="replace") as file:
        notebook = nbformat.read(file, as_version=4)

    parts = []
    for cell in notebook.cells:
        source = cell.source.strip()
        if not source:
            continue
        prefix = "[说明]" if cell.cell_type == "markdown" else "[代码]"
        parts.append(f"{prefix}\n{source}")
    return "\n\n".join(parts)


def collect_notebook_files(raw_dir: Path) -> list:
    notebook_files = []
    for competition_dir in raw_dir.iterdir():
        if not competition_dir.is_dir():
            continue
        for filepath in competition_dir.iterdir():
            if filepath.suffix in {".ipynb", ".py"}:
                notebook_files.append(filepath)
    return sorted(notebook_files)


def load_existing_json(output_path: Path):
    if not output_path.exists():
        return None
    with open(output_path, encoding="utf-8") as file:
        return json.load(file)


def save_json(output_path: Path, result: dict):
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as file:
        json.dump(result, file, ensure_ascii=False, indent=2)


def append_text_line(path: Path, line: str):
    with open(path, "a", encoding="utf-8") as file:
        file.write(f"{line}\n")