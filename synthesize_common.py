"""Shared helpers for RAG synthesis pipelines."""
import json
from pathlib import Path


def load_json_files(extracted_dir: Path) -> list:
    results = []
    for filepath in sorted(extracted_dir.glob("*.json")):
        if filepath.name.startswith("."):
            continue
        with open(filepath, encoding="utf-8") as file:
            try:
                results.append(json.load(file))
            except json.JSONDecodeError:
                pass
    return results


def write_text(path: Path, content: str):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as file:
        file.write(content)


def extract_first_n_methods(content: str, n: int = 5) -> list:
    methods = []
    for line in content.split("\n"):
        stripped = line.strip()
        if stripped.startswith("##") or stripped.startswith("###"):
            method = stripped.lstrip("#").strip()
            if method and not method.startswith(" ") and len(method) > 2:
                methods.append(method)
    return methods[:n]