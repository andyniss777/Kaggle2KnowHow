"""Unified Kaggle notebook collector.

Use one entrypoint for different competition groups:
- default credit-risk competitions
- quant-finance competitions
- user-provided competition lists
"""
import argparse
import json
import os
import subprocess
import time
from pathlib import Path
from urllib.parse import urlencode
from urllib.request import Request, urlopen

KAGGLE_TOKEN = os.environ.get("KAGGLE_KEY", "")
KAGGLE_USERNAME = os.environ.get("KAGGLE_USERNAME", "")
BASE_URL = "https://www.kaggle.com/api/v1"
HEADERS = {"Authorization": f"Bearer {KAGGLE_TOKEN}"} if KAGGLE_TOKEN else {}
RAW_ROOT = Path(__file__).parent / "raw"

COLLECTION_PROFILES = {
    "credit": {
        "raw_subdir": ".",
        "page_size": 15,
        "top_n": None,
        "competitions": [
            "home-credit-default-risk",
            "amex-default-prediction",
            "ieee-fraud-detection",
            "porto-seguro-safe-driver-prediction",
            "home-credit-credit-risk-model-stability",
        ],
        "keywords": [
            "lgb", "lightgbm", "xgb", "xgboost",
            "gold", "silver", "1st", "2nd", "3rd",
            "solution", "winner", "place",
            "feature engineering", "feature selection",
            "extensive eda", "feature importance",
            "eda", "feature", "lag", "rank", "ensemble",
            "tuning", "model tuning",
        ],
        "manual_kernels": {
            "home-credit-default-risk": [
                ("willkoehrsen/start-here-a-gentle-introduction", "Top EDA intro"),
                ("willkoehrsen/introduction-to-manual-feature-engineering", "Feature engineering methodology"),
                ("ogrellier/feature-selection-with-null-importances", "Feature selection technique"),
                ("ogrellier/good-fun-with-ligthgbm", "LGBM tuning"),
                ("ogrellier/lighgbm-with-selected-features", "LGBM with feature selection"),
                ("willkoehrsen/intro-to-model-tuning-grid-and-random-search", "Model tuning guide"),
                ("willkoehrsen/automated-model-tuning", "Automated model tuning"),
            ],
            "amex-default-prediction": [
                ("ambrosm/amex-eda-which-makes-sense", "Top EDA notebook #3 votes"),
                ("thedevastator/amex-features-the-best-of-both-worlds", "Feature engineering"),
                ("finlay/amex-rank-ensemble", "Rank ensemble method"),
                ("thedevastator/lag-features-are-all-you-need", "Lag feature engineering"),
            ],
            "ieee-fraud-detection": [
                ("shahules/tackling-class-imbalance", "Imbalance handling methods"),
                ("paulorzp/gmean-of-low-correlation-lb-0-952x", "Low correlation ensemble"),
            ],
            "porto-seguro-safe-driver-prediction": [
                ("arthurtok/interactive-porto-insights-a-plot-ly-tutorial", "EDA with plotly viz"),
                ("bertcarremans/data-preparation-exploration", "Data preparation guide"),
                ("ogrellier/python-target-encoding-for-categorical-features", "Target encoding technique"),
            ],
            "home-credit-credit-risk-model-stability": [
                ("greysky/home-credit-baseline", "HC Stability baseline"),
                ("hideyukizushi/home-aftersubmissionsopen-3-11-2024-lb-567", "Top solution post-submission"),
                ("jonathanchan/votingclassifier-home-credit", "Voting ensemble method"),
            ],
        },
    },
    "quant": {
        "raw_subdir": "quant_finance",
        "page_size": 100,
        "top_n": 20,
        "competitions": [
            "jane-street-market-prediction",
            "jane-street-real-time-market-data-forecasting",
            "two-sigma-financial-news",
            "ubiquant-market-prediction",
            "optiver-realized-volatility-prediction",
            "optiver-trading-at-the-close",
            "g-research-crypto-forecasting",
            "jpx-tokyo-stock-exchange-prediction",
            "hull-tactical-market-prediction",
        ],
        "keywords": [
            "gold", "silver", "bronze", "medal",
            "1st", "2nd", "3rd", "4th", "5th",
            "winner", "winning", "solution", "top", "place",
            "most votes", "vote", "ensemble", "final submission",
        ],
        "manual_kernels": {
            "jane-street-market-prediction": [
                ("liangpang/jane-street-fast-loading-train-stateful-lstm", "stateful lstm baseline"),
            ],
            "jane-street-real-time-market-data-forecasting": [],
            "two-sigma-financial-news": [
                ("sohier/getting-started-with-using-news-to-predict-stock", "starter notebook"),
            ],
            "ubiquant-market-prediction": [
                ("kaggleqrdl/ubiquant-lgbm-baseline", "lgb baseline"),
            ],
            "optiver-realized-volatility-prediction": [
                ("jiashenliu/introduction-to-financial-concepts-and-data", "official tutorial"),
            ],
            "optiver-trading-at-the-close": [],
            "g-research-crypto-forecasting": [
                ("sohier/detailed-api-introduction", "api intro"),
            ],
            "jpx-tokyo-stock-exchange-prediction": [
                ("smeitoma/jpx-competition-metric-definition", "metric definition"),
            ],
            "hull-tactical-market-prediction": [],
        },
    },
}


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description="Collect top Kaggle notebooks for one or more competitions.")
    parser.add_argument("--profile", choices=sorted(COLLECTION_PROFILES.keys()), default="credit")
    parser.add_argument("--competitions", nargs="+", help="Override default competitions with explicit Kaggle slugs.")
    parser.add_argument("--output-subdir", help="Override output subdirectory under raw/.")
    parser.add_argument("--page-size", type=int, help="How many kernels to request from Kaggle API.")
    parser.add_argument("--top-n", type=int, help="Keep at most N selected kernels per competition.")
    parser.add_argument("--sleep", type=float, default=0.5, help="Seconds to sleep between downloads.")
    return parser.parse_args(argv)


def list_kernels(competition: str, page_size: int):
    if not KAGGLE_TOKEN:
        raise RuntimeError("KAGGLE_KEY is empty. Set env before listing kernels.")
    params = {
        "competition": competition,
        "sortBy": "voteCount",
        "pageSize": page_size,
    }
    query = urlencode(params)
    request = Request(f"{BASE_URL}/kernels/list?{query}", headers=HEADERS)
    with urlopen(request, timeout=60) as response:
        return json.loads(response.read().decode("utf-8"))


def should_download(title: str, keywords: list) -> bool:
    lowered = title.lower()
    return any(keyword in lowered for keyword in keywords)


def kernel_priority(title: str, keywords: list) -> int:
    lowered = title.lower()
    score = 0
    for index, keyword in enumerate(keywords):
        if keyword in lowered:
            score += 100 - index
    return score


def select_kernels(kernels: list, competition: str, profile_config: dict, top_n):
    seen_refs = set()
    selected = []
    keywords = profile_config["keywords"]
    manual_kernels = profile_config["manual_kernels"].get(competition, [])

    prioritized = sorted(
        kernels,
        key=lambda kernel: (
            kernel_priority(kernel.get("title", ""), keywords),
            kernel.get("totalVotes", 0),
        ),
        reverse=True,
    )

    for kernel in prioritized:
        ref = kernel.get("ref", "")
        if not ref or ref in seen_refs:
            continue

        title = kernel.get("title", "")
        votes = kernel.get("totalVotes", 0)
        priority_hit = should_download(title, keywords)

        if top_n is None:
            if priority_hit:
                selected.append({
                    "ref": ref,
                    "title": title,
                    "votes": votes,
                    "source": "priority",
                })
                seen_refs.add(ref)
        else:
            if priority_hit or len(selected) < top_n:
                selected.append({
                    "ref": ref,
                    "title": title,
                    "votes": votes,
                    "source": "priority" if priority_hit else "votes",
                })
                seen_refs.add(ref)
                if len(selected) >= top_n:
                    break

    for ref, reason in manual_kernels:
        if ref in seen_refs:
            continue
        selected.append({
            "ref": ref,
            "title": f"[MANUAL] {reason}",
            "votes": 0,
            "source": "manual",
        })
        seen_refs.add(ref)

    if not selected:
        fallback = prioritized[: max(5, top_n or 5)]
        for kernel in fallback:
            ref = kernel.get("ref", "")
            if not ref or ref in seen_refs:
                continue
            selected.append({
                "ref": ref,
                "title": kernel.get("title", ""),
                "votes": kernel.get("totalVotes", 0),
                "source": "fallback_votes",
            })
            seen_refs.add(ref)

    return selected if top_n is None else selected[:top_n]


def save_manifest(output_dir: Path, selected: list):
    manifest_path = output_dir / "_manifest.json"
    with open(manifest_path, "w", encoding="utf-8") as file:
        json.dump(selected, file, ensure_ascii=False, indent=2)


def download_kernel(ref: str, output_dir: Path) -> bool:
    env = os.environ.copy()
    if KAGGLE_USERNAME:
        env["KAGGLE_USERNAME"] = KAGGLE_USERNAME
    if KAGGLE_TOKEN:
        env["KAGGLE_KEY"] = KAGGLE_TOKEN

    result = subprocess.run(
        ["kaggle", "kernels", "pull", ref, "-p", str(output_dir)],
        env=env,
        capture_output=True,
        text=True,
    )

    if result.returncode != 0:
        print(f"    download failed: {result.stderr.strip()}")
        return False
    return True


def resolve_runtime_config(args):
    profile_config = COLLECTION_PROFILES[args.profile]
    return {
        "profile": args.profile,
        "competitions": args.competitions or profile_config["competitions"],
        "raw_dir": RAW_ROOT / (args.output_subdir or profile_config["raw_subdir"]),
        "page_size": args.page_size or profile_config["page_size"],
        "top_n": args.top_n if args.top_n is not None else profile_config["top_n"],
        "sleep": args.sleep,
        "profile_config": profile_config,
    }


def run_collection(runtime_config: dict) -> int:
    raw_dir = runtime_config["raw_dir"]
    raw_dir.mkdir(parents=True, exist_ok=True)

    if not KAGGLE_TOKEN:
        print("KAGGLE_KEY is empty. Set env before collecting notebooks.")
        return 1

    all_stats = {}
    for competition in runtime_config["competitions"]:
        print("=" * 60)
        print(f"processing: {competition}")
        print("=" * 60)

        competition_dir = raw_dir / competition
        competition_dir.mkdir(parents=True, exist_ok=True)

        try:
            kernels = list_kernels(competition, runtime_config["page_size"])
        except Exception as exc:
            print(f"  failed to list kernels: {exc}")
            all_stats[competition] = {"selected": 0, "downloaded": 0}
            continue

        selected = select_kernels(
            kernels,
            competition,
            runtime_config["profile_config"],
            runtime_config["top_n"],
        )
        save_manifest(competition_dir, selected)
        print(f"  selected {len(selected)} kernels")

        success_count = 0
        for item in selected:
            ref = item["ref"]
            title = item["title"]
            votes = item["votes"]
            source = item["source"]
            print(f"  downloading: {title} ({votes} votes, {source})")
            ok = download_kernel(ref, competition_dir)
            print(f"    {'ok' if ok else 'fail'}: {ref}")
            if ok:
                success_count += 1
            time.sleep(runtime_config["sleep"])

        all_stats[competition] = {"selected": len(selected), "downloaded": success_count}

    print("=" * 60)
    print("download summary")
    print("=" * 60)
    for competition, stats in all_stats.items():
        print(f"  {competition}: {stats['downloaded']}/{stats['selected']}")
    return 0


def main(argv=None):
    args = parse_args(argv)
    runtime_config = resolve_runtime_config(args)
    return run_collection(runtime_config)


if __name__ == "__main__":
    raise SystemExit(main())
