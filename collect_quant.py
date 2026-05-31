"""Compatibility wrapper for quant collection.

Prefer using:
    python collect.py --profile quant
"""
import sys

from collect import main


if __name__ == "__main__":
    raise SystemExit(main(["--profile", "quant", *sys.argv[1:]]))
