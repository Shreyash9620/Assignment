"""Command line interface for running the airline analytics pipeline."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from .analysis import run_pipeline
from .config import load_config


def parse_args() -> argparse.Namespace:
    """Parse CLI arguments."""
    parser = argparse.ArgumentParser(
        description="Run end-to-end descriptive, predictive, and text analytics pipeline."
    )
    parser.add_argument(
        "--config",
        required=True,
        help="Path to YAML config file.",
    )
    return parser.parse_args()


def main() -> int:
    """CLI entrypoint."""
    args = parse_args()
    config_path = Path(args.config)
    if not config_path.exists():
        print(f"[ERROR] Config file does not exist: {config_path}", file=sys.stderr)
        return 1

    config = load_config(str(config_path))
    summary = run_pipeline(config)
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
