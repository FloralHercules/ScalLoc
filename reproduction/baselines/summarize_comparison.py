from __future__ import annotations

import argparse
from pathlib import Path

from benchmark_common import summarize_comparison_root


def main() -> int:
    parser = argparse.ArgumentParser(description="Summarize all comparison methods with ScalLoc metrics")
    parser.add_argument("output_dir", type=Path)
    args = parser.parse_args()
    payload = summarize_comparison_root(args.output_dir)
    print(f"Methods: {', '.join(payload['methods'])}")
    print(f"CSV: {args.output_dir / 'comparison_metrics.csv'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
