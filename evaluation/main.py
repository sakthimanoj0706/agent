from __future__ import annotations
import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from orchestrate.config import Config
from orchestrate.eval.evaluator import evaluate_output, write_evaluation_md, write_usage_report


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate generated output.csv")
    parser.add_argument("--output", type=str, default=None)
    parser.add_argument("--dataset-dir", type=str, default=None, help="Override dataset directory")
    parser.add_argument("--requests-csv", type=str, default=None, help="Override marketing_requests.csv path")
    parser.add_argument("--usage-json", type=str, default=None, help="Optional usage summary JSON path")
    args = parser.parse_args()

    config = Config.from_env(ROOT)
    if args.dataset_dir:
        config.dataset_dir = Path(args.dataset_dir)
        if not args.requests_csv:
            config.requests_csv = config.dataset_dir / "marketing_requests.csv"
    if args.requests_csv:
        config.requests_csv = Path(args.requests_csv)
    output_csv = Path(args.output) if args.output else config.output_csv
    report = evaluate_output(output_csv, config.requests_csv, config.dataset_dir)
    write_evaluation_md(report, config.eval_dir / "evaluation.md")

    usage = {}
    usage_path = Path(args.usage_json) if args.usage_json else (config.traces_dir / "usage_summary.json")
    if usage_path.exists():
        usage = json.loads(usage_path.read_text(encoding="utf-8"))
    write_usage_report({"usage": usage}, config.eval_dir / "usage_report.md")

    print(json.dumps(report["summary"], ensure_ascii=False))
    print(f"Wrote {config.eval_dir / 'evaluation.md'}")
    print(f"Wrote {config.eval_dir / 'usage_report.md'}")


if __name__ == "__main__":
    main()
