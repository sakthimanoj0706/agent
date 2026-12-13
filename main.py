from __future__ import annotations
import argparse
import sys
from pathlib import Path

# allow `python main.py` from standalone repo root
ROOT = Path(__file__).resolve().parent
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from orchestrate.config import Config
from orchestrate.runner import run_all


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Hackathon Orchestrate agent")
    parser.add_argument("--limit", type=int, default=None, help="Run first N cases only")
    parser.add_argument("--cases", type=str, default=None, help="Comma-separated case IDs")
    parser.add_argument("--no-llm", action="store_true", help="Disable LLM decision layer")
    parser.add_argument("--llm-policy", type=str, default=None, choices=["selective", "all", "off"],
                        help="LLM selection policy (default from ORCHESTRATE_LLM_POLICY or selective)")
    parser.add_argument("--max-new-llm-calls", type=int, default=None,
                        help="Maximum new LLM calls in selective mode (default 4)")
    parser.add_argument("--reuse-slice", type=str, default=None,
                        help="Optional verified reliability slice JSON to reuse matching decisions")
    parser.add_argument("--llm-cases", type=str, default=None,
                        help="Optional comma-separated priority case IDs for new selective LLM calls")
    parser.add_argument("--quota-stop-pct", type=float, default=None,
                        help="Stop new Antigravity calls if remaining quota <= this percentage (default 35.0)")
    parser.add_argument("--provider", type=str, default=None, help="Override LLM provider (antigravity|opencode)")
    parser.add_argument("--model", type=str, default=None, help="Override LLM model")
    parser.add_argument("--dataset-dir", type=str, default=None, help="Override dataset directory")
    parser.add_argument("--requests-csv", type=str, default=None, help="Override marketing_requests.csv path")
    parser.add_argument("--output", type=str, default=None, help="Override output CSV path")
    parser.add_argument("--traces-dir", type=str, default=None, help="Override trace directory")
    args = parser.parse_args()

    config = Config.from_env(ROOT)
    if args.dataset_dir:
        config.dataset_dir = Path(args.dataset_dir)
        if not args.requests_csv:
            config.requests_csv = config.dataset_dir / "marketing_requests.csv"
    if args.requests_csv:
        config.requests_csv = Path(args.requests_csv)
    if args.provider:
        config.llm_provider = args.provider.strip().lower()
    if args.model:
        config.llm_model = args.model.strip()
    if args.no_llm:
        config.llm_enabled = False
    case_ids = [c.strip() for c in args.cases.split(",") if c.strip()] if args.cases else None
    llm_cases = [c.strip() for c in args.llm_cases.split(",") if c.strip()] if args.llm_cases else None
    summary = run_all(
        config,
        limit=args.limit,
        case_ids=case_ids,
        output_csv=Path(args.output) if args.output else None,
        traces_dir=Path(args.traces_dir) if args.traces_dir else None,
        llm_policy=args.llm_policy,
        max_new_llm_calls=args.max_new_llm_calls,
        reuse_slice=Path(args.reuse_slice) if args.reuse_slice else None,
        quota_stop_pct=args.quota_stop_pct,
        selected_cases_override=llm_cases,
    )
    print("Run complete")
    print(f"Cases: {summary['cases']}  policy={summary['llm_policy']}  "
          f"sources={summary['decision_counts']}")
    print(f"Output: {summary['output_csv']}")
    print(f"Traces: {summary['traces_dir']}")
    print(f"LLM enabled: {summary['llm_enabled']}  model calls: {summary['llm_model_calls']}  "
          f"reused: {summary['llm_reused_cases']}  new_called: {summary['llm_new_cases_called']}  "
          f"accepted: {summary['llm_accepted']}  fallbacks: {summary['llm_fallbacks']}")
    usage = summary["usage"]
    print(f"Tokens: input={usage['input_tokens']} output={usage['output_tokens']} "
          f"total={usage['total_tokens']} cost={usage['reported_cost_usd']}")
    if usage.get("provider_error"):
        print(f"Provider error: {usage['provider_error']}")


if __name__ == "__main__":
    main()
