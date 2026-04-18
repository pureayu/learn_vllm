import argparse
import json
import os
import subprocess
from pathlib import Path


COMMON_SUMMARY_KEYS = [
    "num_requests",
    "total_elapsed_s",
    "prefill_tokens",
    "decode_tokens",
    "avg_prefill_toks_per_s",
    "avg_decode_toks_per_s",
    "ttft_p50_s",
    "ttft_p95_s",
    "e2e_p50_s",
    "e2e_p95_s",
]


def build_run_name(args) -> str:
    run_name = f"{args.workload}_{args.num_requests}"
    if args.arrival_interval_ms > 0:
        run_name += f"_arr{int(args.arrival_interval_ms)}ms"
    else:
        run_name += "_arr0"
    if args.long_first:
        run_name += "_longfirst"
    return run_name


def build_common_cli(args) -> list[str]:
    cli = [
        "--model", args.model,
        "--workload", args.workload,
        "--num-requests", str(args.num_requests),
        "--arrival-interval-ms", str(args.arrival_interval_ms),
        "--short-prompt-len", str(args.short_prompt_len),
        "--short-output-len", str(args.short_output_len),
        "--medium-prompt-len", str(args.medium_prompt_len),
        "--medium-output-len", str(args.medium_output_len),
        "--long-prompt-len", str(args.long_prompt_len),
        "--long-output-len", str(args.long_output_len),
    ]
    if args.long_first:
        cli.append("--long-first")
    if args.enforce_eager:
        cli.append("--enforce-eager")
    return cli


def run_cmd(cmd: list[str], cwd: str, env: dict[str, str] | None = None):
    merged_env = os.environ.copy()
    if env:
        merged_env.update(env)
    return subprocess.run(
        cmd,
        cwd=cwd,
        text=True,
        capture_output=True,
        check=True,
        env=merged_env,
    )


def load_summary(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def load_metadata(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def format_float(value):
    if isinstance(value, float):
        return f"{value:.4f}"
    return str(value)


def make_markdown_table(rows: list[dict]) -> str:
    headers = ["variant"] + COMMON_SUMMARY_KEYS
    lines = [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join(["---"] * len(headers)) + " |",
    ]
    for row in rows:
        fields = [row["variant"]] + [format_float(row.get(key, "")) for key in COMMON_SUMMARY_KEYS]
        lines.append("| " + " | ".join(fields) + " |")
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True)
    parser.add_argument("--workload", choices=["uniform_short", "uniform_medium", "uniform_long", "mixed"], default="mixed")
    parser.add_argument("--num-requests", type=int, default=16)
    parser.add_argument("--arrival-interval-ms", type=float, default=10.0)
    parser.add_argument("--long-first", action="store_true")
    parser.add_argument("--enforce-eager", action="store_true")
    parser.add_argument("--short-prompt-len", type=int, default=64)
    parser.add_argument("--short-output-len", type=int, default=64)
    parser.add_argument("--medium-prompt-len", type=int, default=256)
    parser.add_argument("--medium-output-len", type=int, default=128)
    parser.add_argument("--long-prompt-len", type=int, default=2048)
    parser.add_argument("--long-output-len", type=int, default=256)
    parser.add_argument("--baseline-repo", default="/home/pureayu/nano_vllm_baseline")
    parser.add_argument("--current-repo", default="/home/pureayu/nano_vllm")
    parser.add_argument("--vllm-python", default="/home/pureayu/.venvs/vllm-bench/bin/python")
    parser.add_argument("--baseline-python", default="/home/pureayu/anaconda3/bin/python")
    parser.add_argument("--current-python", default="/home/pureayu/anaconda3/bin/python")
    parser.add_argument("--output-dir", default="/home/pureayu/nano_vllm/results/compare_runs")
    parser.add_argument("--current-long-prefill-token-threshold", type=int, default=768)
    args = parser.parse_args()

    common_cli = build_common_cli(args)
    run_name = build_run_name(args)
    compare_root = Path(args.output_dir) / run_name
    compare_root.mkdir(parents=True, exist_ok=True)

    baseline_out = compare_root / "baseline"
    current_out = compare_root / "current"
    vllm_out = compare_root / "vllm"
    baseline_out.mkdir(parents=True, exist_ok=True)
    current_out.mkdir(parents=True, exist_ok=True)
    vllm_out.mkdir(parents=True, exist_ok=True)

    baseline_cmd = [
        args.baseline_python,
        str(Path(args.current_repo) / "benchmark_synthetic.py"),
        *common_cli,
        "--output-dir", str(baseline_out),
    ]
    current_cmd = [
        args.current_python,
        str(Path(args.current_repo) / "benchmark_synthetic.py"),
        *common_cli,
        "--long-prefill-token-threshold", str(args.current_long_prefill_token_threshold),
        "--output-dir", str(current_out),
    ]
    vllm_cmd = [
        args.vllm_python,
        str(Path(args.current_repo) / "benchmark_vllm.py"),
        *common_cli,
        "--output-dir", str(vllm_out),
    ]

    baseline_result = run_cmd(
        baseline_cmd,
        args.baseline_repo,
        env={"PYTHONPATH": args.baseline_repo},
    )
    current_result = run_cmd(
        current_cmd,
        args.current_repo,
        env={"PYTHONPATH": args.current_repo},
    )
    vllm_result = run_cmd(
        vllm_cmd,
        args.current_repo,
    )

    baseline_summary = load_summary(baseline_out / run_name / "summary.json")
    current_summary = load_summary(current_out / run_name / "summary.json")
    vllm_summary = load_summary(vllm_out / run_name / "summary.json")

    rows = [
        {"variant": "baseline", **baseline_summary},
        {"variant": f"current_threshold{args.current_long_prefill_token_threshold}", **current_summary},
        {"variant": "vllm", **vllm_summary},
    ]
    table = make_markdown_table(rows)

    (compare_root / "comparison.json").write_text(
        json.dumps(rows, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    (compare_root / "comparison.md").write_text(
        table + "\n",
        encoding="utf-8",
    )
    (compare_root / "config.json").write_text(
        json.dumps(vars(args), indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    (compare_root / "baseline.stdout.txt").write_text(baseline_result.stdout, encoding="utf-8")
    (compare_root / "baseline.stderr.txt").write_text(baseline_result.stderr, encoding="utf-8")
    (compare_root / "current.stdout.txt").write_text(current_result.stdout, encoding="utf-8")
    (compare_root / "current.stderr.txt").write_text(current_result.stderr, encoding="utf-8")
    (compare_root / "vllm.stdout.txt").write_text(vllm_result.stdout, encoding="utf-8")
    (compare_root / "vllm.stderr.txt").write_text(vllm_result.stderr, encoding="utf-8")

    print(table)
    print(f"saved to {compare_root}")


if __name__ == "__main__":
    main()
