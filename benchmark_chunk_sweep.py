import argparse
import json
import os
import subprocess
import sys
from pathlib import Path


SUMMARY_KEYS = [
    "num_requests",
    "num_steps",
    "total_elapsed_s",
    "prefill_tokens",
    "decode_tokens",
    "avg_prefill_toks_per_s",
    "avg_decode_toks_per_s",
    "ttft_p50_s",
    "ttft_p95_s",
    "e2e_p50_s",
    "e2e_p95_s",
    "prefix_cache_hits",
    "prefix_cache_misses",
    "num_preemptions",
]


def build_run_name(args: argparse.Namespace) -> str:
    run_name = f"{args.workload}_{args.num_requests}"
    if args.arrival_interval_ms > 0:
        run_name += f"_arr{int(args.arrival_interval_ms)}ms"
    else:
        run_name += "_arr0"
    if args.long_first:
        run_name += "_longfirst"
    return run_name


def build_common_cli(args: argparse.Namespace) -> list[str]:
    cli = [
        "--model",
        args.model,
        "--workload",
        args.workload,
        "--num-requests",
        str(args.num_requests),
        "--arrival-interval-ms",
        str(args.arrival_interval_ms),
        "--tensor-parallel-size",
        str(args.tensor_parallel_size),
        "--kvcache-block-size",
        str(args.kvcache_block_size),
        "--short-prompt-len",
        str(args.short_prompt_len),
        "--short-output-len",
        str(args.short_output_len),
        "--medium-prompt-len",
        str(args.medium_prompt_len),
        "--medium-output-len",
        str(args.medium_output_len),
        "--long-prompt-len",
        str(args.long_prompt_len),
        "--long-output-len",
        str(args.long_output_len),
    ]
    if args.long_first:
        cli.append("--long-first")
    if args.enforce_eager:
        cli.append("--enforce-eager")
    return cli


def load_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def format_value(value):
    if isinstance(value, float):
        return f"{value:.4f}"
    return str(value)


def make_markdown(rows: list[dict]) -> str:
    headers = ["threshold"] + SUMMARY_KEYS
    lines = [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join(["---"] * len(headers)) + " |",
    ]
    for row in rows:
        fields = [str(row["threshold"])] + [format_value(row.get(key, "")) for key in SUMMARY_KEYS]
        lines.append("| " + " | ".join(fields) + " |")
    return "\n".join(lines) + "\n"


def run_one(
    args: argparse.Namespace,
    threshold: int,
    sweep_root: Path,
    common_cli: list[str],
    run_name: str,
) -> dict:
    run_dir = sweep_root / f"threshold_{threshold}"
    run_dir.mkdir(parents=True, exist_ok=True)
    cmd = [
        args.python,
        str(Path(args.repo) / "benchmark_synthetic.py"),
        *common_cli,
        "--long-prefill-token-threshold",
        str(threshold),
        "--output-dir",
        str(run_dir),
    ]
    env = os.environ.copy()
    env["PYTHONPATH"] = args.repo
    result = subprocess.run(
        cmd,
        cwd=args.repo,
        text=True,
        capture_output=True,
        env=env,
    )
    (run_dir / "stdout.txt").write_text(result.stdout, encoding="utf-8")
    (run_dir / "stderr.txt").write_text(result.stderr, encoding="utf-8")
    if result.returncode != 0:
        raise RuntimeError(
            f"threshold={threshold} failed with exit code {result.returncode}\n"
            f"stderr saved to {run_dir / 'stderr.txt'}"
        )
    summary = load_json(run_dir / run_name / "summary.json")
    return {"threshold": threshold, **summary}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True)
    parser.add_argument("--repo", default="/home/pureayu/nano_vllm")
    parser.add_argument("--python", default=sys.executable)
    parser.add_argument(
        "--workload",
        choices=["uniform_short", "uniform_medium", "uniform_long", "mixed"],
        default="mixed",
    )
    parser.add_argument("--num-requests", type=int, default=16)
    parser.add_argument("--arrival-interval-ms", type=float, default=10.0)
    parser.add_argument("--long-first", action="store_true")
    parser.add_argument("--enforce-eager", action="store_true")
    parser.add_argument("--tensor-parallel-size", type=int, default=1)
    parser.add_argument("--kvcache-block-size", type=int, default=256)
    parser.add_argument("--short-prompt-len", type=int, default=64)
    parser.add_argument("--short-output-len", type=int, default=64)
    parser.add_argument("--medium-prompt-len", type=int, default=256)
    parser.add_argument("--medium-output-len", type=int, default=128)
    parser.add_argument("--long-prompt-len", type=int, default=2048)
    parser.add_argument("--long-output-len", type=int, default=256)
    parser.add_argument("--thresholds", nargs="+", type=int, default=[256, 512, 768, 1024])
    parser.add_argument("--output-dir", default="/home/pureayu/nano_vllm/results/chunk_sweep")
    args = parser.parse_args()

    run_name = build_run_name(args)
    common_cli = build_common_cli(args)
    sweep_root = Path(args.output_dir) / run_name
    sweep_root.mkdir(parents=True, exist_ok=True)

    rows = []
    for threshold in args.thresholds:
        print(f"[chunk-sweep] running threshold={threshold}")
        rows.append(run_one(args, threshold, sweep_root, common_cli, run_name))

    rows.sort(key=lambda row: row["threshold"])
    (sweep_root / "summary.json").write_text(
        json.dumps(rows, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    (sweep_root / "summary.md").write_text(
        make_markdown(rows),
        encoding="utf-8",
    )
    (sweep_root / "config.json").write_text(
        json.dumps(vars(args), indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    print(make_markdown(rows))
    print(f"saved to {sweep_root}")


if __name__ == "__main__":
    main()
