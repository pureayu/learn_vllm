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


def build_run_name(workload: str, num_requests: int, arrival_interval_ms: float, long_first: bool) -> str:
    run_name = f"{workload}_{num_requests}"
    if arrival_interval_ms > 0:
        run_name += f"_arr{int(arrival_interval_ms)}ms"
    else:
        run_name += "_arr0"
    if long_first:
        run_name += "_longfirst"
    return run_name


def build_common_cli(args: argparse.Namespace, workload: str) -> list[str]:
    cli = [
        "--model",
        args.model,
        "--workload",
        workload,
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
    headers = ["workload", "variant"] + SUMMARY_KEYS
    lines = [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join(["---"] * len(headers)) + " |",
    ]
    for row in rows:
        fields = [row["workload"], row["variant"]] + [format_value(row.get(key, "")) for key in SUMMARY_KEYS]
        lines.append("| " + " | ".join(fields) + " |")
    return "\n".join(lines) + "\n"


def run_cmd(cmd: list[str], cwd: str, env: dict[str, str]) -> subprocess.CompletedProcess:
    return subprocess.run(
        cmd,
        cwd=cwd,
        text=True,
        capture_output=True,
        env=env,
    )


def run_variant(
    *,
    repo: str,
    python_bin: str,
    workload: str,
    variant: str,
    threshold: int | None,
    out_root: Path,
    args: argparse.Namespace,
) -> dict:
    run_name = build_run_name(workload, args.num_requests, args.arrival_interval_ms, args.long_first)
    variant_root = out_root / workload / variant
    variant_root.mkdir(parents=True, exist_ok=True)
    cmd = [
        python_bin,
        str(Path(args.current_repo) / "benchmark_synthetic.py"),
        *build_common_cli(args, workload),
        "--output-dir",
        str(variant_root),
    ]
    if threshold is not None:
        cmd.extend(["--long-prefill-token-threshold", str(threshold)])
    env = os.environ.copy()
    env["PYTHONPATH"] = repo
    result = run_cmd(cmd, repo, env)
    (variant_root / "stdout.txt").write_text(result.stdout, encoding="utf-8")
    (variant_root / "stderr.txt").write_text(result.stderr, encoding="utf-8")
    if result.returncode != 0:
        raise RuntimeError(
            f"{workload}/{variant} failed with exit code {result.returncode}\n"
            f"stderr saved to {variant_root / 'stderr.txt'}"
        )
    summary = load_json(variant_root / run_name / "summary.json")
    return {"workload": workload, "variant": variant, **summary}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True)
    parser.add_argument("--baseline-repo", default="/home/pureayu/nano_vllm_baseline")
    parser.add_argument("--current-repo", default="/home/pureayu/nano_vllm")
    parser.add_argument("--baseline-python", default=sys.executable)
    parser.add_argument("--current-python", default=sys.executable)
    parser.add_argument("--workloads", nargs="+", default=["uniform_medium", "uniform_long", "mixed"])
    parser.add_argument("--num-requests", type=int, default=8)
    parser.add_argument("--arrival-interval-ms", type=float, default=10.0)
    parser.add_argument("--long-first", action="store_true")
    parser.add_argument("--enforce-eager", action="store_true")
    parser.add_argument("--tensor-parallel-size", type=int, default=1)
    parser.add_argument("--kvcache-block-size", type=int, default=256)
    parser.add_argument("--short-prompt-len", type=int, default=64)
    parser.add_argument("--short-output-len", type=int, default=64)
    parser.add_argument("--medium-prompt-len", type=int, default=256)
    parser.add_argument("--medium-output-len", type=int, default=128)
    parser.add_argument("--long-prompt-len", type=int, default=1024)
    parser.add_argument("--long-output-len", type=int, default=128)
    parser.add_argument("--thresholds", nargs="+", type=int, default=[512, 768])
    parser.add_argument("--output-dir", default="/home/pureayu/nano_vllm/results/ablation_runs")
    args = parser.parse_args()

    out_root = Path(args.output_dir)
    out_root.mkdir(parents=True, exist_ok=True)

    rows = []
    for workload in args.workloads:
        print(f"[ablation] running workload={workload} variant=baseline")
        rows.append(
            run_variant(
                repo=args.baseline_repo,
                python_bin=args.baseline_python,
                workload=workload,
                variant="baseline",
                threshold=None,
                out_root=out_root,
                args=args,
            )
        )
        for threshold in args.thresholds:
            variant = f"current_threshold{threshold}"
            print(f"[ablation] running workload={workload} variant={variant}")
            rows.append(
                run_variant(
                    repo=args.current_repo,
                    python_bin=args.current_python,
                    workload=workload,
                    variant=variant,
                    threshold=threshold,
                    out_root=out_root,
                    args=args,
                )
            )

    (out_root / "summary.json").write_text(
        json.dumps(rows, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    (out_root / "summary.md").write_text(
        make_markdown(rows),
        encoding="utf-8",
    )
    (out_root / "config.json").write_text(
        json.dumps(vars(args), indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    print(make_markdown(rows))
    print(f"saved to {out_root}")


if __name__ == "__main__":
    main()
