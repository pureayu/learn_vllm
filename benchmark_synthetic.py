import argparse
import json
from dataclasses import asdict
from pathlib import Path

from nanovllm import LLM, SamplingParams


def build_distinct_prompt(seq_idx: int, prompt_len: int) -> list[int]:
    # Keep prompts deterministic and distinct across requests to avoid
    # prefix-cache pollution during scheduler baselining.
    base = 1000 + seq_idx * 5000
    return [base + i for i in range(prompt_len)]


def build_uniform_workload(num_requests: int, prompt_len: int, output_len: int):
    prompts = [build_distinct_prompt(i, prompt_len) for i in range(num_requests)]
    sampling_params = [
        SamplingParams(temperature=0.6, max_tokens=output_len)
        for _ in range(num_requests)
    ]
    return prompts, sampling_params


def build_mixed_workload(num_requests: int, short_prompt_len: int, short_output_len: int,
                         long_prompt_len: int, long_output_len: int):
    num_short = num_requests // 2
    num_long = num_requests - num_short
    prompts = []
    sampling_params = []
    for i in range(num_short):
        prompts.append(build_distinct_prompt(i, short_prompt_len))
        sampling_params.append(
            SamplingParams(temperature=0.6, max_tokens=short_output_len)
        )
    for i in range(num_long):
        prompts.append(build_distinct_prompt(num_short + i, long_prompt_len))
        sampling_params.append(
            SamplingParams(temperature=0.6, max_tokens=long_output_len)
        )
    return prompts, sampling_params


def build_workload(args):
    if args.workload == "uniform_short":
        return build_uniform_workload(args.num_requests, args.short_prompt_len, args.short_output_len)
    if args.workload == "uniform_medium":
        return build_uniform_workload(args.num_requests, args.medium_prompt_len, args.medium_output_len)
    if args.workload == "uniform_long":
        return build_uniform_workload(args.num_requests, args.long_prompt_len, args.long_output_len)
    if args.workload == "mixed":
        return build_mixed_workload(
            args.num_requests,
            args.short_prompt_len,
            args.short_output_len,
            args.long_prompt_len,
            args.long_output_len,
        )
    raise ValueError(f"Unsupported workload: {args.workload}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True)
    parser.add_argument(
        "--workload",
        choices=["uniform_short", "uniform_medium", "uniform_long", "mixed"],
        default="mixed",
    )
    parser.add_argument("--num-requests", type=int, default=8)
    parser.add_argument("--arrival-interval-ms", type=float, default=0.0)
    parser.add_argument("--long-first", action="store_true")
    parser.add_argument("--enforce-eager", action="store_true")
    parser.add_argument("--tensor-parallel-size", type=int, default=1)
    parser.add_argument("--long-prefill-token-threshold", type=int, default=768)
    parser.add_argument("--max-prefill-chunk-tokens", dest="legacy_max_prefill_chunk_tokens", type=int)
    parser.add_argument("--kvcache-block-size", type=int, default=256)
    parser.add_argument("--short-prompt-len", type=int, default=64)
    parser.add_argument("--short-output-len", type=int, default=64)
    parser.add_argument("--medium-prompt-len", type=int, default=256)
    parser.add_argument("--medium-output-len", type=int, default=128)
    parser.add_argument("--long-prompt-len", type=int, default=1024)
    parser.add_argument("--long-output-len", type=int, default=128)
    parser.add_argument(
        "--output-dir",
        default="/home/pureayu/nano_vllm/results",
    )
    args = parser.parse_args()
    if args.legacy_max_prefill_chunk_tokens is not None:
        args.long_prefill_token_threshold = args.legacy_max_prefill_chunk_tokens

    prompts, sampling_params = build_workload(args)
    if args.long_first:
        paired = sorted(
            zip(prompts, sampling_params),
            key=lambda x: len(x[0]),
            reverse=True,
        )
        prompts = [prompt for prompt, _ in paired]
        sampling_params = [sp for _, sp in paired]
    arrival_offsets_ms = [i * args.arrival_interval_ms for i in range(len(prompts))]

    llm = LLM(
        args.model,
        enforce_eager=args.enforce_eager,
        tensor_parallel_size=args.tensor_parallel_size,
        long_prefill_token_threshold=args.long_prefill_token_threshold,
        kvcache_block_size=args.kvcache_block_size,
    )
    try:
        if args.arrival_interval_ms > 0:
            outputs = llm.generate_with_arrivals(
                prompts,
                sampling_params,
                arrival_offsets_ms,
                use_tqdm=False,
            )
        else:
            outputs = llm.generate(prompts, sampling_params, use_tqdm=False)
        summary = llm.get_metrics_summary()
        request_metrics = llm.get_request_metrics()
        step_stats = llm.get_step_stats()
    finally:
        llm.exit()

    run_name = f"{args.workload}_{args.num_requests}"
    if args.arrival_interval_ms > 0:
        run_name += f"_arr{int(args.arrival_interval_ms)}ms"
    else:
        run_name += "_arr0"
    if args.long_first:
        run_name += "_longfirst"
    out_dir = Path(args.output_dir) / run_name
    out_dir.mkdir(parents=True, exist_ok=True)

    metadata = {
        "workload": args.workload,
        "num_requests": args.num_requests,
        "arrival_interval_ms": args.arrival_interval_ms,
        "long_first": args.long_first,
        "model": args.model,
        "enforce_eager": args.enforce_eager,
        "tensor_parallel_size": args.tensor_parallel_size,
        "long_prefill_token_threshold": args.long_prefill_token_threshold,
        "kvcache_block_size": args.kvcache_block_size,
        "short_prompt_len": args.short_prompt_len,
        "short_output_len": args.short_output_len,
        "medium_prompt_len": args.medium_prompt_len,
        "medium_output_len": args.medium_output_len,
        "long_prompt_len": args.long_prompt_len,
        "long_output_len": args.long_output_len,
        "sampling_params": [asdict(sp) for sp in sampling_params],
        "prompt_lens": [len(prompt) for prompt in prompts],
        "arrival_offsets_ms": arrival_offsets_ms,
    }

    (out_dir / "metadata.json").write_text(
        json.dumps(metadata, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    (out_dir / "summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    (out_dir / "request_metrics.json").write_text(
        json.dumps(request_metrics, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    (out_dir / "step_stats.json").write_text(
        json.dumps(step_stats, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    (out_dir / "outputs.json").write_text(
        json.dumps(outputs, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    print(json.dumps(summary, indent=2, ensure_ascii=False))
    print(f"saved to {out_dir}")


if __name__ == "__main__":
    main()
