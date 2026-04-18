import argparse
import asyncio
import json
from pathlib import Path
from time import perf_counter

from vllm import SamplingParams
from vllm.engine.arg_utils import AsyncEngineArgs
from vllm.engine.async_llm_engine import AsyncLLMEngine


def build_distinct_prompt(seq_idx: int, prompt_len: int) -> list[int]:
    base = 1000 + seq_idx * 5000
    return [base + i for i in range(prompt_len)]


def build_uniform_workload(num_requests: int, prompt_len: int, output_len: int):
    prompts = [build_distinct_prompt(i, prompt_len) for i in range(num_requests)]
    sampling_params = [
        SamplingParams(temperature=0.6, max_tokens=output_len)
        for _ in range(num_requests)
    ]
    return prompts, sampling_params


def build_mixed_workload(
    num_requests: int,
    short_prompt_len: int,
    short_output_len: int,
    long_prompt_len: int,
    long_output_len: int,
):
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
        return build_uniform_workload(
            args.num_requests,
            args.short_prompt_len,
            args.short_output_len,
        )
    if args.workload == "uniform_medium":
        return build_uniform_workload(
            args.num_requests,
            args.medium_prompt_len,
            args.medium_output_len,
        )
    if args.workload == "uniform_long":
        return build_uniform_workload(
            args.num_requests,
            args.long_prompt_len,
            args.long_output_len,
        )
    if args.workload == "mixed":
        return build_mixed_workload(
            args.num_requests,
            args.short_prompt_len,
            args.short_output_len,
            args.long_prompt_len,
            args.long_output_len,
        )
    raise ValueError(f"Unsupported workload: {args.workload}")


def percentile(values: list[float], q: float) -> float:
    if not values:
        return 0.0
    values = sorted(values)
    idx = min(len(values) - 1, max(0, int((len(values) - 1) * q)))
    return values[idx]


async def run_request(engine, req_idx, prompt_tokens, sampling_params, arrival_offset_ms):
    await asyncio.sleep(arrival_offset_ms / 1000.0)
    arrival = perf_counter()
    first_token_time = None
    finish_time = None
    final_output = None

    async for request_output in engine.generate(
        {"prompt_token_ids": prompt_tokens},
        sampling_params,
        request_id=f"req-{req_idx}",
    ):
        now = perf_counter()
        completion = request_output.outputs[0]
        if first_token_time is None and len(completion.token_ids) > 0:
            first_token_time = now
        final_output = request_output
        if request_output.finished:
            finish_time = now
            break

    if final_output is None:
        raise RuntimeError(f"request {req_idx} produced no output")

    completion = final_output.outputs[0]
    completion_token_ids = list(completion.token_ids)
    return {
        "seq_id": req_idx,
        "prompt_tokens": len(prompt_tokens),
        "completion_tokens": len(completion_token_ids),
        "ttft_s": first_token_time - arrival if first_token_time is not None else None,
        "e2e_latency_s": finish_time - arrival if finish_time is not None else None,
        "finished": final_output.finished,
        "token_ids": completion_token_ids,
        "text": completion.text,
    }


async def run_benchmark(args):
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

    engine_args = AsyncEngineArgs(
        model=args.model,
        tensor_parallel_size=args.tensor_parallel_size,
        gpu_memory_utilization=args.gpu_memory_utilization,
        max_num_batched_tokens=args.max_num_batched_tokens,
        max_num_seqs=args.max_num_seqs,
        max_model_len=args.max_model_len,
        block_size=args.block_size,
        enforce_eager=args.enforce_eager,
        enable_prefix_caching=False,
        disable_log_stats=True,
        enable_chunked_prefill=True,
    )
    engine = AsyncLLMEngine.from_engine_args(engine_args)
    start = perf_counter()
    try:
        tasks = [
            asyncio.create_task(
                run_request(engine, i, prompt, sp, offset_ms)
            )
            for i, (prompt, sp, offset_ms) in enumerate(
                zip(prompts, sampling_params, arrival_offsets_ms)
            )
        ]
        request_metrics = await asyncio.gather(*tasks)
    finally:
        engine.shutdown()
    end = perf_counter()

    outputs = [
        {"text": metric["text"], "token_ids": metric["token_ids"]}
        for metric in sorted(request_metrics, key=lambda x: x["seq_id"])
    ]
    request_metrics = [
        {
            "seq_id": metric["seq_id"],
            "prompt_tokens": metric["prompt_tokens"],
            "completion_tokens": metric["completion_tokens"],
            "ttft_s": metric["ttft_s"],
            "e2e_latency_s": metric["e2e_latency_s"],
            "finished": metric["finished"],
        }
        for metric in sorted(request_metrics, key=lambda x: x["seq_id"])
    ]
    ttfts = [m["ttft_s"] for m in request_metrics if m["ttft_s"] is not None]
    e2e_latencies = [m["e2e_latency_s"] for m in request_metrics if m["e2e_latency_s"] is not None]
    total_prefill_tokens = sum(len(prompt) for prompt in prompts)
    total_decode_tokens = sum(m["completion_tokens"] for m in request_metrics)
    summary = {
        "num_requests": len(prompts),
        "total_elapsed_s": end - start,
        "prefill_tokens": total_prefill_tokens,
        "decode_tokens": total_decode_tokens,
        "avg_prefill_toks_per_s": total_prefill_tokens / (end - start) if end > start else 0.0,
        "avg_decode_toks_per_s": total_decode_tokens / (end - start) if end > start else 0.0,
        "ttft_p50_s": percentile(ttfts, 0.50),
        "ttft_p95_s": percentile(ttfts, 0.95),
        "e2e_p50_s": percentile(e2e_latencies, 0.50),
        "e2e_p95_s": percentile(e2e_latencies, 0.95),
    }
    return prompts, sampling_params, arrival_offsets_ms, outputs, request_metrics, summary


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
    parser.add_argument("--gpu-memory-utilization", type=float, default=0.9)
    parser.add_argument("--max-num-batched-tokens", type=int, default=16384)
    parser.add_argument("--max-num-seqs", type=int, default=512)
    parser.add_argument("--max-model-len", type=int, default=4096)
    parser.add_argument("--block-size", type=int, default=16)
    parser.add_argument("--short-prompt-len", type=int, default=64)
    parser.add_argument("--short-output-len", type=int, default=64)
    parser.add_argument("--medium-prompt-len", type=int, default=256)
    parser.add_argument("--medium-output-len", type=int, default=128)
    parser.add_argument("--long-prompt-len", type=int, default=1024)
    parser.add_argument("--long-output-len", type=int, default=128)
    parser.add_argument(
        "--output-dir",
        default="/home/pureayu/nano_vllm/results/vllm_compare",
    )
    args = parser.parse_args()

    prompts, sampling_params, arrival_offsets_ms, outputs, request_metrics, summary = asyncio.run(
        run_benchmark(args)
    )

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
        "gpu_memory_utilization": args.gpu_memory_utilization,
        "max_num_batched_tokens": args.max_num_batched_tokens,
        "max_num_seqs": args.max_num_seqs,
        "max_model_len": args.max_model_len,
        "block_size": args.block_size,
        "short_prompt_len": args.short_prompt_len,
        "short_output_len": args.short_output_len,
        "medium_prompt_len": args.medium_prompt_len,
        "medium_output_len": args.medium_output_len,
        "long_prompt_len": args.long_prompt_len,
        "long_output_len": args.long_output_len,
        "sampling_params": [
            {
                "temperature": sp.temperature,
                "max_tokens": sp.max_tokens,
                "top_p": sp.top_p,
                "top_k": sp.top_k,
            }
            for sp in sampling_params
        ],
        "prompt_lens": [len(prompt) for prompt in prompts],
        "arrival_offsets_ms": arrival_offsets_ms,
    }

    (out_dir / "metadata.json").write_text(
        json.dumps(metadata, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    (out_dir / "summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    (out_dir / "request_metrics.json").write_text(
        json.dumps(request_metrics, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    (out_dir / "outputs.json").write_text(
        json.dumps(outputs, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    print(json.dumps(summary, indent=2, ensure_ascii=False))
    print(f"saved to {out_dir}")


if __name__ == "__main__":
    main()
