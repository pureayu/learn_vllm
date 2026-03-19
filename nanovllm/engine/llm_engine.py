import atexit
from dataclasses import fields
from time import perf_counter, sleep
from tqdm.auto import tqdm
from transformers import AutoTokenizer
import torch.multiprocessing as mp

from nanovllm.config import Config
from nanovllm.sampling_params import SamplingParams
from nanovllm.engine.sequence import Sequence
from nanovllm.engine.scheduler import Scheduler
from nanovllm.engine.model_runner import ModelRunner


class LLMEngine:

    def __init__(self, model, **kwargs):
        config_fields = {field.name for field in fields(Config)}
        config_kwargs = {k: v for k, v in kwargs.items() if k in config_fields}
        config = Config(model, **config_kwargs)
        self.ps = []
        self.events = []
        ctx = mp.get_context("spawn")
        for i in range(1, config.tensor_parallel_size):
            event = ctx.Event()
            process = ctx.Process(target=ModelRunner, args=(config, i, event))
            process.start()
            self.ps.append(process)
            self.events.append(event)
        self.model_runner = ModelRunner(config, 0, self.events)
        self.tokenizer = AutoTokenizer.from_pretrained(config.model, use_fast=True)
        config.eos = self.tokenizer.eos_token_id
        self.scheduler = Scheduler(config)
        self.step_stats: list[dict] = []
        self.request_metrics: list[dict] = []
        self.last_metrics_summary: dict = {}
        self.requests: dict[int, Sequence] = {}
        atexit.register(self.exit)

    def exit(self):
        if not hasattr(self, "model_runner"):
            return
        self.model_runner.call("exit")
        del self.model_runner
        for p in self.ps:
            p.join()

    def add_request(self, prompt: str | list[int], sampling_params: SamplingParams):
        if isinstance(prompt, str):
            prompt = self.tokenizer.encode(prompt)
        seq = Sequence(prompt, sampling_params)
        seq.arrival_time = perf_counter()
        self.requests[seq.seq_id] = seq
        self.scheduler.add(seq)
        return seq.seq_id

    #step-level iteration，调用schedule
    def step(self):
        schedule_output = self.scheduler.schedule()
        outputs = []

        if schedule_output.decode and schedule_output.prefill:
            decode_token_ids, prefill_token_ids = self.model_runner.call("run_mixed", schedule_output.decode, schedule_output.prefill)
            self.scheduler.postprocess(schedule_output.decode, decode_token_ids)
            self.scheduler.postprocess_prefill(schedule_output.prefill, prefill_token_ids)
        else:
            if schedule_output.decode:
                decode_items = [(seq, 1) for seq in schedule_output.decode]
                decode_token_ids = self.model_runner.call("run", decode_items, False)
                self.scheduler.postprocess(schedule_output.decode, decode_token_ids)

            if schedule_output.prefill:
                prefill_token_ids = self.model_runner.call("run", schedule_output.prefill, True)
                self.scheduler.postprocess_prefill(schedule_output.prefill, prefill_token_ids)

        outputs.extend(
            (seq.seq_id, seq.completion_token_ids)
            for seq in schedule_output.decode
            if seq.is_finished
        )
        outputs.extend(
            (seq.seq_id, seq.completion_token_ids)
            for seq, _ in schedule_output.prefill
            if seq.is_finished
        )

        return outputs, schedule_output.num_tokens

    def get_metrics_summary(self) -> dict:
        return self.last_metrics_summary

    def get_step_stats(self) -> list[dict]:
        return self.step_stats

    def get_request_metrics(self) -> list[dict]:
        return self.request_metrics

    def is_finished(self):
        return self.scheduler.is_finished()

    @staticmethod
    def _percentile(values: list[float], q: float) -> float:
        if not values:
            return 0.0
        values = sorted(values)
        idx = min(len(values) - 1, max(0, int((len(values) - 1) * q)))
        return values[idx]

    def _reset_metrics(self):
        self.step_stats = []
        self.request_metrics = []
        self.last_metrics_summary = {}
        self.requests = {}

    def _update_request_timestamps(self, step_end: float):
        for seq in self.requests.values():
            if seq.num_completion_tokens > 0 and seq.first_token_time is None:
                seq.first_token_time = step_end
            if seq.is_finished and seq.finish_time is None:
                seq.finish_time = step_end

    def _record_step_stats(self, output, num_tokens: int, elapsed: float):
        schedule_stats = dict(self.scheduler.last_schedule_stats)
        self.step_stats.append({
            "step_idx": len(self.step_stats),
            "elapsed_s": elapsed,
            "num_tokens": num_tokens,
            "num_finished": len(output),
            **schedule_stats,
        })

    def _finalize_metrics(self, num_requests: int):
        self.request_metrics = []
        for seq in sorted(self.requests.values(), key=lambda x: x.seq_id):
            ttft = seq.first_token_time - seq.arrival_time if seq.first_token_time is not None else None
            e2e = seq.finish_time - seq.arrival_time if seq.finish_time is not None else None
            self.request_metrics.append({
                "seq_id": seq.seq_id,
                "prompt_tokens": seq.num_prompt_tokens,
                "completion_tokens": seq.num_completion_tokens,
                "ttft_s": ttft,
                "e2e_latency_s": e2e,
                "finished": seq.is_finished,
            })
        total_elapsed = sum(step["elapsed_s"] for step in self.step_stats)
        total_prefill_tokens = sum(step.get("num_prefill_tokens", 0) for step in self.step_stats)
        total_decode_tokens = sum(step.get("num_decode_tokens", 0) for step in self.step_stats)
        ttfts = [m["ttft_s"] for m in self.request_metrics if m["ttft_s"] is not None]
        e2e_latencies = [m["e2e_latency_s"] for m in self.request_metrics if m["e2e_latency_s"] is not None]
        self.last_metrics_summary = {
            "num_requests": num_requests,
            "num_steps": len(self.step_stats),
            "total_elapsed_s": total_elapsed,
            "prefill_tokens": total_prefill_tokens,
            "decode_tokens": total_decode_tokens,
            "avg_prefill_toks_per_s": total_prefill_tokens / total_elapsed if total_elapsed else 0.0,
            "avg_decode_toks_per_s": total_decode_tokens / total_elapsed if total_elapsed else 0.0,
            "ttft_p50_s": self._percentile(ttfts, 0.50),
            "ttft_p95_s": self._percentile(ttfts, 0.95),
            "e2e_p50_s": self._percentile(e2e_latencies, 0.50),
            "e2e_p95_s": self._percentile(e2e_latencies, 0.95),
            **self.scheduler.get_stats(),
        }

    def generate(
        self,
        prompts: list[str] | list[list[int]],
        sampling_params: SamplingParams | list[SamplingParams],
        use_tqdm: bool = True,
    ) -> list[str]:
        if use_tqdm:
            pbar = tqdm(total=len(prompts), desc="Generating", dynamic_ncols=True)
        if not isinstance(sampling_params, list):
            sampling_params = [sampling_params] * len(prompts)
        self._reset_metrics()
        for prompt, sp in zip(prompts, sampling_params):
            self.add_request(prompt, sp)
        outputs = {}
        prefill_throughput = decode_throughput = 0.
        while not self.is_finished():
            t = perf_counter()
            output, num_tokens = self.step()
            step_end = perf_counter()
            elapsed = step_end - t
            self._update_request_timestamps(step_end)
            self._record_step_stats(output, num_tokens, elapsed)
            if use_tqdm:
                schedule_stats = self.scheduler.last_schedule_stats
                if schedule_stats.get("num_prefill_tokens", 0) > 0:
                    prefill_throughput = schedule_stats["num_prefill_tokens"] / elapsed
                if schedule_stats.get("num_decode_tokens", 0) > 0:
                    decode_throughput = schedule_stats["num_decode_tokens"] / elapsed
                pbar.set_postfix({
                    "Prefill": f"{int(prefill_throughput)}tok/s",
                    "Decode": f"{int(decode_throughput)}tok/s",
                })
            for seq_id, token_ids in output:
                outputs[seq_id] = token_ids
                if use_tqdm:
                    pbar.update(1)
        outputs = [outputs[seq_id] for seq_id in sorted(outputs.keys())]
        outputs = [{"text": self.tokenizer.decode(token_ids), "token_ids": token_ids} for token_ids in outputs]
        self._finalize_metrics(len(prompts))
        self.requests = {}
        if use_tqdm:
            pbar.close()
        return outputs

    def generate_with_arrivals(
        self,
        prompts: list[str] | list[list[int]],
        sampling_params: SamplingParams | list[SamplingParams],
        arrival_offsets_ms: list[float],
        use_tqdm: bool = True,
    ) -> list[str]:
        assert len(prompts) == len(arrival_offsets_ms)
        if not isinstance(sampling_params, list):
            sampling_params = [sampling_params] * len(prompts)
        pending = list(zip(arrival_offsets_ms, prompts, sampling_params))
        pending.sort(key=lambda x: x[0])
        request_order = []
        outputs = {}
        prefill_throughput = decode_throughput = 0.0
        self._reset_metrics()
        start = perf_counter()
        if use_tqdm:
            pbar = tqdm(total=len(prompts), desc="Generating", dynamic_ncols=True)
        while pending or not self.is_finished():
            now_ms = (perf_counter() - start) * 1000.0
            while pending and pending[0][0] <= now_ms:
                _, prompt, sp = pending.pop(0)
                request_order.append(self.add_request(prompt, sp))
            if self.is_finished():
                if pending:
                    sleep(max(0.0, (pending[0][0] - now_ms) / 1000.0))
                continue
            t = perf_counter()
            output, num_tokens = self.step()
            step_end = perf_counter()
            elapsed = step_end - t
            self._update_request_timestamps(step_end)
            self._record_step_stats(output, num_tokens, elapsed)
            if use_tqdm:
                schedule_stats = self.scheduler.last_schedule_stats
                if schedule_stats.get("num_prefill_tokens", 0) > 0:
                    prefill_throughput = schedule_stats["num_prefill_tokens"] / elapsed
                if schedule_stats.get("num_decode_tokens", 0) > 0:
                    decode_throughput = schedule_stats["num_decode_tokens"] / elapsed
                pbar.set_postfix({
                    "Prefill": f"{int(prefill_throughput)}tok/s",
                    "Decode": f"{int(decode_throughput)}tok/s",
                })
            for seq_id, token_ids in output:
                outputs[seq_id] = token_ids
                if use_tqdm:
                    pbar.update(1)
        self._finalize_metrics(len(prompts))
        outputs = [outputs[seq_id] for seq_id in request_order]
        outputs = [{"text": self.tokenizer.decode(token_ids), "token_ids": token_ids} for token_ids in outputs]
        self.requests = {}
        if use_tqdm:
            pbar.close()
        return outputs
