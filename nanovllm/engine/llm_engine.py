import atexit
from dataclasses import fields
from time import perf_counter, sleep
from tqdm.auto import tqdm
from transformers import AutoTokenizer
import torch.multiprocessing as mp

from nanovllm.config import Config
from nanovllm.sampling_params import SamplingParams
from nanovllm.engine.sequence import Sequence, SequenceStatus
from nanovllm.engine.scheduler import Scheduler
from nanovllm.engine.model_runner import ModelRunner


class LLMEngine:

    def __init__(self, model, **kwargs):
        config_fields = {field.name for field in fields(Config)}
        config_kwargs = {k: v for k, v in kwargs.items() if k in config_fields}
        config = Config(model, **config_kwargs)
        Sequence.block_size = config.kvcache_block_size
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
        self.enable_speculative = config.enable_speculative and config.tensor_parallel_size == 1
        self.speculative_k = config.speculative_k
        self.speculative_disable_after = config.speculative_disable_after
        self.speculative_min_acceptance = config.speculative_min_acceptance
        self.speculative_acceptance_alpha = config.speculative_acceptance_alpha
        if self.enable_speculative:
            draft_tokenizer = AutoTokenizer.from_pretrained(config.draft_model, use_fast=True)
            assert draft_tokenizer.get_vocab() == self.tokenizer.get_vocab()
        config.eos = self.tokenizer.eos_token_id
        self.scheduler = Scheduler(config)
        self.step_stats: list[dict] = []
        self.request_metrics: list[dict] = []
        self.last_metrics_summary: dict = {}
        self.requests: dict[int, Sequence] = {}
        self.speculative_metrics: dict = {}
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
        spec_stats = {
            "speculative_used": False,
            "speculative_proposed_tokens": 0,
            "speculative_accepted_tokens": 0,
            "speculative_committed_tokens": 0,
        }

        if schedule_output.decode and schedule_output.prefill:
            decode_token_ids, prefill_token_ids = self.model_runner.call(
                "run_mixed",
                schedule_output.decode,
                schedule_output.prefill,
            )
            self.scheduler.postprocess(schedule_output.decode, decode_token_ids)
            self.scheduler.postprocess_prefill(schedule_output.prefill, prefill_token_ids)
        else:
            if schedule_output.decode:
                if self._should_run_speculative(schedule_output):
                    spec_stats = self._run_speculative_decode_batch(schedule_output.decode)
                else:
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

        return outputs, spec_stats["speculative_committed_tokens"] or schedule_output.num_tokens, spec_stats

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
        self.speculative_metrics = {
            "speculative_steps": 0,
            "speculative_num_drafts": 0,
            "speculative_num_draft_tokens": 0,
            "speculative_num_accepted_tokens": 0,
            "speculative_num_accepted_tokens_per_pos": [0] * self.speculative_k,
            "speculative_committed_tokens": 0,
            "speculative_disabled_requests": 0,
        }

    def _update_request_timestamps(self, step_end: float):
        for seq in self.requests.values():
            if seq.num_completion_tokens > 0 and seq.first_token_time is None:
                seq.first_token_time = step_end
            if seq.is_finished and seq.finish_time is None:
                seq.finish_time = step_end

    def _record_step_stats(self, output, num_tokens: int, elapsed: float, spec_stats: dict):
        schedule_stats = dict(self.scheduler.last_schedule_stats)
        if spec_stats.get("speculative_used"):
            schedule_stats["num_decode_tokens"] = spec_stats["speculative_committed_tokens"]
            schedule_stats["scheduled_tokens"] = schedule_stats.get("num_prefill_tokens", 0) + spec_stats["speculative_committed_tokens"]
            self.speculative_metrics["speculative_steps"] += 1
            self.speculative_metrics["speculative_num_drafts"] += spec_stats["speculative_num_drafts"]
            self.speculative_metrics["speculative_num_draft_tokens"] += spec_stats["speculative_num_draft_tokens"]
            self.speculative_metrics["speculative_num_accepted_tokens"] += spec_stats["speculative_num_accepted_tokens"]
            for i, count in enumerate(spec_stats["speculative_num_accepted_tokens_per_pos"]):
                self.speculative_metrics["speculative_num_accepted_tokens_per_pos"][i] += count
            self.speculative_metrics["speculative_committed_tokens"] += spec_stats["speculative_committed_tokens"]
        self.step_stats.append({
            "step_idx": len(self.step_stats),
            "elapsed_s": elapsed,
            "num_tokens": num_tokens,
            "num_finished": len(output),
            **schedule_stats,
            **spec_stats,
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
        num_drafts = self.speculative_metrics["speculative_num_drafts"]
        num_draft_tokens = self.speculative_metrics["speculative_num_draft_tokens"]
        num_accepted_tokens = self.speculative_metrics["speculative_num_accepted_tokens"]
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
            "speculative_steps": self.speculative_metrics["speculative_steps"],
            "speculative_num_drafts": num_drafts,
            "speculative_num_draft_tokens": num_draft_tokens,
            "speculative_num_accepted_tokens": num_accepted_tokens,
            "speculative_num_accepted_tokens_per_pos": list(self.speculative_metrics["speculative_num_accepted_tokens_per_pos"]),
            "speculative_committed_tokens": self.speculative_metrics["speculative_committed_tokens"],
            "speculative_disabled_requests": self.speculative_metrics["speculative_disabled_requests"],
            "speculative_proposed_tokens": num_draft_tokens,
            "speculative_accepted_tokens": num_accepted_tokens,
            "speculative_acceptance_rate": (
                num_accepted_tokens / num_draft_tokens
                if num_draft_tokens else 0.0
            ),
            "speculative_avg_accepted_tokens": (
                num_accepted_tokens / num_drafts
                if num_drafts else 0.0
            ),
            "speculative_mean_acceptance_length": (
                1.0 + num_accepted_tokens / num_drafts
                if num_drafts else 0.0
            ),
            **self.scheduler.get_stats(),
        }

    def _required_num_blocks(self, num_tokens: int) -> int:
        block_size = self.scheduler.block_manager.block_size
        return (num_tokens + block_size - 1) // block_size

    def _should_run_speculative(self, schedule_output) -> bool:
        return (
            self.enable_speculative
            and not schedule_output.prefill
            and any(not seq.speculative_disabled for seq in schedule_output.decode)
        )

    def _update_speculative_gate(self, seq: Sequence, accepted_len: int):
        if not self.enable_speculative or seq.speculative_disabled:
            return
        seq.speculative_num_drafts += 1
        seq.speculative_num_accepted_tokens += accepted_len
        observed_acceptance = accepted_len / max(self.speculative_k, 1)
        seq.speculative_acceptance_ema = (
            self.speculative_acceptance_alpha * observed_acceptance
            + (1.0 - self.speculative_acceptance_alpha) * seq.speculative_acceptance_ema
        )
        cumulative_acceptance = seq.speculative_num_accepted_tokens / seq.speculative_num_drafts
        if (
            self.speculative_disable_after > 0
            and seq.speculative_num_drafts >= self.speculative_disable_after
            and cumulative_acceptance < self.speculative_min_acceptance
        ):
            seq.speculative_disabled = True
            self.model_runner.invalidate_draft_state(seq.seq_id)
            self.speculative_metrics["speculative_disabled_requests"] += 1

    def _run_speculative_decode_batch(self, seqs: list[Sequence]) -> dict:
        spec_stats = {
            "speculative_used": False,
            "speculative_num_drafts": 0,
            "speculative_num_draft_tokens": 0,
            "speculative_num_accepted_tokens": 0,
            "speculative_num_accepted_tokens_per_pos": [0] * self.speculative_k,
            "speculative_committed_tokens": 0,
        }
        free_block_ids = list(self.scheduler.block_manager.free_block_ids)
        next_free_idx = 0
        speculative_seqs = []
        borrowed_block_ids_batch = []
        fallback_seqs = []

        for seq in seqs:
            if seq.speculative_disabled:
                fallback_seqs.append(seq)
                continue
            required_blocks = self._required_num_blocks(len(seq) + self.speculative_k + 1)
            needed_blocks = max(0, required_blocks - len(seq.block_table))
            if next_free_idx + needed_blocks > len(free_block_ids):
                fallback_seqs.append(seq)
            else:
                borrowed_block_ids = free_block_ids[next_free_idx: next_free_idx + needed_blocks]
                next_free_idx += needed_blocks
                speculative_seqs.append(seq)
                borrowed_block_ids_batch.append(borrowed_block_ids)

        if fallback_seqs:
            decode_items = [(seq, 1) for seq in fallback_seqs]
            decode_token_ids = self.model_runner.call("run", decode_items, False)
            self.scheduler.postprocess(fallback_seqs, decode_token_ids)

        if not speculative_seqs:
            return spec_stats

        results = self.model_runner.call("run_speculative_batch", speculative_seqs, borrowed_block_ids_batch)
        for seq, borrowed_block_ids, result in zip(speculative_seqs, borrowed_block_ids_batch, results):
            committed_token_ids, accepted_len, proposed_len = result
            committed_token_ids, accepted_len, proposed_len, used_speculative = self._apply_speculative_decode(
                seq,
                borrowed_block_ids,
                committed_token_ids,
                accepted_len,
                proposed_len,
            )
            self._update_speculative_gate(seq, accepted_len)
            spec_stats["speculative_used"] = spec_stats["speculative_used"] or used_speculative
            spec_stats["speculative_num_drafts"] += 1
            spec_stats["speculative_num_draft_tokens"] += proposed_len
            spec_stats["speculative_num_accepted_tokens"] += accepted_len
            for pos in range(min(accepted_len, self.speculative_k)):
                spec_stats["speculative_num_accepted_tokens_per_pos"][pos] += 1
            spec_stats["speculative_committed_tokens"] += len(committed_token_ids)
        return spec_stats

    def _borrow_speculative_block_ids(self, seq: Sequence, proposed_len: int) -> list[int] | None:
        required_blocks = self._required_num_blocks(len(seq) + proposed_len)
        needed_blocks = max(0, required_blocks - len(seq.block_table))
        free_block_ids = list(self.scheduler.block_manager.free_block_ids)
        if len(free_block_ids) < needed_blocks:
            return None
        return free_block_ids[:needed_blocks]

    def _materialize_speculative_blocks(self, seq: Sequence, original_block_count: int, borrowed_block_ids: list[int]):
        required_blocks = self._required_num_blocks(len(seq))
        used_blocks = max(0, required_blocks - original_block_count)
        for block_id in borrowed_block_ids[:used_blocks]:
            self.scheduler.block_manager._allocate_block(block_id)
            seq.block_table.append(block_id)

    def _run_speculative_decode(self, seq: Sequence):
        borrowed_block_ids = self._borrow_speculative_block_ids(seq, self.speculative_k + 1)
        if borrowed_block_ids is None:
            decode_items = [(seq, 1)]
            decode_token_ids = self.model_runner.call("run", decode_items, False)
            self.scheduler.postprocess([seq], decode_token_ids)
            return decode_token_ids, 0, 0, False

        committed_token_ids, accepted_len, proposed_len = self.model_runner.call("run_speculative", seq, borrowed_block_ids)
        return self._apply_speculative_decode(
            seq,
            borrowed_block_ids,
            committed_token_ids,
            accepted_len,
            proposed_len,
        )

    def _apply_speculative_decode(
        self,
        seq: Sequence,
        borrowed_block_ids: list[int],
        committed_token_ids: list[int],
        accepted_len: int,
        proposed_len: int,
    ):
        original_block_count = len(seq.block_table)
        appended = 0
        for token_id in committed_token_ids:
            seq.append_token(token_id)
            appended += 1
            if (not seq.ignore_eos and token_id == self.scheduler.eos) or seq.num_completion_tokens == seq.max_tokens:
                break
        self._materialize_speculative_blocks(seq, original_block_count, borrowed_block_ids)
        self.scheduler.block_manager.allocate(seq, appended)
        seq.num_computed_tokens += appended

        if appended < len(committed_token_ids):
            self.model_runner.invalidate_draft_state(seq.seq_id)

        if appended > 0:
            last_token_id = seq.last_token
            if (not seq.ignore_eos and last_token_id == self.scheduler.eos) or seq.num_completion_tokens == seq.max_tokens:
                seq.status = SequenceStatus.FINISHED
                self.scheduler.block_manager.deallocate(seq)
                self.scheduler.running.remove(seq)
                self.model_runner.invalidate_draft_state(seq.seq_id)
            else:
                seq.status = SequenceStatus.RUNNING
        elif seq.is_finished:
            self.model_runner.invalidate_draft_state(seq.seq_id)

        return committed_token_ids[:appended], accepted_len, proposed_len, True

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
            output, num_tokens, spec_stats = self.step()
            step_end = perf_counter()
            elapsed = step_end - t
            self._update_request_timestamps(step_end)
            self._record_step_stats(output, num_tokens, elapsed, spec_stats)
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
            output, num_tokens, spec_stats = self.step()
            step_end = perf_counter()
            elapsed = step_end - t
            self._update_request_timestamps(step_end)
            self._record_step_stats(output, num_tokens, elapsed, spec_stats)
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
