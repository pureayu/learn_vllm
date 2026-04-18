from collections import deque
from dataclasses import dataclass, field

from nanovllm.config import Config
from nanovllm.engine.sequence import Sequence, SequenceStatus
from nanovllm.engine.block_manager import BlockManager


@dataclass
class SchedulerOutput:
    decode: list[Sequence] = field(default_factory=list)
    prefill: list[tuple[Sequence, int]] = field(default_factory=list)

    @property
    def num_seqs(self):
        return len(self.decode) + len(self.prefill)

    @property
    def num_tokens(self):
        return len(self.decode) + sum(chunk_len for _, chunk_len in self.prefill)

    @property
    def is_empty(self):
        return not self.decode and not self.prefill


class Scheduler:

    def __init__(self, config: Config):
        self.max_num_seqs = config.max_num_seqs
        self.max_num_batched_tokens = config.max_num_batched_tokens
        self.long_prefill_token_threshold = config.long_prefill_token_threshold
        self.eos = config.eos
        self.block_manager = BlockManager(config.num_kvcache_blocks, config.kvcache_block_size)
        self.waiting: deque[Sequence] = deque()
        self.running: deque[Sequence] = deque()
        self.num_preemptions = 0
        self.last_schedule_stats: dict = {}

    def _get_num_new_tokens(self, seq: Sequence, token_budget: int) -> int:
        num_new_tokens = min(seq.num_schedulable_tokens, token_budget)
        if not seq.is_prefill_phase:
            return num_new_tokens
        # 这条请求在当前这一轮调度里，准备新推进多少个 token 去执行。
        num_new_tokens = min(num_new_tokens, self.long_prefill_token_threshold)
        block_size = self.block_manager.block_size
        last_cache_position = seq.num_prompt_tokens - seq.num_prompt_tokens % block_size
        num_computed_tokens_after_sched = seq.num_computed_tokens + num_new_tokens
        # 当前的chunk size是self.long_prefill_token_threshold，即768
        if num_new_tokens < block_size:
            return num_new_tokens
        if num_computed_tokens_after_sched < last_cache_position:
            aligned_tokens = num_new_tokens // block_size * block_size
            return max(block_size, aligned_tokens)
        if seq.num_computed_tokens < last_cache_position < num_computed_tokens_after_sched:
            return last_cache_position - seq.num_computed_tokens
        return num_new_tokens

    def is_finished(self):
        return not self.waiting and not self.running

    def add(self, seq: Sequence):
        self.waiting.append(seq)

    def schedule(self) -> SchedulerOutput:
        output = SchedulerOutput()
        num_seqs = 0
        num_batched_tokens = 0
        preemptions = 0

        # decode first
        while self.running and num_seqs < self.max_num_seqs and num_batched_tokens < self.max_num_batched_tokens:
            seq = self.running.popleft()
            num_new_tokens = self._get_num_new_tokens(seq, self.max_num_batched_tokens - num_batched_tokens)
            if num_new_tokens <= 0:
                continue
            while not self.block_manager.can_append(seq):
                if self.running:
                    self.preempt(self.running.pop())
                    preemptions += 1
                else:
                    self.preempt(seq)
                    preemptions += 1
                    break
            else:
                num_seqs += 1
                num_batched_tokens += num_new_tokens
                self.block_manager.may_append(seq)
                output.decode.append(seq)

        self.running.extendleft(reversed(output.decode))

        # use remaining token budget for prefill chunks
        while self.waiting and num_seqs < self.max_num_seqs and num_batched_tokens < self.max_num_batched_tokens:
            seq = self.waiting[0]
            chunk_len = self._get_num_new_tokens(seq, self.max_num_batched_tokens - num_batched_tokens)
            if chunk_len <= 0 or not seq.is_prefill_phase or not self.block_manager.can_allocate(seq, chunk_len):
                break

            num_seqs += 1
            self.block_manager.allocate(seq, chunk_len)
            num_batched_tokens += chunk_len
            self.waiting.popleft()

            output.prefill.append((seq, chunk_len))

        assert not output.is_empty
        self.last_schedule_stats = {
            "num_decode": len(output.decode),
            "num_prefill": len(output.prefill),
            "num_decode_tokens": len(output.decode),
            "num_prefill_tokens": sum(chunk_len for _, chunk_len in output.prefill),
            "num_seqs": output.num_seqs,
            "scheduled_tokens": num_batched_tokens,
            "waiting": len(self.waiting),
            "running": len(self.running),
            "preemptions": preemptions,
            **self.block_manager.get_stats(),
        }
        return output

    # 增加了对prefill的后处理，判断是否prefill结束，如果结束则转为running队列中
    def postprocess_prefill(self, scheduled_items: list[tuple[Sequence, int]], token_ids: list[int]):
        for (seq, chunk_len), token_id in zip(scheduled_items, token_ids):
            seq.num_computed_tokens += chunk_len
            if seq.is_prefill_finished:
                seq.append_token(token_id)
                seq.num_computed_tokens += 1
                if (not seq.ignore_eos and token_id == self.eos) or seq.num_completion_tokens == seq.max_tokens:
                    seq.status = SequenceStatus.FINISHED
                    self.block_manager.deallocate(seq)
                else:
                    seq.status = SequenceStatus.RUNNING
                    self.running.append(seq)
            else:
                seq.status = SequenceStatus.WAITING
                self.waiting.append(seq)

    def preempt(self, seq: Sequence):
        seq.status = SequenceStatus.WAITING
        self.block_manager.deallocate(seq)
        self.waiting.appendleft(seq)
        self.num_preemptions += 1

    def postprocess(self, seqs: list[Sequence], token_ids: list[int]) -> list[bool]:
        for seq, token_id in zip(seqs, token_ids):
            seq.append_token(token_id)
            seq.num_computed_tokens += 1
            if (not seq.ignore_eos and token_id == self.eos) or seq.num_completion_tokens == seq.max_tokens:
                seq.status = SequenceStatus.FINISHED
                self.block_manager.deallocate(seq)
                self.running.remove(seq)

    def get_stats(self) -> dict:
        return {
            "waiting": len(self.waiting),
            "running": len(self.running),
            "preemptions": self.num_preemptions,
            **self.block_manager.get_stats(),
        }
