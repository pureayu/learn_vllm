import pickle
import torch
import torch.distributed as dist
import torch.nn.functional as F
from multiprocessing.synchronize import Event
from multiprocessing.shared_memory import SharedMemory
from transformers import AutoConfig

from nanovllm.config import Config
from nanovllm.engine.sequence import Sequence
from nanovllm.models.qwen3 import Qwen3ForCausalLM
from nanovllm.layers.sampler import Sampler
from nanovllm.utils.context import set_context, get_context, reset_context
from nanovllm.utils.loader import load_model


class ModelRunner:

    def __init__(self, config: Config, rank: int, event: Event | list[Event]):
        self.config = config
        Sequence.block_size = config.kvcache_block_size
        hf_config = config.hf_config
        model_dtype = self.get_model_dtype()
        self.block_size = config.kvcache_block_size
        self.enforce_eager = config.enforce_eager
        self.world_size = config.tensor_parallel_size
        self.rank = rank
        self.event = event
        self.enable_speculative = config.enable_speculative and self.world_size == 1
        self.speculative_k = config.speculative_k
        self.draft_model = None
        self.draft_hf_config = None
        self.max_draft_batch_size = max(1, min(config.max_num_seqs, 8))
        self.draft_blocks_per_seq = 0
        self.draft_seqs: dict[int, Sequence] = {}
        self.draft_seq_slots: dict[int, int] = {}
        self.free_draft_slots: list[int] = list(range(self.max_draft_batch_size))

        dist.init_process_group("nccl", "tcp://localhost:2333", world_size=self.world_size, rank=rank)
        torch.cuda.set_device(rank)
        default_dtype = torch.get_default_dtype()
        torch.set_default_dtype(model_dtype)
        torch.set_default_device("cuda")
        self.model = Qwen3ForCausalLM(hf_config)
        load_model(self.model, config.model)
        if self.enable_speculative:
            self.draft_hf_config = AutoConfig.from_pretrained(config.draft_model)
            assert self.draft_hf_config.vocab_size == hf_config.vocab_size
            self.draft_model = Qwen3ForCausalLM(self.draft_hf_config)
            load_model(self.draft_model, config.draft_model)
        self.sampler = Sampler()
        self.warmup_model(self.model)
        self.allocate_kv_cache()
        if not self.enforce_eager:
            self.capture_cudagraph()
        torch.set_default_device("cpu")
        torch.set_default_dtype(default_dtype)

        if self.world_size > 1:
            if rank == 0:
                self.shm = SharedMemory(name="nanovllm", create=True, size=2**20)
                dist.barrier()
            else:
                dist.barrier()
                self.shm = SharedMemory(name="nanovllm")
                self.loop()

    def exit(self):
        if self.world_size > 1:
            self.shm.close()
            dist.barrier()
            if self.rank == 0:
                self.shm.unlink()
        if not self.enforce_eager:
            del self.graphs, self.graph_pool
        torch.cuda.synchronize()
        dist.destroy_process_group()

    def loop(self):
        while True:
            method_name, args = self.read_shm()
            self.call(method_name, *args)
            if method_name == "exit":
                break

    def read_shm(self):
        assert self.world_size > 1 and self.rank > 0
        self.event.wait()
        n = int.from_bytes(self.shm.buf[0:4], "little")
        method_name, *args = pickle.loads(self.shm.buf[4:n+4])
        self.event.clear()
        return method_name, args

    def write_shm(self, method_name, *args):
        assert self.world_size > 1 and self.rank == 0
        data = pickle.dumps([method_name, *args])
        n = len(data)
        self.shm.buf[0:4] = n.to_bytes(4, "little")
        self.shm.buf[4:n+4] = data
        for event in self.event:
            event.set()

    def call(self, method_name, *args):
        if self.world_size > 1 and self.rank == 0:
            self.write_shm(method_name, *args)
        method = getattr(self, method_name, None)
        return method(*args)

    def warmup_model(self, model):
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        max_num_batched_tokens, max_model_len = self.config.max_num_batched_tokens, self.config.max_model_len
        num_seqs = min(max_num_batched_tokens // max_model_len, self.config.max_num_seqs)
        seqs = [Sequence([0] * max_model_len) for _ in range(num_seqs)]
        input_ids, positions = self.prepare_prefill([(seq, len(seq)) for seq in seqs])
        self.run_model_for(model, input_ids, positions, True)
        reset_context()
        torch.cuda.empty_cache()

    def _allocate_kv_cache_for(self, model, hf_config, num_blocks: int):
        model_dtype = self.get_model_dtype()
        num_kv_heads = hf_config.num_key_value_heads // self.world_size
        head_dim = getattr(hf_config, "head_dim", hf_config.hidden_size // hf_config.num_attention_heads)
        assert num_blocks > 0
        kv_cache = torch.empty(2, hf_config.num_hidden_layers, num_blocks, self.block_size, num_kv_heads, head_dim)
        layer_id = 0
        for module in model.modules():
            if hasattr(module, "k_cache") and hasattr(module, "v_cache"):
                module.k_cache = kv_cache[0, layer_id]
                module.v_cache = kv_cache[1, layer_id]
                layer_id += 1
        return kv_cache

    def allocate_kv_cache(self):
        config = self.config
        hf_config = config.hf_config
        model_dtype = self.get_model_dtype()
        num_kv_heads = hf_config.num_key_value_heads // self.world_size
        head_dim = getattr(hf_config, "head_dim", hf_config.hidden_size // hf_config.num_attention_heads)
        target_block_bytes = 2 * hf_config.num_hidden_layers * self.block_size * num_kv_heads * head_dim * model_dtype.itemsize

        draft_reserved_bytes = 0
        self.draft_num_kvcache_blocks = 0
        if self.enable_speculative:
            draft_num_kv_heads = self.draft_hf_config.num_key_value_heads
            draft_head_dim = getattr(self.draft_hf_config, "head_dim", self.draft_hf_config.hidden_size // self.draft_hf_config.num_attention_heads)
            self.draft_blocks_per_seq = (config.max_model_len + self.speculative_k + 1 + self.block_size - 1) // self.block_size
            self.draft_num_kvcache_blocks = self.draft_blocks_per_seq * self.max_draft_batch_size
            draft_reserved_bytes = 2 * self.draft_hf_config.num_hidden_layers * self.draft_num_kvcache_blocks * self.block_size * draft_num_kv_heads * draft_head_dim * model_dtype.itemsize

        free, total = torch.cuda.mem_get_info()
        used = total - free
        peak = torch.cuda.memory_stats()["allocated_bytes.all.peak"]
        current = torch.cuda.memory_stats()["allocated_bytes.all.current"]
        available = int(total * config.gpu_memory_utilization - used - peak + current - draft_reserved_bytes)
        config.num_kvcache_blocks = available // target_block_bytes
        assert config.num_kvcache_blocks > 0
        self.kv_cache = self._allocate_kv_cache_for(self.model, hf_config, config.num_kvcache_blocks)
        if self.enable_speculative:
            self.draft_kv_cache = self._allocate_kv_cache_for(self.draft_model, self.draft_hf_config, self.draft_num_kvcache_blocks)

    def get_model_dtype(self):
        hf_config = self.config.hf_config
        if hasattr(hf_config, "dtype"):
            return hf_config.dtype
        return hf_config.torch_dtype

    def prepare_block_tables(self, seqs: list[Sequence]):
        #获取最长的那个table，将所有seq统一成一样的tensor，短的加padding
        max_len = max(len(seq.block_table) for seq in seqs)
        block_tables = [seq.block_table + [-1] * (max_len - len(seq.block_table)) for seq in seqs]
        block_tables = torch.tensor(block_tables, dtype=torch.int32, pin_memory=True).cuda(non_blocking=True)
        return block_tables

    def _prepare_block_tables_from_lists(self, block_tables: list[list[int]]):
        max_len = max(len(block_table) for block_table in block_tables)
        padded = [block_table + [-1] * (max_len - len(block_table)) for block_table in block_tables]
        return torch.tensor(padded, dtype=torch.int32, pin_memory=True).cuda(non_blocking=True)

    def prepare_prefill(self, scheduled_items: list[tuple[Sequence, int]]):
        seqs = [seq for seq, _ in scheduled_items]
        input_ids = []
        positions = []
        cu_seqlens_q = [0]
        cu_seqlens_k = [0]
        max_seqlen_q = 0
        max_seqlen_k = 0
        slot_mapping = []
        block_tables = None
        for seq, chunk_len in scheduled_items:
            start = seq.num_computed_tokens
            end = start + chunk_len
            input_ids.extend(seq[start:end])
            positions.extend(range(start, end))
            seqlen_q = chunk_len
            seqlen_k = end
            cu_seqlens_q.append(cu_seqlens_q[-1] + seqlen_q)
            cu_seqlens_k.append(cu_seqlens_k[-1] + seqlen_k)
            max_seqlen_q = max(seqlen_q, max_seqlen_q)
            max_seqlen_k = max(seqlen_k, max_seqlen_k)
            if not seq.block_table:    # warmup
                continue
            for token_pos in range(start, end):
                block_idx = token_pos // self.block_size
                offset = token_pos % self.block_size
                slot_mapping.append(seq.block_table[block_idx] * self.block_size + offset)
        if cu_seqlens_k[-1] > cu_seqlens_q[-1]:    # prefix cache
            block_tables = self.prepare_block_tables(seqs)
        input_ids = torch.tensor(input_ids, dtype=torch.int64, pin_memory=True).cuda(non_blocking=True)
        positions = torch.tensor(positions, dtype=torch.int64, pin_memory=True).cuda(non_blocking=True)
        cu_seqlens_q = torch.tensor(cu_seqlens_q, dtype=torch.int32, pin_memory=True).cuda(non_blocking=True)
        cu_seqlens_k = torch.tensor(cu_seqlens_k, dtype=torch.int32, pin_memory=True).cuda(non_blocking=True)
        slot_mapping = torch.tensor(slot_mapping, dtype=torch.int32, pin_memory=True).cuda(non_blocking=True)
        set_context(True, cu_seqlens_q, cu_seqlens_k, max_seqlen_q, max_seqlen_k, slot_mapping, None, block_tables)
        return input_ids, positions

    def prepare_mixed(self, decode_seqs: list[Sequence], prefill_items: list[tuple[Sequence, int]]):
        seqs = decode_seqs + [seq for seq, _ in prefill_items]
        input_ids = []
        positions = []
        cu_seqlens_q = [0]
        cu_seqlens_k = [0]
        max_seqlen_q = 0
        max_seqlen_k = 0
        slot_mapping = []
        for seq in decode_seqs:
            start = len(seq) - 1
            end = len(seq)
            input_ids.append(seq.last_token)
            positions.append(start)
            cu_seqlens_q.append(cu_seqlens_q[-1] + 1)
            cu_seqlens_k.append(cu_seqlens_k[-1] + end)
            max_seqlen_q = max(1, max_seqlen_q)
            max_seqlen_k = max(end, max_seqlen_k)
            block_idx = start // self.block_size
            offset = start % self.block_size
            slot_mapping.append(seq.block_table[block_idx] * self.block_size + offset)

        for seq, chunk_len in prefill_items:
            start = seq.num_computed_tokens
            end = start + chunk_len
            input_ids.extend(seq[start:end])
            positions.extend(range(start, end))
            cu_seqlens_q.append(cu_seqlens_q[-1] + chunk_len)
            cu_seqlens_k.append(cu_seqlens_k[-1] + end)
            max_seqlen_q = max(chunk_len, max_seqlen_q)
            max_seqlen_k = max(end, max_seqlen_k)
            for token_pos in range(start, end):
                block_idx = token_pos // self.block_size
                offset = token_pos % self.block_size
                slot_mapping.append(seq.block_table[block_idx] * self.block_size + offset)

        block_tables = self.prepare_block_tables(seqs)
        input_ids = torch.tensor(input_ids, dtype=torch.int64, pin_memory=True).cuda(non_blocking=True)
        positions = torch.tensor(positions, dtype=torch.int64, pin_memory=True).cuda(non_blocking=True)
        cu_seqlens_q = torch.tensor(cu_seqlens_q, dtype=torch.int32, pin_memory=True).cuda(non_blocking=True)
        cu_seqlens_k = torch.tensor(cu_seqlens_k, dtype=torch.int32, pin_memory=True).cuda(non_blocking=True)
        slot_mapping = torch.tensor(slot_mapping, dtype=torch.int32, pin_memory=True).cuda(non_blocking=True)
        set_context(True, cu_seqlens_q, cu_seqlens_k, max_seqlen_q, max_seqlen_k, slot_mapping, None, block_tables)
        return input_ids, positions

    def prepare_decode(self, seqs: list[Sequence]):
        input_ids = []
        positions = []
        slot_mapping = []
        context_lens = []
        for seq in seqs:
            input_ids.append(seq.last_token)
            positions.append(len(seq) - 1)
            context_lens.append(len(seq))
            slot_mapping.append(seq.block_table[-1] * self.block_size + seq.last_block_num_tokens  - 1)
        input_ids = torch.tensor(input_ids, dtype=torch.int64, pin_memory=True).cuda(non_blocking=True)
        positions = torch.tensor(positions, dtype=torch.int64, pin_memory=True).cuda(non_blocking=True)
        slot_mapping = torch.tensor(slot_mapping, dtype=torch.int32, pin_memory=True).cuda(non_blocking=True)
        context_lens = torch.tensor(context_lens, dtype=torch.int32, pin_memory=True).cuda(non_blocking=True)
        block_tables = self.prepare_block_tables(seqs)
        set_context(False, slot_mapping=slot_mapping, context_lens=context_lens, block_tables=block_tables)
        return input_ids, positions

    def _prepare_decode_fast(
        self,
        input_ids_list: list[int],
        positions_list: list[int],
        slot_mapping_list: list[int],
        context_lens_list: list[int],
        block_tables_list: list[list[int]],
    ) -> tuple[torch.Tensor, torch.Tensor]:
        input_ids = torch.tensor(input_ids_list, dtype=torch.int64, device="cuda")
        positions = torch.tensor(positions_list, dtype=torch.int64, device="cuda")
        slot_mapping = torch.tensor(slot_mapping_list, dtype=torch.int32, device="cuda")
        context_lens = torch.tensor(context_lens_list, dtype=torch.int32, device="cuda")
        block_tables = self._prepare_block_tables_from_lists(block_tables_list)
        set_context(False, slot_mapping=slot_mapping, context_lens=context_lens, block_tables=block_tables)
        return input_ids, positions

    def _prepare_decode_fast_for_seqs(self, seqs: list[Sequence]) -> tuple[torch.Tensor, torch.Tensor]:
        input_ids = []
        positions = []
        slot_mapping = []
        context_lens = []
        block_tables = []
        for seq in seqs:
            input_ids.append(seq.last_token)
            positions.append(len(seq) - 1)
            context_lens.append(len(seq))
            slot_mapping.append(seq.block_table[-1] * self.block_size + seq.last_block_num_tokens - 1)
            block_tables.append(list(seq.block_table))
        return self._prepare_decode_fast(input_ids, positions, slot_mapping, context_lens, block_tables)

    def prepare_sample(self, seqs: list[Sequence]):
        temperatures = []
        for seq in seqs:
            temperatures.append(seq.temperature)
        temperatures = torch.tensor(temperatures, dtype=torch.float32, pin_memory=True).cuda(non_blocking=True)
        return temperatures

    def _compute_full_logits(self, model, hidden_states: torch.Tensor):
        assert self.world_size == 1
        # F.linear on inference tensors can still hit autograd bookkeeping paths.
        return F.linear(hidden_states.clone(), model.lm_head.weight.detach())

    def _sample_from_probs(self, probs: torch.Tensor) -> int:
        probs = probs.float()
        return torch.multinomial(probs, num_samples=1).item()

    def _logits_to_probs(self, logits: torch.Tensor, temperature: float) -> torch.Tensor:
        if temperature <= 1e-6:
            probs = torch.zeros_like(logits, dtype=torch.float32)
            probs[logits.argmax(dim=-1)] = 1.0
            return probs
        return torch.softmax(logits.float() / temperature, dim=-1)

    def _required_num_blocks(self, num_tokens: int) -> int:
        return (num_tokens + self.block_size - 1) // self.block_size

    def _build_shadow_sequence(self, seq: Sequence):
        shadow = Sequence(list(seq.token_ids))
        shadow.num_prompt_tokens = seq.num_prompt_tokens
        shadow.temperature = seq.temperature
        shadow.max_tokens = seq.max_tokens
        shadow.ignore_eos = seq.ignore_eos
        shadow.num_computed_tokens = seq.num_computed_tokens
        shadow.block_table = list(seq.block_table)
        return shadow

    def _invalidate_draft_state(self, seq_id: int | None = None):
        if seq_id is None:
            self.draft_seqs.clear()
            self.draft_seq_slots.clear()
            self.free_draft_slots = list(range(self.max_draft_batch_size))
            return
        slot = self.draft_seq_slots.pop(seq_id, None)
        self.draft_seqs.pop(seq_id, None)
        if slot is not None:
            self.free_draft_slots.append(slot)
            self.free_draft_slots.sort()

    def invalidate_draft_state(self, seq_id: int | None = None):
        self._invalidate_draft_state(seq_id)

    def _allocate_draft_slot(self, seq_id: int) -> int:
        slot = self.draft_seq_slots.get(seq_id)
        if slot is not None:
            return slot
        assert self.free_draft_slots, "no draft slot available"
        slot = self.free_draft_slots.pop(0)
        self.draft_seq_slots[seq_id] = slot
        return slot

    def _draft_block_ids(self, slot: int, num_blocks: int) -> list[int]:
        assert num_blocks <= self.draft_blocks_per_seq
        start = slot * self.draft_blocks_per_seq
        return list(range(start, start + num_blocks))

    def _build_fresh_draft_execution_batch(self, seqs: list[Sequence]) -> list[Sequence]:
        draft_seqs = []
        for slot, seq in enumerate(seqs):
            draft_seq = self._build_shadow_sequence(seq)
            num_blocks = self._required_num_blocks(len(draft_seq))
            draft_seq.block_table = self._draft_block_ids(slot, num_blocks)
            draft_seq.num_computed_tokens = 0
            draft_seqs.append(draft_seq)
        if draft_seqs:
            prefill_items = [(draft_seq, len(draft_seq)) for draft_seq in draft_seqs if len(draft_seq) > 0]
            if prefill_items:
                input_ids, positions = self.prepare_prefill(prefill_items)
                self.run_model_for(self.draft_model, input_ids, positions, True)
                reset_context()
            for draft_seq in draft_seqs:
                draft_seq.num_computed_tokens = len(draft_seq)
        return draft_seqs

    def _rebuild_draft_state_batch(self, seqs: list[Sequence]):
        draft_seqs = []
        for seq in seqs:
            slot = self._allocate_draft_slot(seq.seq_id)
            draft_seq = self._build_shadow_sequence(seq)
            num_blocks = self._required_num_blocks(len(draft_seq))
            draft_seq.block_table = self._draft_block_ids(slot, num_blocks)
            draft_seq.num_computed_tokens = 0
            self.draft_seqs[seq.seq_id] = draft_seq
            draft_seqs.append(draft_seq)
        if draft_seqs:
            prefill_items = [(draft_seq, len(draft_seq)) for draft_seq in draft_seqs if len(draft_seq) > 0]
            if prefill_items:
                input_ids, positions = self.prepare_prefill(prefill_items)
                self.run_model_for(self.draft_model, input_ids, positions, True)
                reset_context()
            for draft_seq in draft_seqs:
                draft_seq.num_computed_tokens = max(0, len(draft_seq) - 1)

    def _ensure_draft_state_batch(self, seqs: list[Sequence]) -> list[Sequence]:
        rebuild = []
        for seq in seqs:
            draft_seq = self.draft_seqs.get(seq.seq_id)
            if draft_seq is None or draft_seq.token_ids != seq.token_ids:
                rebuild.append(seq)
        if rebuild:
            self._rebuild_draft_state_batch(rebuild)
        return [self.draft_seqs[seq.seq_id] for seq in seqs]

    def _ensure_draft_capacity(self, seq: Sequence, extra_tokens: int):
        required_blocks = self._required_num_blocks(len(seq) + extra_tokens)
        assert required_blocks <= self.draft_blocks_per_seq
        while len(seq.block_table) < required_blocks:
            seq.block_table.append(seq.block_table[-1] + 1 if seq.block_table else 0)

    def _run_draft_decode(self, seq: Sequence) -> tuple[torch.Tensor, int]:
        input_ids, positions = self._prepare_decode_fast_for_seqs([seq])
        logits = self.run_model_for(self.draft_model, input_ids, positions, False)[0]
        if seq.temperature <= 1e-6:
            token_id = logits.argmax(dim=-1).item()
        else:
            probs = self._logits_to_probs(logits, seq.temperature)
            token_id = self._sample_from_probs(probs)
        reset_context()
        return logits, token_id

    def _run_draft_decode_batch(self, seqs: list[Sequence]) -> tuple[torch.Tensor, list[int]]:
        input_ids, positions = self._prepare_decode_fast_for_seqs(seqs)
        logits = self.run_model_for(self.draft_model, input_ids, positions, False)
        if all(seq.temperature <= 1e-6 for seq in seqs):
            token_ids = logits.argmax(dim=-1).tolist()
        else:
            temperatures = self.prepare_sample(seqs)
            token_ids = self.sampler(logits, temperatures).tolist()
        reset_context()
        return logits, token_ids

    def _run_draft_decode_batch_multitoken(self, seqs: list[Sequence]) -> tuple[torch.Tensor, list[int]]:
        input_ids = []
        positions = []
        context_lens = []
        block_tables = []
        for seq in seqs:
            start = seq.num_computed_tokens
            assert len(seq) - start == 2
            input_ids.extend(seq[start:])
            positions.extend(range(start, len(seq)))
            context_lens.append(start)
            block_tables.append(list(seq.block_table))
        input_ids = torch.tensor(input_ids, dtype=torch.int64, device="cuda")
        positions = torch.tensor(positions, dtype=torch.int64, device="cuda")
        context_lens = torch.tensor(context_lens, dtype=torch.int32, device="cuda")
        block_tables = self._prepare_block_tables_from_lists(block_tables)
        set_context(False, context_lens=context_lens, block_tables=block_tables, decode_query_len=2)
        logits = self.run_model_for(self.draft_model, input_ids, positions, False).view(len(seqs), 2, -1)
        last_logits = logits[:, -1, :]
        if all(seq.temperature <= 1e-6 for seq in seqs):
            token_ids = last_logits.argmax(dim=-1).tolist()
        else:
            temperatures = self.prepare_sample(seqs)
            token_ids = self.sampler(last_logits, temperatures).tolist()
        reset_context()
        return last_logits, token_ids

    def _draft_propose(self, seq: Sequence) -> tuple[list[int], torch.Tensor]:
        proposed_batch, draft_logits = self._draft_propose_batch([seq])
        return proposed_batch[0], draft_logits[0]

    def _draft_propose_batch(self, seqs: list[Sequence]) -> tuple[list[list[int]], torch.Tensor]:
        if self.speculative_k == 1:
            draft_seqs = self._ensure_draft_state_batch(seqs)
            pending_one = []
            pending_two = []
            pending_one_idx = []
            pending_two_idx = []
            for i, draft_seq in enumerate(draft_seqs):
                self._ensure_draft_capacity(draft_seq, 1)
                pending_tokens = len(draft_seq) - draft_seq.num_computed_tokens
                if pending_tokens == 1:
                    pending_one.append(draft_seq)
                    pending_one_idx.append(i)
                else:
                    assert pending_tokens == 2
                    pending_two.append(draft_seq)
                    pending_two_idx.append(i)
            logits_by_seq = [None] * len(seqs)
            token_ids = [None] * len(seqs)
            if pending_one:
                logits, group_token_ids = self._run_draft_decode_batch(pending_one)
                for idx, group_logits, token_id in zip(pending_one_idx, logits, group_token_ids):
                    logits_by_seq[idx] = group_logits
                    token_ids[idx] = token_id
            if pending_two:
                logits, group_token_ids = self._run_draft_decode_batch_multitoken(pending_two)
                for idx, group_logits, token_id in zip(pending_two_idx, logits, group_token_ids):
                    logits_by_seq[idx] = group_logits
                    token_ids[idx] = token_id
            proposed = [[token_id] for token_id in token_ids]
            return proposed, torch.stack(logits_by_seq, dim=0).unsqueeze(1)

        draft_seqs = self._build_fresh_draft_execution_batch(seqs)
        proposed = [[] for _ in seqs]
        draft_logits_steps = []
        for _ in range(self.speculative_k):
            for draft_seq in draft_seqs:
                self._ensure_draft_capacity(draft_seq, 1)
            logits, token_ids = self._run_draft_decode_batch(draft_seqs)
            draft_logits_steps.append(logits)
            for i, token_id in enumerate(token_ids):
                proposed[i].append(token_id)
                draft_seqs[i].append_token(token_id)
                draft_seqs[i].num_computed_tokens += 1
        return proposed, torch.stack(draft_logits_steps, dim=1)

    def _verify_draft_tokens(self, seq: Sequence, draft_token_ids: list[int], borrowed_block_ids: list[int]) -> torch.Tensor:
        verify_seq = self._build_shadow_sequence(seq)
        # To score draft[d_i], the query inputs must be:
        # [last_token] + draft[:k], yielding logits for draft[0:k] plus one bonus token.
        verify_seq.num_computed_tokens = max(0, seq.num_computed_tokens - 1)
        verify_seq.block_table.extend(borrowed_block_ids)
        for token_id in draft_token_ids:
            verify_seq.append_token(token_id)
        input_ids, positions = self.prepare_prefill([(verify_seq, len(draft_token_ids) + 1)])
        hidden_states = self.run_model_for(self.model, input_ids, positions, True, return_hidden=True)
        logits = self._compute_full_logits(self.model, hidden_states)
        reset_context()
        return logits

    def _verify_draft_tokens_batch(
        self,
        seqs: list[Sequence],
        draft_token_ids_batch: list[list[int]],
        borrowed_block_ids_batch: list[list[int]],
    ) -> list[torch.Tensor]:
        verify_items = []
        split_sizes = []
        for seq, draft_token_ids, borrowed_block_ids in zip(seqs, draft_token_ids_batch, borrowed_block_ids_batch):
            verify_seq = self._build_shadow_sequence(seq)
            verify_seq.num_computed_tokens = max(0, seq.num_computed_tokens - 1)
            verify_seq.block_table.extend(borrowed_block_ids)
            for token_id in draft_token_ids:
                verify_seq.append_token(token_id)
            split_sizes.append(len(draft_token_ids) + 1)
            verify_items.append((verify_seq, len(draft_token_ids) + 1))
        input_ids, positions = self.prepare_prefill(verify_items)
        hidden_states = self.run_model_for(self.model, input_ids, positions, True, return_hidden=True)
        logits = self._compute_full_logits(self.model, hidden_states)
        reset_context()
        return list(torch.split(logits, split_sizes, dim=0))

    def _verify_batch_k1(
        self,
        seqs: list[Sequence],
        first_committed_token_ids: list[int],
        borrowed_block_ids_batch: list[list[int]],
    ) -> torch.Tensor | None:
        if not seqs:
            return None
        input_ids = []
        positions = []
        slot_mapping = []
        context_lens = []
        block_tables = []
        for seq, token_id, borrowed_block_ids in zip(seqs, first_committed_token_ids, borrowed_block_ids_batch):
            next_pos = len(seq)
            required_blocks = self._required_num_blocks(len(seq) + 1)
            block_table = list(seq.block_table)
            extra_blocks = max(0, required_blocks - len(block_table))
            if extra_blocks > 0:
                block_table.extend(borrowed_block_ids[:extra_blocks])
            block_idx = next_pos // self.block_size
            offset = next_pos % self.block_size
            input_ids.append(token_id)
            positions.append(next_pos)
            context_lens.append(len(seq) + 1)
            slot_mapping.append(block_table[block_idx] * self.block_size + offset)
            block_tables.append(block_table)
        input_ids, positions = self._prepare_decode_fast(
            input_ids,
            positions,
            slot_mapping,
            context_lens,
            block_tables,
        )
        logits = self.run_model_for(self.model, input_ids, positions, False)
        reset_context()
        return logits

    def _verify_batch_k1_flashdecode(
        self,
        seqs: list[Sequence],
        draft_token_ids_batch: list[list[int]],
        borrowed_block_ids_batch: list[list[int]],
    ) -> torch.Tensor:
        input_ids = []
        positions = []
        context_lens = []
        block_tables = []
        for seq, draft_token_ids, borrowed_block_ids in zip(seqs, draft_token_ids_batch, borrowed_block_ids_batch):
            required_blocks = self._required_num_blocks(len(seq) + 1)
            block_table = list(seq.block_table)
            extra_blocks = max(0, required_blocks - len(block_table))
            if extra_blocks > 0:
                block_table.extend(borrowed_block_ids[:extra_blocks])
            input_ids.extend([seq.last_token, draft_token_ids[0]])
            positions.extend([len(seq) - 1, len(seq)])
            context_lens.append(len(seq) - 1)
            block_tables.append(block_table)

        input_ids = torch.tensor(input_ids, dtype=torch.int64, device="cuda")
        positions = torch.tensor(positions, dtype=torch.int64, device="cuda")
        context_lens = torch.tensor(context_lens, dtype=torch.int32, device="cuda")
        block_tables = self._prepare_block_tables_from_lists(block_tables)
        set_context(
            False,
            context_lens=context_lens,
            block_tables=block_tables,
            decode_query_len=2,
        )
        logits = self.run_model_for(self.model, input_ids, positions, False)
        reset_context()
        return logits.view(len(seqs), 2, -1)

    def _sample_residual_token(
        self,
        target_probs: torch.Tensor,
        draft_probs: torch.Tensor,
    ) -> int:
        residual_probs = torch.clamp(target_probs - draft_probs, min=0.0)
        residual_sum = residual_probs.sum()
        if residual_sum <= 1e-12:
            return self._sample_from_probs(target_probs)
        residual_probs = residual_probs / residual_sum
        return self._sample_from_probs(residual_probs)

    def _rejection_sample(
        self,
        seq: Sequence,
        draft_token_ids: list[int],
        draft_logits: torch.Tensor,
        target_logits: torch.Tensor,
    ) -> tuple[list[int], int]:
        draft_probs = self._logits_to_probs(draft_logits, seq.temperature)
        target_probs = self._logits_to_probs(target_logits, seq.temperature)

        committed_token_ids = []
        accepted_len = 0
        for i, draft_token_id in enumerate(draft_token_ids):
            draft_prob = draft_probs[i, draft_token_id].item()
            target_prob = target_probs[i, draft_token_id].item()
            accept_prob = min(1.0, target_prob / max(draft_prob, 1e-12))
            if torch.rand((), device=target_probs.device).item() <= accept_prob:
                committed_token_ids.append(draft_token_id)
                accepted_len += 1
                continue

            residual_token_id = self._sample_residual_token(target_probs[i], draft_probs[i])
            committed_token_ids.append(residual_token_id)
            return committed_token_ids, accepted_len

        bonus_token_id = self._sample_from_probs(target_probs[len(draft_token_ids)])
        committed_token_ids.append(bonus_token_id)
        return committed_token_ids, accepted_len

    def _rejection_sample_batch_k1(
        self,
        draft_token_ids_batch: list[list[int]],
        first_committed_token_ids: list[int],
        accepted_mask: list[bool],
        accepted_bonus_token_ids: list[int],
    ) -> list[tuple[list[int], int, int]]:
        draft_token_ids = [token_ids[0] for token_ids in draft_token_ids_batch]
        outputs = []
        accepted_bonus_idx = 0
        for draft_token_id, first_committed_token_id, accepted in zip(draft_token_ids, first_committed_token_ids, accepted_mask):
            if accepted:
                bonus_token_id = accepted_bonus_token_ids[accepted_bonus_idx]
                accepted_bonus_idx += 1
                outputs.append(([draft_token_id, bonus_token_id], 1, 1))
            else:
                outputs.append(([first_committed_token_id], 0, 1))
        return outputs

    def _select_first_token_batch_k1(
        self,
        seqs: list[Sequence],
        draft_token_ids_batch: list[list[int]],
        draft_logits_batch: torch.Tensor,
        target_logits: torch.Tensor,
    ) -> tuple[list[int], list[bool]]:
        if all(seq.temperature <= 1e-6 for seq in seqs):
            target_token_ids = target_logits.argmax(dim=-1)
            draft_token_ids = torch.tensor(
                [token_ids[0] for token_ids in draft_token_ids_batch],
                device=target_logits.device,
                dtype=target_token_ids.dtype,
            )
            accepted_mask = target_token_ids.eq(draft_token_ids)
            first_committed = torch.where(accepted_mask, draft_token_ids, target_token_ids)
            return first_committed.tolist(), accepted_mask.tolist()

        first_committed_token_ids = []
        accepted_mask = []
        for i, (seq, draft_token_ids) in enumerate(zip(seqs, draft_token_ids_batch)):
            draft_token_id = draft_token_ids[0]
            temperature = seq.temperature
            if temperature <= 1e-6:
                target_token_id = target_logits[i].argmax().item()
                accepted = draft_token_id == target_token_id
                first_committed_token_ids.append(draft_token_id if accepted else target_token_id)
                accepted_mask.append(accepted)
                continue
            draft_probs = self._logits_to_probs(draft_logits_batch[i, 0], temperature)
            target_probs = self._logits_to_probs(target_logits[i], temperature)
            draft_prob = draft_probs[draft_token_id].item()
            target_prob = target_probs[draft_token_id].item()
            accept_prob = min(1.0, target_prob / max(draft_prob, 1e-12))
            if torch.rand((), device=target_logits.device).item() <= accept_prob:
                first_committed_token_ids.append(draft_token_id)
                accepted_mask.append(True)
            else:
                first_committed_token_ids.append(self._sample_residual_token(target_probs, draft_probs))
                accepted_mask.append(False)
        return first_committed_token_ids, accepted_mask

    def _update_draft_state_after_k1(
        self,
        seqs: list[Sequence],
        outputs: list[tuple[list[int], int, int]],
    ):
        for seq, (committed_token_ids, accepted_len, _) in zip(seqs, outputs):
            draft_seq = self.draft_seqs.get(seq.seq_id)
            if draft_seq is None or not committed_token_ids:
                continue
            for token_id in committed_token_ids:
                self._ensure_draft_capacity(draft_seq, 1)
                draft_seq.append_token(token_id)
            draft_seq.num_computed_tokens = max(0, len(draft_seq) - len(committed_token_ids))

    def run_speculative(self, seq: Sequence, borrowed_block_ids: list[int]):
        draft_token_ids, draft_logits = self._draft_propose(seq)
        target_logits = self._verify_draft_tokens(seq, draft_token_ids, borrowed_block_ids)
        committed_token_ids, accepted_len = self._rejection_sample(
            seq,
            draft_token_ids,
            draft_logits,
            target_logits,
        )
        return committed_token_ids, accepted_len, len(draft_token_ids)

    def run_speculative_batch(self, seqs: list[Sequence], borrowed_block_ids_batch: list[list[int]]):
        outputs = []
        chunk_seqs = []
        chunk_borrowed_block_ids = []
        for seq, borrowed_block_ids in zip(seqs, borrowed_block_ids_batch):
            if len(chunk_seqs) >= self.max_draft_batch_size:
                outputs.extend(self._run_speculative_batch_chunk(chunk_seqs, chunk_borrowed_block_ids))
                chunk_seqs = []
                chunk_borrowed_block_ids = []
            chunk_seqs.append(seq)
            chunk_borrowed_block_ids.append(borrowed_block_ids)
        if chunk_seqs:
            outputs.extend(self._run_speculative_batch_chunk(chunk_seqs, chunk_borrowed_block_ids))
        return outputs

    def _run_speculative_batch_chunk(self, seqs: list[Sequence], borrowed_block_ids_batch: list[list[int]]):
        draft_token_ids_batch, draft_logits_batch = self._draft_propose_batch(seqs)
        if self.speculative_k == 1:
            accepted_bonus_token_ids = []
            if all(seq.temperature <= 1e-6 for seq in seqs):
                verify_logits = self._verify_batch_k1_flashdecode(
                    seqs,
                    draft_token_ids_batch,
                    borrowed_block_ids_batch,
                )
                verify_first_token_ids = verify_logits[:, 0, :].argmax(dim=-1)
                draft_token_ids = torch.tensor(
                    [token_ids[0] for token_ids in draft_token_ids_batch],
                    device=verify_logits.device,
                    dtype=verify_first_token_ids.dtype,
                )
                accepted_mask_tensor = verify_first_token_ids.eq(draft_token_ids)
                first_committed_token_ids_tensor = torch.where(accepted_mask_tensor, draft_token_ids, verify_first_token_ids)
                first_committed_token_ids = first_committed_token_ids_tensor.tolist()
                accepted_mask = accepted_mask_tensor.tolist()
                if accepted_mask_tensor.any():
                    accepted_bonus_token_ids = verify_logits[:, 1, :][accepted_mask_tensor].argmax(dim=-1).tolist()
            else:
                input_ids, positions = self._prepare_decode_fast_for_seqs(seqs)
                target_logits = self.run_model_for(self.model, input_ids, positions, False)
                reset_context()
                first_committed_token_ids, accepted_mask = self._select_first_token_batch_k1(
                    seqs,
                    draft_token_ids_batch,
                    draft_logits_batch,
                    target_logits,
                )
                accepted_seqs = [seq for seq, accepted in zip(seqs, accepted_mask) if accepted]
                accepted_first_token_ids = [token_id for token_id, accepted in zip(first_committed_token_ids, accepted_mask) if accepted]
                accepted_borrowed_block_ids = [block_ids for block_ids, accepted in zip(borrowed_block_ids_batch, accepted_mask) if accepted]
                bonus_logits = self._verify_batch_k1(accepted_seqs, accepted_first_token_ids, accepted_borrowed_block_ids)
                if bonus_logits is not None:
                    for seq, logits in zip(accepted_seqs, bonus_logits):
                        bonus_probs = self._logits_to_probs(logits, seq.temperature)
                        accepted_bonus_token_ids.append(self._sample_from_probs(bonus_probs))
            outputs = self._rejection_sample_batch_k1(
                draft_token_ids_batch,
                first_committed_token_ids,
                accepted_mask,
                accepted_bonus_token_ids,
            )
            self._update_draft_state_after_k1(seqs, outputs)
        else:
            target_logits_batch = self._verify_draft_tokens_batch(seqs, draft_token_ids_batch, borrowed_block_ids_batch)
            outputs = []
            for seq, draft_token_ids, draft_logits, target_logits in zip(
                seqs,
                draft_token_ids_batch,
                draft_logits_batch,
                target_logits_batch,
            ):
                committed_token_ids, accepted_len = self._rejection_sample(
                    seq,
                    draft_token_ids,
                    draft_logits,
                    target_logits,
                )
                outputs.append((committed_token_ids, accepted_len, len(draft_token_ids)))
        return outputs

    @torch.inference_mode()
    def run_model_for(self, model, input_ids: torch.Tensor, positions: torch.Tensor, is_prefill: bool, return_hidden: bool = False):
        if model is self.model and not return_hidden and not is_prefill and not self.enforce_eager and input_ids.size(0) <= 512:
            bs = input_ids.size(0)
            context = get_context()
            graph = self.graphs[next(x for x in self.graph_bs if x >= bs)]
            graph_vars = self.graph_vars
            graph_vars["input_ids"][:bs] = input_ids
            graph_vars["positions"][:bs] = positions
            graph_vars["slot_mapping"].fill_(-1)
            graph_vars["slot_mapping"][:bs] = context.slot_mapping
            graph_vars["context_lens"].zero_()
            graph_vars["context_lens"][:bs] = context.context_lens
            graph_vars["block_tables"][:bs, :context.block_tables.size(1)] = context.block_tables
            graph.replay()
            return self.model.compute_logits(graph_vars["outputs"][:bs])

        hidden_states = model(input_ids, positions)
        if return_hidden:
            return hidden_states
        if hasattr(model, "compute_logits"):
            return model.compute_logits(hidden_states)
        return self._compute_full_logits(model, hidden_states)

    def run_model(self, input_ids: torch.Tensor, positions: torch.Tensor, is_prefill: bool):
        return self.run_model_for(self.model, input_ids, positions, is_prefill)

    def run(self, scheduled_items: list[tuple[Sequence, int]], is_prefill: bool) -> list[int]:
        if is_prefill:
            input_ids, positions = self.prepare_prefill(scheduled_items)
            seqs = [seq for seq, _ in scheduled_items]
        else:
            seqs = [seq for seq, _ in scheduled_items]
            input_ids, positions = self.prepare_decode(seqs)

        logits = self.run_model(input_ids, positions, is_prefill)
        if self.rank == 0:
            temperatures = self.prepare_sample(seqs)
            token_ids = self.sampler(logits, temperatures).tolist()
        else:
            token_ids = None
        reset_context()
        return token_ids

    def run_mixed(self, decode_seqs: list[Sequence], prefill_items: list[tuple[Sequence, int]]):
        input_ids, positions = self.prepare_mixed(decode_seqs, prefill_items)
        logits = self.run_model(input_ids, positions, True)
        if self.rank == 0:
            num_decode = len(decode_seqs)
            decode_logits = logits[:num_decode]
            prefill_logits = logits[num_decode:]
            decode_temperatures = self.prepare_sample(decode_seqs)
            prefill_temperatures = self.prepare_sample([seq for seq, _ in prefill_items])
            decode_token_ids = self.sampler(decode_logits, decode_temperatures).tolist()
            prefill_token_ids = self.sampler(prefill_logits, prefill_temperatures).tolist()
        else:
            decode_token_ids = None
            prefill_token_ids = None
        reset_context()
        return decode_token_ids, prefill_token_ids

    @torch.inference_mode()
    def capture_cudagraph(self):
        config = self.config
        hf_config = config.hf_config
        max_bs = min(self.config.max_num_seqs, 512)
        max_num_blocks = (config.max_model_len + self.block_size - 1) // self.block_size
        input_ids = torch.zeros(max_bs, dtype=torch.int64)
        positions = torch.zeros(max_bs, dtype=torch.int64)
        slot_mapping = torch.zeros(max_bs, dtype=torch.int32)
        context_lens = torch.zeros(max_bs, dtype=torch.int32)
        block_tables = torch.zeros(max_bs, max_num_blocks, dtype=torch.int32)
        outputs = torch.zeros(max_bs, hf_config.hidden_size)
        self.graph_bs = [1, 2, 4, 8] + list(range(16, max_bs + 1, 16))
        self.graphs = {}
        self.graph_pool = None

        for bs in reversed(self.graph_bs):
            graph = torch.cuda.CUDAGraph()
            set_context(False, slot_mapping=slot_mapping[:bs], context_lens=context_lens[:bs], block_tables=block_tables[:bs])
            outputs[:bs] = self.model(input_ids[:bs], positions[:bs])    # warmup
            with torch.cuda.graph(graph, self.graph_pool):
                outputs[:bs] = self.model(input_ids[:bs], positions[:bs])    # capture
            if self.graph_pool is None:
                self.graph_pool = graph.pool()
            self.graphs[bs] = graph
            torch.cuda.synchronize()
            reset_context()

        self.graph_vars = dict(
            input_ids=input_ids,
            positions=positions,
            slot_mapping=slot_mapping,
            context_lens=context_lens,
            block_tables=block_tables,
            outputs=outputs,
        )
