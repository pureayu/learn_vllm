from collections import deque
import xxhash
import numpy as np

from nanovllm.engine.sequence import Sequence


class Block:

    def __init__(self, block_id):
        self.block_id = block_id
        self.ref_count = 0
        self.hash = -1
        self.token_ids = []

    def update(self, hash: int, token_ids: list[int]):
        self.hash = hash
        self.token_ids = token_ids

    def reset(self):
        self.ref_count = 1
        self.hash = -1
        self.token_ids = []


class BlockManager:

    def __init__(self, num_blocks: int, block_size: int):
        self.block_size = block_size
        self.blocks: list[Block] = [Block(i) for i in range(num_blocks)]
        self.hash_to_block_id: dict[int, int] = dict()
        self.free_block_ids: deque[int] = deque(range(num_blocks))
        self.used_block_ids: set[int] = set()
        self.prefix_cache_hits = 0
        self.prefix_cache_misses = 0
        self.new_block_allocations = 0
        self.reused_block_allocations = 0
        self.append_block_allocations = 0
        self.completed_block_hashes = 0

    @classmethod
    def compute_hash(cls, token_ids: list[int], prefix: int = -1):
        h = xxhash.xxh64()
        if prefix != -1:
            h.update(prefix.to_bytes(8, "little"))
        h.update(np.array(token_ids).tobytes())
        return h.intdigest()

    def _allocate_block(self, block_id: int) -> Block:
        block = self.blocks[block_id]
        assert block.ref_count == 0
        block.reset()
        self.free_block_ids.remove(block_id)
        self.used_block_ids.add(block_id)
        self.new_block_allocations += 1
        return self.blocks[block_id]

    def _deallocate_block(self, block_id: int) -> Block:
        assert self.blocks[block_id].ref_count == 0
        self.used_block_ids.remove(block_id)
        self.free_block_ids.append(block_id)

    def num_new_blocks_needed(self, seq: Sequence, chunk_len: int) -> int:
        covered_tokens = seq.num_computed_tokens + chunk_len
        required_blocks = (covered_tokens + self.block_size - 1) // self.block_size
        return max(0, required_blocks - len(seq.block_table))

    def can_allocate(self, seq: Sequence, chunk_len: int) -> bool:
        return len(self.free_block_ids) >= self.num_new_blocks_needed(seq, chunk_len)

    def _finalize_full_blocks(self, seq: Sequence, covered_tokens: int):
        covered_blocks = (covered_tokens + self.block_size - 1) // self.block_size
        full_blocks = covered_tokens // self.block_size
        for i in range(min(len(seq.block_table), full_blocks)):
            block_id = seq.block_table[i]
            block = self.blocks[block_id]
            if block.hash != -1:
                continue
            token_ids = seq.block(i)
            prefix = self.blocks[seq.block_table[i - 1]].hash if i > 0 else -1
            h = self.compute_hash(token_ids, prefix)
            block.update(h, token_ids)
            self.hash_to_block_id[h] = block_id
            self.completed_block_hashes += 1

    def allocate(self, seq: Sequence, chunk_len: int):
        covered_tokens = seq.num_computed_tokens + chunk_len
        required_blocks = (covered_tokens + self.block_size - 1) // self.block_size
        allocated_blocks = len(seq.block_table)
        self._finalize_full_blocks(seq, covered_tokens)

        if allocated_blocks >= required_blocks:
            return
        
        h = -1  # 只要这不是第一次给这条序列分配 block，就不要再尝试 prefix cache 复用了。
        cache_miss = False
        if allocated_blocks > 0:
            prev_block = self.blocks[seq.block_table[allocated_blocks - 1]]
            h = prev_block.hash
            cache_miss = True

        # 只有第一次分配时才尝试 prefix cache 复用；后续 chunk 只增量扩展 block table。
        for i in range(allocated_blocks, required_blocks):
            token_ids = seq.block(i)
            h = self.compute_hash(token_ids, h) if len(token_ids) == self.block_size else -1
            block_id = self.hash_to_block_id.get(h, -1) if not cache_miss else -1
            if block_id == -1 or self.blocks[block_id].token_ids != token_ids:
                cache_miss = True
            if cache_miss:
                self.prefix_cache_misses += 1
                block_id = self.free_block_ids[0]
                block = self._allocate_block(block_id)
            else:
                self.prefix_cache_hits += 1
                seq.num_cached_tokens += self.block_size
                if block_id in self.used_block_ids:
                    block = self.blocks[block_id]
                    block.ref_count += 1
                    self.reused_block_allocations += 1
                else:
                    block = self._allocate_block(block_id)
            if h != -1:
                block.update(h, token_ids)
                self.hash_to_block_id[h] = block_id
            seq.block_table.append(block_id)

    def deallocate(self, seq: Sequence):
        for block_id in reversed(seq.block_table):
            block = self.blocks[block_id]
            block.ref_count -= 1
            if block.ref_count == 0:
                self._deallocate_block(block_id)
        seq.num_cached_tokens = 0
        seq.block_table.clear()

    def can_append(self, seq: Sequence) -> bool:
        return len(self.free_block_ids) >= (len(seq) % self.block_size == 1)

    def may_append(self, seq: Sequence):
        block_table = seq.block_table
        last_block = self.blocks[block_table[-1]]
        if len(seq) % self.block_size == 1:
            # Speculative decoding can append multiple tokens at once and leave
            # the current decode step at the first token of a not-yet-full
            # block. In that case we can continue using the current block.
            if last_block.hash == -1:
                return
            block_id = self.free_block_ids[0]
            self._allocate_block(block_id)
            self.append_block_allocations += 1
            block_table.append(block_id)
        elif len(seq) % self.block_size == 0:
            if last_block.hash == -1:
                # 假如新token后刚好满了，意味着可以计算hash了，取出最后一块的tokens进行计算
                token_ids = seq.block(seq.num_blocks-1)
                # 前缀思想，当前block的hash继承了前面块的哈希值
                prefix = self.blocks[block_table[-2]].hash if len(block_table) > 1 else -1
                h = self.compute_hash(token_ids, prefix)
                last_block.update(h, token_ids)
                self.hash_to_block_id[h] = last_block.block_id
                self.completed_block_hashes += 1
        else:
            assert last_block.hash == -1

    def get_stats(self) -> dict:
        return {
            "prefix_cache_hits": self.prefix_cache_hits,
            "prefix_cache_misses": self.prefix_cache_misses,
            "new_block_allocations": self.new_block_allocations,
            "reused_block_allocations": self.reused_block_allocations,
            "append_block_allocations": self.append_block_allocations,
            "completed_block_hashes": self.completed_block_hashes,
            "free_blocks": len(self.free_block_ids),
            "used_blocks": len(self.used_block_ids),
            "total_blocks": len(self.blocks),
        }
