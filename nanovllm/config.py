import os
from dataclasses import dataclass
from transformers import AutoConfig


@dataclass
class Config:
    model: str
    draft_model: str | None = None
    enable_speculative: bool = False
    speculative_k: int = 1
    max_num_batched_tokens: int = 16384
    long_prefill_token_threshold: int = 768
    max_num_seqs: int = 512
    max_model_len: int = 4096
    gpu_memory_utilization: float = 0.9
    tensor_parallel_size: int = 1
    enforce_eager: bool = False
    hf_config: AutoConfig | None = None
    eos: int = -1
    kvcache_block_size: int = 256
    num_kvcache_blocks: int = -1
    speculative_disable_after: int = 8
    speculative_min_acceptance: float = 0.75
    speculative_acceptance_alpha: float = 0.5

    def __post_init__(self):
        assert os.path.isdir(self.model)
        if self.draft_model is not None:
            assert os.path.isdir(self.draft_model)
        assert self.kvcache_block_size % 256 == 0
        assert 1 <= self.tensor_parallel_size <= 8
        self.hf_config = AutoConfig.from_pretrained(self.model)
        self.max_model_len = min(self.max_model_len, self.hf_config.max_position_embeddings)
        assert self.max_num_batched_tokens >= self.max_model_len
        assert self.long_prefill_token_threshold > 0
        assert self.speculative_k > 0
        assert self.speculative_disable_after >= 0
        assert 0.0 <= self.speculative_min_acceptance <= 1.0
        assert 0.0 < self.speculative_acceptance_alpha <= 1.0
        if self.enable_speculative:
            assert self.draft_model is not None
