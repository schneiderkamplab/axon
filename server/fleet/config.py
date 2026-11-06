# Fleet configuration for the Axon serving layer.
#
# Field names and semantics follow nano-vllm's Config for diffability
# (https://github.com/GeeeekExplorer/nano-vllm, MIT, © 2025 Xingkai Yu), but
# the HF AutoConfig source is replaced by the Axon model_config dict that
# comes from the checkpoint's config.json — the fleet never talks to HF hub
# config loading.
from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import torch

__all__ = ["Config", "ModelConfigView"]


class ModelConfigView:
    """Attribute view over the Axon model_config dict (config.json).

    The vendored scheduler/runner code reads ``config.hf_config.<attr>``;
    this view provides those attributes from our dict without HF AutoConfig.
    """

    def __init__(self, model_config: dict[str, Any]) -> None:
        self._config = model_config
        dtype_name = str(model_config.get("torch_dtype", "float16")).removeprefix("torch.")
        self.dtype = getattr(torch, dtype_name)

    def __getattr__(self, name: str) -> Any:
        try:
            return self._config[name]
        except KeyError:
            raise AttributeError(name) from None


@dataclass(slots=True)
class Config:
    model_config: dict[str, Any]
    device: str = "cpu"
    max_num_batched_tokens: int = 16384
    max_num_seqs: int = 512
    max_model_len: int = 4096
    tensor_parallel_size: int = 1  # reserved; v1 runs TP=1
    enforce_eager: bool = False    # False: decode-step CUDA-graph capture on CUDA (engine/cudagraphs.py)
    hf_config: ModelConfigView | None = None
    eos: int = -1
    kvcache_block_size: int = 256
    num_kvcache_blocks: int = -1   # -1: the runner sizes the pool conservatively
    # Fraction of the device's recommended memory budgeted to weights + KV
    # pool when num_kvcache_blocks is -1 (fleet addition, not in upstream
    # nano-vllm). Apple unified memory: the recommended working set is the
    # ceiling macOS actually enforces (~78% of RAM here); 0.6 of it keeps a
    # shared machine comfortable, raise it (e.g. 0.9) on a dedicated box.
    pool_memory_fraction: float = 0.6
    # Decode-attention kernel for the paged pool (fleet addition): "torch"
    # runs the composed gather+mask+SDPA path; "metal" runs the fused Metal
    # decode kernel (synapse/axon/codegen2_torch/paged_attention.py,
    # torch.mps.compile_shader) — mps device, bfloat16/float32 pools, and a
    # power-of-two kvcache_block_size only; "triton" runs the fused Triton
    # decode kernel — cuda device, float16/float32 pools, a power-of-two
    # head_dim, and a kvcache_block_size that is a multiple of 16. All
    # constraints raised loudly; prefill keeps the composed varlen path
    # either way.
    kv_kernel: str = "torch"
    # K/V store stage for the paged pool (fleet addition): "torch" runs the
    # eager advanced-index put (the artifact default); "triton" binds the
    # fused one-launch K+V scatter
    # (synapse/axon/codegen2_torch/paged_attention.py,
    # store_kvcache_triton_paged) — cuda device, float16/float32 pools,
    # int64 slot mappings, contiguous operands. All constraints raised
    # loudly; the eager path stays available per-call rules in the wrapper.
    cache_kernel: str = "torch"
    # Residual-add + rmsnorm kernel for the _fused_add_rmsnorm sites (fleet
    # addition): "torch" runs the eager decomposition (the artifact default);
    # "triton" binds the fused Triton kernel
    # (synapse/axon/codegen2_torch/fused_norm_kernels.py) onto the model —
    # cuda device, float16/float32 tensors, cast_float sites only. All
    # constraints raised loudly; the eager path stays available per-call
    # rules in the kernel wrapper.
    norm_kernel: str = "torch"
    # Activation + router kernel for the _fused_swiglu / _fused_softmax_topk
    # sites (fleet addition): "torch" runs the eager decompositions (the
    # artifact default); "triton" binds the fused Triton kernels
    # (synapse/axon/codegen2_torch/fused_act_kernels.py) onto the model —
    # cuda device, float16/float32 tensors, same-shape swiglu pairs,
    # contiguous logits, k <= 32. All constraints raised loudly; the eager
    # path stays available per-call rules in the kernel wrappers.
    act_kernel: str = "torch"
    # Prefill masking mode of the served artifact (fleet addition, not in
    # upstream nano-vllm): True for causal decoders, False for PrefixLM
    # artifacts (bidirectional attention over the prompt region). Set by
    # LLMEngine from the artifact's serving_prefill_masking.
    prefill_causal: bool = True
    # Pipelined decode scheduler (fleet addition, not in upstream nano-vllm):
    # the engine keeps one decode step in flight and books the next one while
    # it runs — the scheduler pre-advances block allocation/positions/slots
    # before the previous step's sampled tokens exist, and the tokens are
    # consumed (readback + resolve) while the next step executes. Removes the
    # per-step .tolist() sync stall and the post-sync scheduler cost from the
    # critical path. On cuda the readback is async (pinned buffer + event);
    # other devices materialize tokens at launch and run the same
    # orchestration synchronously. Scheduling policy is preserved: prefills
    # still preempt decodes through the head-of-line probe, and pool pressure
    # defers the booking to the synchronous path (which owns preemption).
    pipelined_scheduler: bool = False

    def __post_init__(self):
        assert self.kvcache_block_size % 256 == 0
        assert self.kv_kernel in ("torch", "metal", "triton"), (
            f"kv_kernel must be 'torch', 'metal', or 'triton', "
            f"got {self.kv_kernel!r}"
        )
        assert self.cache_kernel in ("torch", "triton"), (
            f"cache_kernel must be 'torch' or 'triton', "
            f"got {self.cache_kernel!r}"
        )
        assert self.norm_kernel in ("torch", "triton"), (
            f"norm_kernel must be 'torch' or 'triton', got {self.norm_kernel!r}"
        )
        assert self.act_kernel in ("torch", "triton"), (
            f"act_kernel must be 'torch' or 'triton', got {self.act_kernel!r}"
        )
        assert 1 <= self.tensor_parallel_size <= 8
        self.hf_config = ModelConfigView(self.model_config)
        self.max_model_len = min(self.max_model_len, self.hf_config.max_position_embeddings)
