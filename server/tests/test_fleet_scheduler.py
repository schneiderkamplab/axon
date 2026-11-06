"""Fleet engine bookkeeping tests: the vendored nano-vllm scheduler core.

Exercises the vendored scheduler/block_manager/sequence standalone — no model,
no tensors: prefill→decode cycling, chunked prefill budgets, prefix-cache
block sharing, and preemption when the block pool runs out.
"""

from __future__ import annotations

import pytest

from server.fleet.config import Config
from server.fleet.engine import Sequence, SequenceStatus, Scheduler
from server.fleet.sampling_params import SamplingParams

MODEL_CONFIG = {
    "num_key_value_heads": 8,
    "num_hidden_layers": 2,
    "max_position_embeddings": 4096,
    "torch_dtype": "float16",
}


def make_config(num_blocks: int = 16, max_batched: int = 4096, eos: int = -1) -> Config:
    return Config(
        model_config=MODEL_CONFIG,
        num_kvcache_blocks=num_blocks,
        max_num_batched_tokens=max_batched,
        eos=eos,
    )


def test_prefill_then_decode_cycle_finishes_at_max_tokens() -> None:
    scheduler = Scheduler(make_config())
    seq = Sequence(list(range(10)), SamplingParams(temperature=1.0, max_tokens=3))
    scheduler.add(seq)

    seqs, is_prefill = scheduler.schedule()
    assert is_prefill and seqs == [seq]
    assert seq.num_scheduled_tokens == 10  # whole prompt in one prefill
    scheduler.postprocess(seqs, [99], True)
    assert seq.status == SequenceStatus.RUNNING
    assert seq.completion_token_ids == [99]

    for step in range(2):
        seqs, is_prefill = scheduler.schedule()
        assert not is_prefill and seqs == [seq]
        assert seq.num_scheduled_tokens == 1
        scheduler.postprocess(seqs, [100 + step], False)
    assert seq.is_finished
    assert seq.completion_token_ids == [99, 100, 101]
    assert scheduler.is_finished()
    # Blocks are released on finish; the pool is fully free again.
    assert len(scheduler.block_manager.free_block_ids) == 16


def test_prefill_respects_token_budget_chunked() -> None:
    scheduler = Scheduler(make_config(max_batched=100))
    seq = Sequence(list(range(300)), SamplingParams(temperature=1.0, max_tokens=2))
    scheduler.add(seq)

    seqs, is_prefill = scheduler.schedule()
    assert is_prefill
    assert seq.num_scheduled_tokens == 100
    scheduler.postprocess(seqs, [123], True)  # incomplete: token not appended
    assert seq.completion_token_ids == []

    while True:
        seqs, is_prefill = scheduler.schedule()
        if not is_prefill:
            break
        scheduler.postprocess(seqs, [124], True)
    assert seq.num_cached_tokens == seq.num_prompt_tokens
    # The final prefill chunk's sampled token is the first completion token.
    assert seq.completion_token_ids == [124]


def test_prefix_cache_shares_blocks_between_sequences() -> None:
    scheduler = Scheduler(make_config(num_blocks=8))
    shared = list(range(512))  # exactly two full 256-token blocks
    a = Sequence(shared + [900, 901], SamplingParams(max_tokens=1))
    scheduler.add(a)
    seqs, _ = scheduler.schedule()
    a_blocks = list(a.block_table)  # deallocate on finish clears the table
    scheduler.postprocess(seqs, [950], True)
    assert a.is_finished

    b = Sequence(shared + [800, 801], SamplingParams(max_tokens=1))
    scheduler.add(b)
    seqs, is_prefill = scheduler.schedule()
    assert is_prefill
    # The two shared blocks hit the prefix cache: only the tail is scheduled.
    assert b.num_cached_tokens == 512
    assert b.num_scheduled_tokens == 2
    # b reuses a's block ids for the shared prefix (refcounted, not copied).
    assert b.block_table[:2] == a_blocks[:2]
    scheduler.postprocess(seqs, [960], True)
    assert b.is_finished
    # After both finish, the shared blocks return to the free pool exactly once.
    assert len(scheduler.block_manager.free_block_ids) == 8


def test_decode_preempts_when_block_pool_exhausted() -> None:
    # Two 256-token prompts = one block each; a 2-block pool fits both prefills
    # but not the extra block the first decode step needs.
    scheduler = Scheduler(make_config(num_blocks=2))
    a = Sequence(list(range(256)), SamplingParams(max_tokens=4))
    b = Sequence(list(range(256)), SamplingParams(max_tokens=4))
    scheduler.add(a)
    scheduler.add(b)
    seqs, is_prefill = scheduler.schedule()
    assert is_prefill and [s.seq_id for s in seqs] == [a.seq_id, b.seq_id]
    scheduler.postprocess(seqs, [10, 20], True)

    seqs, is_prefill = scheduler.schedule()
    assert not is_prefill
    # b was preempted (least-recently-used pop) to free a block for a's decode.
    assert [s.seq_id for s in seqs] == [a.seq_id]
    assert b.status == SequenceStatus.WAITING
    assert b.block_table == []
    assert a.status == SequenceStatus.RUNNING
    scheduler.postprocess(seqs, [11], False)
    # a holds both blocks now; finishing it releases them for b's recompute.
    while not scheduler.is_finished():
        seqs, is_prefill = scheduler.schedule()
        scheduler.postprocess(seqs, [12], is_prefill)
    assert a.is_finished and b.is_finished


def test_config_view_maps_model_config_dict() -> None:
    import torch

    config = make_config()
    assert config.hf_config.num_key_value_heads == 8
    assert config.hf_config.max_position_embeddings == 4096
    assert config.hf_config.dtype is torch.float16
    with pytest.raises(AttributeError):
        _ = config.hf_config.nonexistent_field


def test_abort_drops_running_and_waiting_sequences_and_frees_blocks() -> None:
    scheduler = Scheduler(make_config(num_blocks=8))
    a = Sequence(list(range(10)), SamplingParams(temperature=1.0, max_tokens=8))
    b = Sequence(list(range(10)), SamplingParams(temperature=1.0, max_tokens=8))
    scheduler.add(a)
    scheduler.add(b)
    seqs, is_prefill = scheduler.schedule()
    assert seqs == [a, b] and is_prefill
    assert len(scheduler.block_manager.used_block_ids) == 2  # one block per seq

    assert scheduler.abort(a.seq_id) is not None
    assert list(scheduler.running) == [b]
    assert len(scheduler.block_manager.used_block_ids) == 1  # a's block released

    # Scheduling continues for the survivor only.
    seqs, is_prefill = scheduler.schedule()
    assert seqs == [b] and not is_prefill
    scheduler.postprocess(seqs, [42], is_prefill)

    # A waiting sequence aborts before ever being scheduled.
    c = Sequence(list(range(5)), SamplingParams(temperature=1.0, max_tokens=2))
    scheduler.add(c)
    assert scheduler.abort(c.seq_id) is not None
    assert list(scheduler.waiting) == []
    assert scheduler.abort(999) is None
    assert not scheduler.is_finished()  # b is still decoding


def _prefixlm_config(num_blocks: int = 16, max_batched: int = 4096) -> Config:
    return Config(
        model_config=MODEL_CONFIG,
        prefill_causal=False,
        num_kvcache_blocks=num_blocks,
        max_num_batched_tokens=max_batched,
    )


def test_prefixlm_scheduler_rejects_chunked_prefill() -> None:
    # A prompt longer than the token budget cannot be split for a non-causal
    # model: an earlier prompt chunk's KV depends on later prompt tokens that
    # are not in the cache yet. Fail loudly instead of computing wrong KV.
    scheduler = Scheduler(_prefixlm_config(max_batched=100))
    seq = Sequence(list(range(300)), SamplingParams(temperature=1.0, max_tokens=2))
    scheduler.add(seq)
    with pytest.raises(ValueError, match="cannot chunk prefill"):
        scheduler.schedule()


def test_prefixlm_scheduler_still_schedules_whole_prompts() -> None:
    # Whole prompts that fit are scheduled normally (the guard only fires on
    # actual chunking), and later sequences in the same step defer whole.
    scheduler = Scheduler(_prefixlm_config(max_batched=100))
    a = Sequence(list(range(100)), SamplingParams(temperature=1.0, max_tokens=2))
    b = Sequence(list(range(50)), SamplingParams(temperature=1.0, max_tokens=2))
    scheduler.add(a)
    scheduler.add(b)
    seqs, is_prefill = scheduler.schedule()
    assert is_prefill and seqs == [a]
    assert a.num_scheduled_tokens == 100
    scheduler.postprocess(seqs, [7], True)
    assert a.status == SequenceStatus.RUNNING
    seqs, is_prefill = scheduler.schedule()
    assert is_prefill and seqs == [b]
    assert b.num_scheduled_tokens == 50


def test_prefixlm_block_manager_never_shares_prefix_blocks() -> None:
    # Without prefix caching, two identical prompts allocate independent
    # blocks: partial-prefix reuse would be invalid (a prompt token's KV
    # depends on the whole prompt).
    scheduler = Scheduler(_prefixlm_config(num_blocks=8))
    shared = list(range(512))
    a = Sequence(shared + [900, 901], SamplingParams(max_tokens=1))
    scheduler.add(a)
    seqs, _ = scheduler.schedule()
    scheduler.postprocess(seqs, [950], True)
    assert a.is_finished

    b = Sequence(shared + [800, 801], SamplingParams(max_tokens=1))
    scheduler.add(b)
    seqs, is_prefill = scheduler.schedule()
    assert is_prefill
    # No cache hit: the whole prompt is scheduled into fresh blocks.
    assert b.num_cached_tokens == 0
    assert b.num_scheduled_tokens == 514
    assert len(b.block_table) == 3  # 514 tokens, block size 256
    scheduler.postprocess(seqs, [960], True)
    assert b.is_finished
    # Both sequences' blocks return to the free pool exactly once (no shared
    # refcounts linger from a would-be prefix hit).
    assert len(scheduler.block_manager.free_block_ids) == 8


# ── pipelined scheduling: booking + lagged resolve ─────────────────────────


def _running_seq(scheduler: Scheduler, prompt_len: int, max_tokens: int = 8) -> Sequence:
    """Drive one sequence through prefill so it lands in ``running``."""
    seq = Sequence(list(range(prompt_len)), SamplingParams(temperature=1.0, max_tokens=max_tokens))
    scheduler.add(seq)
    seqs, is_prefill = scheduler.schedule()
    assert is_prefill
    scheduler.postprocess(seqs, [900], True)  # completion token appended
    assert seq in scheduler.running
    return seq


def test_book_next_anticipates_the_resolve_append() -> None:
    scheduler = Scheduler(make_config())
    seq = _running_seq(scheduler, prompt_len=10)  # num_tokens = 11 after append
    booking = scheduler.book_next(pending_append=True)
    assert booking is not None
    # The booked step processes the token the in-flight step's resolve will
    # append: N = 12, position 11, context 12, KV slot 11 of block 0.
    assert booking["seqs"] == [seq]
    assert booking["lens"] == [12]
    assert booking["positions"] == [11]
    assert booking["slots"] == [seq.block_table[0] * 256 + 11]
    assert booking["bt_rows"] == [list(seq.block_table)]
    assert seq.is_prefill is False
    # No per-step counter was touched: the resolve owns them.
    assert seq.num_scheduled_tokens == 0
    assert seq.num_cached_tokens == seq.num_prompt_tokens


def test_book_next_without_pending_append_uses_current_length() -> None:
    scheduler = Scheduler(make_config())
    seq = _running_seq(scheduler, prompt_len=10)
    booking = scheduler.book_next(pending_append=False)
    assert booking is not None
    # The append already happened (sync fill / retry): N = 11.
    assert booking["lens"] == [11]
    assert booking["positions"] == [10]
    assert booking["slots"] == [seq.block_table[0] * 256 + 10]


def test_book_next_allocates_the_block_the_anticipated_kv_write_needs() -> None:
    scheduler = Scheduler(make_config(num_blocks=4))
    seq = _running_seq(scheduler, prompt_len=255)  # prompt fills one block; append -> 256 tokens
    assert len(seq.block_table) == 1
    booking = scheduler.book_next(pending_append=True)
    assert booking is not None
    # N = 257: 257 % 256 == 1 — the anticipated token starts a new block, so
    # the booking allocated it up front.
    assert len(seq.block_table) == 2
    assert booking["lens"] == [257]
    assert booking["slots"] == [seq.block_table[1] * 256 + 0]
    # Same booking without the pending append must NOT allocate: N = 256.
    scheduler.block_manager.unappend(seq)
    booking = scheduler.book_next(pending_append=False)
    assert booking is not None
    assert len(seq.block_table) == 1
    assert booking["slots"] == [seq.block_table[0] * 256 + 255]


def test_book_next_rolls_back_and_defers_under_pool_pressure() -> None:
    # Two running sequences both crossing into a new block, one free block:
    # the first booking takes it, the second cannot -> the whole pass rolls
    # back and defers to the synchronous path (which owns preemption).
    scheduler = Scheduler(make_config(num_blocks=3))
    a = _running_seq(scheduler, prompt_len=255)
    b = _running_seq(scheduler, prompt_len=255)
    assert len(scheduler.block_manager.free_block_ids) == 1
    booking = scheduler.book_next(pending_append=True)
    assert booking is None
    assert len(a.block_table) == 1 and len(b.block_table) == 1
    assert len(scheduler.block_manager.free_block_ids) == 1  # rolled back, not leaked


def test_book_next_yields_to_an_admissible_prefill() -> None:
    scheduler = Scheduler(make_config())
    _running_seq(scheduler, prompt_len=10)
    waiting = Sequence(list(range(5)), SamplingParams(max_tokens=2))
    scheduler.add(waiting)
    # Prefill priority: schedule() would run the waiting prompt, so the
    # booking declines and the next tick runs the synchronous path.
    assert scheduler.book_next(pending_append=True) is None
    # With the head inadmissible (no free blocks for its prompt), the
    # schedule() policy falls through to decode — so does the booking.
    scheduler.block_manager.free_block_ids.clear()
    try:
        assert scheduler.book_next(pending_append=True) is not None
    finally:
        scheduler.block_manager.free_block_ids.extend(
            b.block_id for b in scheduler.block_manager.blocks if b.ref_count == 0
        )


def test_book_next_caps_at_max_num_seqs() -> None:
    scheduler = Scheduler(make_config())
    scheduler.max_num_seqs = 2
    a = _running_seq(scheduler, prompt_len=1)
    b = _running_seq(scheduler, prompt_len=2)
    c = _running_seq(scheduler, prompt_len=3)
    booking = scheduler.book_next(pending_append=True)
    assert booking is not None
    assert booking["seqs"] == [a, b, c][:2]
    assert booking["n"] == 2


def test_resolve_decoded_appends_finishes_and_frees_exactly_once() -> None:
    scheduler = Scheduler(make_config(eos=7))
    seq = _running_seq(scheduler, prompt_len=10, max_tokens=2)
    finished, new_tokens = scheduler.resolve_decoded([seq], [7])  # EOS
    assert new_tokens == [(seq.seq_id, 7)]
    assert finished == [(seq.seq_id, [900, 7])]
    assert seq.is_finished
    assert seq not in scheduler.running
    assert len(scheduler.block_manager.free_block_ids) == 16  # blocks released
    # Resolving the same row again (the next batch still carries it booked)
    # must not re-append or re-deallocate.
    finished2, new_tokens2 = scheduler.resolve_decoded([seq], [7])
    assert finished2 == [] and new_tokens2 == []
    assert seq.completion_token_ids == [900, 7]
    assert len(scheduler.block_manager.free_block_ids) == 16


def test_abort_with_deferred_dealloc_releases_blocks_at_resolve() -> None:
    scheduler = Scheduler(make_config())
    seq = _running_seq(scheduler, prompt_len=10, max_tokens=8)
    blocks = list(seq.block_table)
    # The in-flight step is still writing this sequence's KV: abort removes
    # and finishes it but leaves the blocks allocated.
    assert scheduler.abort(seq.seq_id, defer_dealloc=True) is seq
    assert seq.is_finished and seq not in scheduler.running
    assert seq.block_table == blocks
    assert len(scheduler.block_manager.used_block_ids) == 1
    # The resolve (readback event fired) releases them.
    scheduler.resolve_decoded([seq], [123])  # token discarded
    assert seq.block_table == []
    assert len(scheduler.block_manager.used_block_ids) == 0
    assert scheduler.is_finished()
