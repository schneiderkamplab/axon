"""Pipelined fleet scheduler tests: pre-advanced booking + lagged resolve.

Exercises the ``pipelined_scheduler`` engine loop on CPU — the orchestration
(booking ahead of the sampled tokens, one-step-lagged resolve, deferred abort
deallocation, pressure deferral) is device-neutral; cuda adds the async pinned
readback on top of the same tick structure. Parity with the synchronous path
is the contract: identical greedy chains, identical finish accounting.
"""

from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")

from server.fleet.engine import LLMEngine
from server.fleet.sampling_params import SamplingParams
from server.tests.test_fleet_runner import MODEL_CONFIG, MockContextModel

VOCAB = 8
EOS = 5


def make_engine(pipelined: bool, **kwargs) -> LLMEngine:
    model = MockContextModel(vocab=VOCAB)
    return LLMEngine(
        model,
        model_config=dict(MODEL_CONFIG),
        eos=EOS,
        pipelined_scheduler=pipelined,
        **kwargs,
    )


def run_engine(engine: LLMEngine, prompts, max_tokens: int) -> list[list[int]]:
    for prompt in prompts:
        engine.add_request(list(prompt), SamplingParams(temperature=0.0, max_tokens=max_tokens))
    finished: list[list[int]] = []
    while not engine.is_finished():
        outputs, _, _ = engine.step_stream()
        finished.extend(token_ids for _, token_ids in outputs)
    return sorted(finished)


def test_pipelined_tick_shape_books_during_the_flight() -> None:
    engine = make_engine(pipelined=True)
    seq = engine.add_request([0], SamplingParams(temperature=0.0, max_tokens=4))
    # Tick 1 is the synchronous fill: prefill resolves inline, decode-1
    # launches, decode-2 is booked while decode-1 is "in flight".
    outputs, new_tokens, num_tokens = engine.step_stream()
    assert new_tokens == [(seq.seq_id, 1)]  # the prefill's sample
    assert num_tokens == 1
    assert engine._inflight is not None and engine._inflight["seqs"] == [seq]
    assert engine._booked is not None
    # Each later tick resolves the previous launch and launches the booked one.
    chains = []
    while not engine.is_finished():
        outputs, new_tokens, num_tokens = engine.step_stream()
        chains.append([token for _, token in new_tokens])
        assert num_tokens == -1
    assert chains == [[2], [3], [4]]  # one decode token per tick, in order
    assert seq.completion_token_ids == [1, 2, 3, 4]
    assert seq.is_finished
    assert engine._inflight is None and engine._booked is None


def test_pipelined_matches_synchronous_greedy_outputs() -> None:
    prompts = ([0], [3], [1, 1])
    for max_tokens in (1, 4, 9):  # 9 runs into EOS (5): consumed, counted
        sync = run_engine(make_engine(pipelined=False), prompts, max_tokens)
        pipe = run_engine(make_engine(pipelined=True), prompts, max_tokens)
        assert pipe == sync


def test_pipelined_concurrent_streams_batch_and_match_solo() -> None:
    prompts = ([0], [3], [6], [2, 2])
    solo = [run_engine(make_engine(pipelined=True), [p], 4)[0] for p in prompts]
    batched = run_engine(make_engine(pipelined=True), prompts, 4)
    assert batched == sorted(solo)


def test_pipelined_zero_token_budget_never_reaches_decode() -> None:
    engine = make_engine(pipelined=True)
    seq = engine.add_request([0], SamplingParams(temperature=0.0, max_tokens=0))
    outputs, new_tokens, _ = engine.step_stream()
    # The prefill appends its sample, the budget check finishes the sequence
    # immediately, and nothing is booked or launched.
    assert outputs == [(seq.seq_id, [1])]
    assert new_tokens == [(seq.seq_id, 1)]
    assert engine._inflight is None and engine._booked is None
    assert engine.is_finished()


def test_pipelined_abort_mid_flight_defers_deallocation_to_the_resolve() -> None:
    engine = make_engine(pipelined=True)
    seq = engine.add_request([0], SamplingParams(temperature=0.0, max_tokens=64))
    engine.step_stream()  # prefill + decode-1 in flight
    assert engine._inflight is not None
    blocks = list(seq.block_table)
    # The abort drains before the next tick: the sequence is inside the
    # in-flight step, so its deallocation must wait for the resolve.
    assert engine.abort(seq.seq_id) is True
    assert seq.is_finished and seq not in engine.scheduler.running
    assert seq.block_table == blocks  # deferred: still allocated
    assert len(engine.scheduler.block_manager.used_block_ids) >= 1
    outputs, new_tokens, _ = engine.step_stream()  # resolve: discard + release
    assert outputs == [] and new_tokens == []
    assert seq.block_table == []
    assert len(engine.scheduler.block_manager.used_block_ids) == 0
    assert engine.is_finished()
    assert engine._inflight is None and engine._booked is None


def test_pipelined_pool_pressure_defers_to_the_synchronous_path() -> None:
    # Two ~full-block prompts, three blocks: after both prefills only one
    # block is free, and each sequence's second decode step needs one. The
    # end-of-tick booking rolls back and defers; the retry after the resolve
    # rolls back too; the synchronous path then preempts b (its contract), a
    # runs to EOS, and b recomputes from scratch — chain unbroken.
    engine = make_engine(pipelined=True, num_kvcache_blocks=3)
    a = engine.add_request(list(range(255)), SamplingParams(temperature=0.0, max_tokens=16))
    b = engine.add_request(list(range(1, 256)), SamplingParams(temperature=0.0, max_tokens=16))
    # Tick 1: prefill both, decode-1 launches; the end-of-tick booking needs
    # two blocks and has one -> rolled back, nothing booked.
    engine.step_stream()
    assert engine._booked is None and engine._inflight is not None
    # Tick 2: decode-1 resolves (both grow); the retry booking rolls back again.
    engine.step_stream()
    assert engine._inflight is None and engine._booked is None
    assert a.completion_token_ids == [7, 0] and b.completion_token_ids == [0, 1]
    # The synchronous path takes over: a decodes to EOS, b is preempted and
    # later recomputed, finishing with the same favored chain.
    while not engine.is_finished():
        engine.step_stream()
    assert a.is_finished and b.is_finished
    assert a.completion_token_ids == [7, 0, 1, 2, 3, 4, 5]  # 5 = EOS
    assert b.completion_token_ids == [0, 1, 2, 3, 4, 5]
    assert len(engine.scheduler.block_manager.free_block_ids) == 3
