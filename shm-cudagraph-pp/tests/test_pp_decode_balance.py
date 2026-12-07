"""CPU-side scheduling tests against the vLLM installed in either container.

Run with GAN_SHM_SPSC=0 and PYTHONPATH=/work/patch_shm. No model weights or
GPU kernels are used; only the local model's config.json is read.
"""

from collections import deque
from unittest.mock import Mock
import inspect
import os
from pathlib import Path
import runpy
import sys
from types import ModuleType

import pytest
import torch

from pp_decode_balance import _configured_mode, _patch_source, install
from vllm.config import CacheConfig, ModelConfig, ParallelConfig, SchedulerConfig, VllmConfig
from vllm.sampling_params import SamplingParams
from vllm.v1.core.sched.async_scheduler import AsyncScheduler
from vllm.v1.core.sched.scheduler import Scheduler
from vllm.v1.core.single_type_kv_cache_manager import register_all_kvcache_specs
from vllm.v1.kv_cache_interface import FullAttentionSpec, KVCacheConfig, KVCacheGroupSpec
from vllm.v1.outputs import ModelRunnerOutput
from vllm.v1.request import Request, RequestStatus
from vllm.v1.structured_output import StructuredOutputManager

_ORIGINAL = Scheduler.schedule
_ORIGINAL_SOURCE = inspect.getsource(_ORIGINAL)
install()


@pytest.fixture(autouse=True)
def default_to_dynamic_mode(monkeypatch):
    monkeypatch.setattr(AsyncScheduler, "_gan_pp_decode_balance_mode", "dynamic")


def make_scheduler(capacity=8, pp=2, *, asynchronous=True, threshold=0, policy="fcfs"):
    model = ModelConfig(
        model=os.environ.get("TEST_MODEL_CONFIG", "/models/Qwen2.5-14B-Instruct"),
        dtype="float16", max_model_len=256, skip_tokenizer_init=True,
    )
    cache = CacheConfig(block_size=16, enable_prefix_caching=False)
    cache.num_gpu_blocks = 1024
    config = VllmConfig(
        model_config=model, cache_config=cache, parallel_config=ParallelConfig(),
        scheduler_config=SchedulerConfig(
            max_num_seqs=capacity, max_num_batched_tokens=256, max_model_len=256,
            enable_chunked_prefill=True, async_scheduling=asynchronous,
            is_encoder_decoder=model.is_encoder_decoder,
            long_prefill_token_threshold=threshold, policy=policy, watermark=0.0,
        ),
    )
    register_all_kvcache_specs(config)
    kv = KVCacheConfig(
        num_blocks=1024, kv_cache_tensors=[],
        kv_cache_groups=[KVCacheGroupSpec(["layer"], FullAttentionSpec(
            block_size=16, num_kv_heads=1, head_size=1, dtype=torch.float32,
        ))],
    )
    cls = AsyncScheduler if asynchronous else Scheduler
    scheduler = cls(config, kv, StructuredOutputManager(config), block_size=16)
    # Emulate PP without constructing a multi-GPU executor.
    scheduler.use_v2_model_runner = True
    scheduler.use_pp = pp > 1
    if asynchronous:
        scheduler.pp_size = pp
    return scheduler


def requests(n, prompt=1, prefix="r"):
    return [Request(f"{prefix}{i}", [1] * prompt,
                    SamplingParams(max_tokens=6, ignore_eos=True), None)
            for i in range(n)]


def finish(scheduler, output):
    ids = list(output.num_scheduled_tokens)
    scheduler.update_from_output(output, ModelRunnerOutput(
        req_ids=ids, req_id_to_index={r: i for i, r in enumerate(ids)},
        sampled_token_ids=[[1] for _ in ids], logprobs=None,
        prompt_logprobs_dict={}, pooler_output=[],
    ))


@pytest.mark.parametrize("capacity,pp,num_requests", [
    (8, 2, 8), (256, 2, 30), (32, 2, 5), (8, 4, 8), (9, 2, 9),
])
def test_uncapped_prefill_then_disjoint_decode_cohorts_and_completion(
    capacity, pp, num_requests,
):
    scheduler = make_scheduler(capacity, pp)
    reqs = requests(num_requests)
    for r in reqs:
        scheduler.add_request(r)
    pending, outputs = deque(), []
    for _ in range(100):
        out = scheduler.schedule()
        outputs.append(out)
        pending.append(out)
        if len(pending) >= pp:
            finish(scheduler, pending.popleft())
        if scheduler.get_num_unfinished_requests() == 0:
            break
    assert len(outputs[0].num_scheduled_tokens) == num_requests
    assert all(not out.num_scheduled_tokens for out in outputs[1:pp])
    cohorts = [set(out.num_scheduled_tokens) for out in outputs[pp:2 * pp]]
    assert set.union(*cohorts) == {r.request_id for r in reqs}
    assert sum(map(len, cohorts)) == num_requests
    assert all(len(out.num_scheduled_tokens) <= (num_requests + pp - 1) // pp
               for out in outputs[pp:])
    assert all(r.num_output_tokens == 6 for r in reqs)
    assert scheduler.get_num_unfinished_requests() == 0


def test_chunked_and_prompt_completing_prefills_are_not_capped():
    scheduler = make_scheduler(threshold=2)
    for r in requests(8, prompt=4):
        scheduler.add_request(r)
    assert len(scheduler.schedule().num_scheduled_tokens) == 8
    assert len(scheduler.schedule().num_scheduled_tokens) == 8


def test_prefill_requests_do_not_inflate_active_decode_limit():
    scheduler = make_scheduler(capacity=256)
    for r in requests(8):
        scheduler.add_request(r)
    prefill = scheduler.schedule()
    finish(scheduler, prefill)
    scheduler.schedule()  # PP cadence bubble.
    for r in requests(24, prompt=4, prefix="prefill"):
        scheduler.add_request(r)
    out = scheduler.schedule()
    assert len([rid for rid in out.num_scheduled_tokens if rid.startswith("r")]) == 4
    assert len([rid for rid in out.num_scheduled_tokens if rid.startswith("prefill")]) == 24


@pytest.mark.parametrize("mode,num_requests,limit", [
    ("dynamic", 2, 1), ("fixed", 2, 4),
    ("dynamic", 6, 3), ("fixed", 6, 4),
    ("dynamic", 8, 4), ("fixed", 8, 4),
])
def test_configured_decode_limit(monkeypatch, mode, num_requests, limit):
    monkeypatch.setattr(AsyncScheduler, "_gan_pp_decode_balance_mode", mode)
    scheduler = make_scheduler(capacity=8)
    for r in requests(num_requests):
        scheduler.add_request(r)
    prefill = scheduler.schedule()
    finish(scheduler, prefill)
    scheduler.schedule()  # PP cadence bubble.
    assert scheduler._get_max_num_scheduled_decodes() == limit
    assert len(scheduler.schedule().num_scheduled_tokens) == min(num_requests, limit)


def test_decode_balance_mode_rejects_invalid_value(monkeypatch):
    monkeypatch.setenv("GAN_SHM_PP_DECODE_BALANCE_MODE", "other")
    with pytest.raises(ValueError, match="dynamic.*fixed"):
        _configured_mode()


@pytest.mark.parametrize("mode,resumed_limit", [("dynamic", 1), ("fixed", 4)])
def test_waiting_decodes_respect_cap_without_blocking_fresh_prefills(
    monkeypatch, mode, resumed_limit,
):
    monkeypatch.setattr(AsyncScheduler, "_gan_pp_decode_balance_mode", mode)
    scheduler = make_scheduler()
    resumed = requests(6)
    for r in resumed:
        r.append_output_token_ids(1)
        r.num_computed_tokens = r.num_prompt_tokens
        r.status = RequestStatus.PREEMPTED
        scheduler.add_request(r)
    fresh = requests(2, prompt=4, prefix="fresh")
    for r in fresh:
        scheduler.add_request(r)
    out = scheduler.schedule()
    assert set(out.num_scheduled_tokens) == {
        r.request_id for r in resumed[:resumed_limit] + fresh
    }
    assert [r.request_id for r in scheduler.skipped_waiting] == [
        r.request_id for r in resumed[resumed_limit:]
    ]
    assert all(r.status == RequestStatus.PREEMPTED for r in resumed[resumed_limit:])


def test_priority_preemption_restores_a_selected_decode_slot():
    scheduler = make_scheduler(policy="priority")
    reqs = requests(3)
    for r in reqs:
        scheduler.add_request(r)
    prefill = scheduler.schedule()
    finish(scheduler, prefill)
    scheduler.schedule()  # PP cadence bubble.
    assert scheduler._get_max_num_scheduled_decodes() == 2
    reqs[0].priority = 10  # The already-selected first request is evicted.
    allocate = scheduler.kv_cache_manager.allocate_slots
    failed = False

    def fail_once(request, *args, **kwargs):
        nonlocal failed
        if request is reqs[1] and not failed:
            failed = True
            return None
        return allocate(request, *args, **kwargs)

    scheduler.kv_cache_manager.allocate_slots = Mock(side_effect=fail_once)
    out = scheduler.schedule()
    assert failed
    assert set(out.num_scheduled_tokens) == {reqs[1].request_id, reqs[2].request_id}
    assert reqs[0].request_id in out.preempted_req_ids


@pytest.mark.parametrize("asynchronous,mrv2,pp", [(True, True, 1), (True, False, 2), (False, True, 2)])
def test_pp1_mrv1_and_synchronous_scheduling_keep_full_decode_capacity(asynchronous, mrv2, pp):
    scheduler = make_scheduler(asynchronous=asynchronous, pp=pp)
    scheduler.use_v2_model_runner = mrv2
    assert scheduler._get_max_num_scheduled_decodes() == 8
    for r in requests(8):
        r.append_output_token_ids(1)
        r.num_computed_tokens = r.num_prompt_tokens
        scheduler.add_request(r)
    assert len(scheduler.schedule().num_scheduled_tokens) == 8


def test_install_is_idempotent_and_rejects_unknown_source():
    installed = Scheduler.schedule
    install()
    assert Scheduler.schedule is installed
    with pytest.raises(RuntimeError, match="unsupported Scheduler.schedule"):
        _patch_source(_ORIGINAL_SOURCE + "# unknown build\n")


def test_baseline_without_patch_keeps_original_large_cohort(monkeypatch):
    monkeypatch.setattr(Scheduler, "schedule", _ORIGINAL)
    scheduler = make_scheduler()
    for r in requests(8):
        scheduler.add_request(r)
    prefill = scheduler.schedule()
    scheduler.schedule()
    finish(scheduler, prefill)
    assert len(scheduler.schedule().num_scheduled_tokens) == 8


@pytest.mark.parametrize("enabled", ["0", "1"])
def test_startup_switch_controls_installation(monkeypatch, enabled):
    patch = ModuleType("pp_decode_balance")
    patch.install = Mock()
    monkeypatch.setitem(sys.modules, "pp_decode_balance", patch)
    monkeypatch.setitem(sys.modules, "shm_transport", ModuleType("shm_transport"))
    monkeypatch.setenv("GAN_SHM_SPSC", "1")
    monkeypatch.setenv("GAN_SHM_PP_DECODE_BALANCE", enabled)
    monkeypatch.setattr(sys, "argv", ["vllm"])
    runpy.run_path(str(Path(__file__).parents[1] / "patch_shm/sitecustomize.py"))
    assert patch.install.call_count == int(enabled)


def test_incompatible_patch_aborts_startup_instead_of_silent_fallback(monkeypatch):
    patch = ModuleType("pp_decode_balance")
    patch.install = Mock(side_effect=RuntimeError("unknown source"))
    monkeypatch.setitem(sys.modules, "pp_decode_balance", patch)
    monkeypatch.setenv("GAN_SHM_SPSC", "1")
    monkeypatch.setenv("GAN_SHM_PP_DECODE_BALANCE", "1")
    monkeypatch.setattr(sys, "argv", ["vllm"])
    with pytest.raises(SystemExit, match="GAN_SHM_PP_DECODE_BALANCE failed"):
        runpy.run_path(str(Path(__file__).parents[1] / "patch_shm/sitecustomize.py"))
