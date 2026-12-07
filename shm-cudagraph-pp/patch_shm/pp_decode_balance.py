# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Adapt vllm-project/vllm#57433 (795766d) to this project's vLLM 0.27.1.

Apply a decode-only cohort cap based on resident decodes to the installed
schedule function in memory. Container files and the SHM data plane are untouched.
"""

import hashlib
import inspect
import linecache
import os
import sys
import textwrap

_SCHEDULE_SHA256 = "2ca842f13a45aec8ae61a656765f27aa42194799427110d76f1d3634e2e65121"
_ASYNC_SHA256 = "e586a0ef3c6778be56a93e7f9bb712d4de9de6e7d7fe7e3e1d51dae83ecfc508"


def _insert(source, anchor, addition, *, before=False, count=1):
    lines = source.splitlines(keepends=True)
    matches = [i for i, line in enumerate(lines) if line.strip() == anchor]
    if len(matches) != count:
        raise RuntimeError(f"decode balance: expected {count} occurrences of {anchor!r}")
    for i in reversed(matches):
        indent = lines[i][:len(lines[i]) - len(lines[i].lstrip())]
        block = textwrap.indent(textwrap.dedent(addition).strip() + "\n", indent)
        index = i if before else i + 1
        lines[index:index] = [block]
    return "".join(lines)


def _patch_source(source):
    source = textwrap.dedent(source)
    if hashlib.sha256(source.encode()).hexdigest() != _SCHEDULE_SHA256:
        raise RuntimeError(
            "decode balance: unsupported Scheduler.schedule source; "
            "review the #57433 backport before enabling it on this vLLM build"
        )
    source = _insert(source, "preempted_reqs: list[Request] = []", """
        scheduled_decode_req_ids: set[str] = set()
        max_num_scheduled_decodes = self._get_max_num_scheduled_decodes()
    """)
    source = _insert(source, "# Schedule newly needed KV blocks for the request.", """
        is_decode = request.num_computed_tokens >= request.num_prompt_tokens
        if is_decode and len(scheduled_decode_req_ids) >= max_num_scheduled_decodes:
            req_index += 1
            continue
    """, before=True)
    source = _insert(source, "scheduled_running_reqs.remove(preempted_req)", """
        scheduled_decode_req_ids.discard(preempted_req_id)
    """)
    source = _insert(source, "num_scheduled_tokens[request_id] = num_new_tokens", """
        if is_decode:
            scheduled_decode_req_ids.add(request_id)
    """, count=2)
    source = _insert(source, "# During async KV load, no forward pass is run yet.", """
        is_decode = (
            not load_kv_async
            and num_computed_tokens >= request.num_prompt_tokens
        )
        if is_decode and len(scheduled_decode_req_ids) >= max_num_scheduled_decodes:
            request_queue.pop_request()
            step_skipped_waiting.prepend_request(request)
            continue
    """, before=True)
    return _insert(source, "assert len(self.running) <= self.max_num_running_reqs", """
        assert len(scheduled_decode_req_ids) <= max_num_scheduled_decodes
    """, before=True)


def _base_limit(self):
    return self.max_num_running_reqs


def _configured_mode():
    mode = os.environ.get("GAN_SHM_PP_DECODE_BALANCE_MODE", "dynamic")
    if mode not in ("dynamic", "fixed"):
        raise ValueError(
            "GAN_SHM_PP_DECODE_BALANCE_MODE must be 'dynamic' or 'fixed'"
        )
    return mode


def _async_limit(self):
    if not self.use_v2_model_runner or not self.use_pp:
        return self.max_num_running_reqs
    if self._gan_pp_decode_balance_mode == "fixed":
        return (self.max_num_running_reqs + self.pp_size - 1) // self.pp_size
    # Include decodes temporarily ineligible under the PP step cadence. Counting
    # only eligible decodes would halve the remaining cohort again next step.
    active_decodes = sum(
        request.num_computed_tokens >= request.num_prompt_tokens
        for request in self.running
    )
    return max(1, (active_decodes + self.pp_size - 1) // self.pp_size)


def install():
    """Install once per interpreter, before EngineCore creates its scheduler."""
    mode = _configured_mode()
    from vllm.v1.core.sched import async_scheduler, scheduler

    base = scheduler.Scheduler
    async_cls = async_scheduler.AsyncScheduler
    original = base.schedule
    if getattr(original, "_gan_pp_decode_balance", False):
        return
    if hasattr(base, "_get_max_num_scheduled_decodes") or hasattr(
        async_cls, "_get_max_num_scheduled_decodes"
    ):
        raise RuntimeError("decode balance: scheduler already has a decode-cap hook")
    async_source = inspect.getsource(async_scheduler)
    if hashlib.sha256(async_source.encode()).hexdigest() != _ASYNC_SHA256:
        raise RuntimeError("decode balance: unsupported AsyncScheduler source")
    if "schedule" in async_cls.__dict__:
        raise RuntimeError("decode balance: AsyncScheduler overrides schedule")

    source = _patch_source(inspect.getsource(original))
    filename = "<GAN_SHM_PP_DECODE_BALANCE:Scheduler.schedule>"
    namespace = {}
    # Keep the original module globals: schedule uses its existing enums,
    # output types, profiling helpers and KV-cache implementation.
    exec(compile(source, filename, "exec"), original.__globals__, namespace)
    replacement = namespace["schedule"]
    replacement.__module__ = original.__module__
    replacement.__qualname__ = original.__qualname__
    replacement._gan_pp_decode_balance = True
    linecache.cache[filename] = (len(source), None, source.splitlines(True), filename)

    base._get_max_num_scheduled_decodes = _base_limit
    async_cls._get_max_num_scheduled_decodes = _async_limit
    async_cls._gan_pp_decode_balance_mode = mode
    base.schedule = replacement
    print(f"GAN_SHM_PP_DECODE_BALANCE loaded: {mode} vLLM PR #57433", file=sys.stderr,
          flush=True)
