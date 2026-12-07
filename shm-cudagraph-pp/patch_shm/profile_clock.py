"""Opt-in copy/synchronize anchors at the boundaries of ROCm profiling.

These anchors diagnose the CPU/GPU timestamp conversion; they do not change
communication or timestamps. tools/repair_rocm_trace_clock.py writes a corrected
copy afterward, retaining an explicit uncertainty interval.
"""

from functools import wraps
import time


def record_probes(phase):
    import torch
    from torch.profiler import record_function

    if not torch.version.hip:
        raise RuntimeError("GAN_SHM_PROFILE_CLOCK_PROBE requires ROCm")
    with torch.inference_mode():
        source = torch.empty(65536, dtype=torch.uint8, pin_memory=True)
        target = torch.empty_like(source, device="cuda")
        done = torch.cuda.Event()
        for i in range(8):
            with record_function(f"CLOCK_PROBE::{phase}::{i}"):
                target.copy_(source, non_blocking=True)
                done.record()
                done.synchronize()
    if phase == "stop":
        # Keep the tail inside the collector's window even when GPU records
        # are shifted by several milliseconds. Outside the inference loop.
        time.sleep(0.02)


def wrap_profile(original, probe=record_probes):
    @wraps(original)
    def profile(self, is_start=True, *args, **kwargs):
        if not is_start:
            probe("stop")
        result = original(self, is_start, *args, **kwargs)
        if is_start:
            probe("start")
        return result
    profile.gan_clock_probe = True
    return profile


def install():
    from vllm.v1.worker.gpu_worker import Worker

    if not getattr(Worker.profile, "gan_clock_probe", False):
        Worker.profile = wrap_profile(Worker.profile)
