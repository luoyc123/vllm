#!/usr/bin/env python3
"""Check CPU/GPU trace alignment using tiny copies followed by event syncs."""

import argparse
import json
from pathlib import Path
import sys
import time

import torch
from torch.profiler import ProfilerActivity, profile

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "patch_shm"))
from profile_clock import record_probes


def check(trace):
    events = trace["traceEvents"]
    ranges = [event for event in events
              if event.get("cat") == "user_annotation" and
              event.get("name", "").startswith("CLOCK_PROBE::")]
    runtime = [event for event in events if event.get("cat") == "cuda_runtime"
               and event.get("name") == "hipMemcpyAsync"]
    gpu = {event.get("args", {}).get("correlation"): event for event in events
           if event.get("cat") == "gpu_memcpy"}
    bounds = []
    for region in ranges:
        calls = [event for event in runtime
                 if region["ts"] <= event["ts"] < region["ts"] + region["dur"]]
        if len(calls) != 1:
            raise RuntimeError("Expected exactly one HIP async copy per probe range")
        copy = gpu.get(calls[0]["args"]["correlation"])
        if copy is None:
            continue
        bounds.append((calls[0]["ts"] - copy["ts"],
                       region["ts"] + region["dur"] - copy["ts"] - copy["dur"]))
    if len(bounds) < 8:
        raise RuntimeError(
            f"Only {len(bounds)} probe GPU copies were captured out of {len(ranges)}; "
            "alignment cannot be validated (GPU activities may have been dropped)")
    lower, upper = max(v[0] for v in bounds), min(v[1] for v in bounds)
    # Exported timestamps and CPU callbacks have finite precision.
    valid = lower <= 2.0 and upper >= -2.0
    return {"copies": len(bounds), "feasible_shift_us": [lower, upper],
            "causally_aligned_with_2us_tolerance": valid}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Choose a new output file")
    if not torch.version.hip:
        parser.error("This diagnostic is for the ROCm trace backend")
    source = torch.empty(65536, dtype=torch.uint8, pin_memory=True)
    target = torch.empty_like(source, device="cuda")
    done = torch.cuda.Event()
    target.copy_(source, non_blocking=True)
    target.zero_()
    done.record()
    done.synchronize()
    with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as capture:
        record_probes("start")
        time.sleep(0.02)
        record_probes("stop")
    capture.export_chrome_trace(str(args.output))
    with args.output.open() as file:
        report = check(json.load(file))
    print(json.dumps(report, indent=2))
    if not report["causally_aligned_with_2us_tolerance"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
