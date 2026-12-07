#!/usr/bin/env python3
"""Audit/approximately align ROCTracer traces using copy/synchronize anchors.

Explicit CLOCK_PROBE scopes are preferred. For historical traces, event identity
is not exported by ROCTracer: using native-publisher chains instead requires the
explicit --shm-native-publisher assertion and the unchanged publisher protocol.
No kernel-to-kernel gap or NCCL timing is used as an alignment target.
"""

import argparse
import gzip
import io
import json
from pathlib import Path
import statistics


GPU_CATEGORIES = {"kernel", "gpu_memcpy", "gpu_memset", "gpu_user_annotation"}


def read_trace(path):
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt", encoding="utf-8") as file:
        trace = json.load(file)
    if not trace.get("roctracer_version"):
        raise ValueError("Expected an AMD ROCTracer trace, not a CUDA/SDK trace")
    if "gan_shm_clock_repair" in trace:
        raise ValueError("This trace has already been repaired")
    return trace


def find_chains(events, slack_us=0.0):
    runtime = {}
    copies = {}
    for event in events:
        correlation = event.get("args", {}).get("correlation")
        if correlation is None:
            continue
        if event.get("cat") == "cuda_runtime":
            if correlation in runtime:
                raise ValueError("Duplicate runtime correlation IDs")
            runtime[correlation] = event
        elif event.get("cat") == "gpu_memcpy":
            if correlation in copies:
                raise ValueError("Duplicate GPU-copy correlation IDs")
            copies[correlation] = event

    chains = []
    for correlation, copy in runtime.items():
        args = copy.get("args", {})
        if copy["name"] != "hipMemcpyAsync" or str(args.get("kind")) not in {"1", "2"}:
            continue
        record = runtime.get(correlation + 1, {})
        sync = runtime.get(correlation + 2, {})
        gpu = copies.get(correlation)
        if not gpu or record.get("name") != "hipEventRecord" or \
                sync.get("name") != "hipEventSynchronize":
            continue
        if not (copy["pid"] == record["pid"] == sync["pid"] and
                copy["tid"] == record["tid"]):
            continue
        if str(args.get("bytes")) != str(gpu.get("args", {}).get("bytes")):
            continue
        if sync["ts"] + slack_us < record["ts"] + record["dur"]:
            continue
        chains.append({
            "correlation": correlation,
            "kind": str(args["kind"]),
            "bytes": int(args["bytes"]),
            "cpu_copy_start_us": copy["ts"],
            "cpu_sync_end_us": sync["ts"] + sync["dur"],
            "gpu_copy_start_us": gpu["ts"],
            "gpu_copy_end_us": gpu["ts"] + gpu["dur"],
            "lower_us": copy["ts"] - gpu["ts"] - slack_us,
            "upper_us": sync["ts"] + sync["dur"] - gpu["ts"] - gpu["dur"] + slack_us,
        })
    return sorted(chains, key=lambda chain: chain["cpu_copy_start_us"])


def find_probe_chains(events):
    regions = sorted((event for event in events
                      if event.get("cat") == "user_annotation" and
                      event.get("name", "").startswith("CLOCK_PROBE::")),
                     key=lambda event: event["ts"])
    calls = sorted((event for event in events if event.get("cat") == "cuda_runtime"
                    and event.get("name") == "hipMemcpyAsync"),
                   key=lambda event: event["ts"])
    copies = {}
    for event in events:
        if event.get("cat") == "gpu_memcpy":
            correlation = event.get("args", {}).get("correlation")
            if correlation in copies:
                raise ValueError("Duplicate GPU-copy correlation IDs")
            copies[correlation] = event
    chains = []
    index = 0
    for region in regions:
        start, end = region["ts"], region["ts"] + region["dur"]
        while index < len(calls) and calls[index]["ts"] < start:
            index += 1
        matched = []
        j = index
        while j < len(calls) and calls[j]["ts"] < end:
            if calls[j]["pid"] == region["pid"] and calls[j]["tid"] == region["tid"]:
                matched.append(calls[j])
            j += 1
        if len(matched) != 1:
            raise ValueError(f"Expected one copy inside {region['name']}")
        call = matched[0]
        args = call.get("args", {})
        gpu = copies.get(args.get("correlation"))
        if gpu is None:
            continue  # The collector may drop out-of-window GPU records.
        if str(args.get("bytes")) != "65536" or str(args.get("kind")) != "1":
            raise ValueError("Unexpected CLOCK_PROBE payload or direction")
        chains.append({
            "correlation": args["correlation"],
            "probe": region["name"],
            "cpu_copy_start_us": call["ts"],
            "cpu_sync_end_us": end,
            "gpu_copy_start_us": gpu["ts"],
            "gpu_copy_end_us": gpu["ts"] + gpu["dur"],
            "lower_us": call["ts"] - gpu["ts"],
            "upper_us": end - gpu["ts"] - gpu["dur"],
        })
    return chains


def estimate(chains, min_samples=32):
    if len(chains) < min_samples:
        raise ValueError(f"Only {len(chains)} matched chains; need {min_samples}")
    lower = max(chain["lower_us"] for chain in chains)
    upper = min(chain["upper_us"] for chain in chains)
    if lower > upper:
        raise ValueError(
            f"No constant shift satisfies every chain: [{lower:.3f}, {upper:.3f}] us. "
            "Check event identity, clock drift, or mixed sessions; refusing repair."
        )
    shift = 0.0 if lower <= 0 <= upper else (lower + upper) / 2
    thirds = []
    for part in range(3):
        group = chains[part * len(chains) // 3:(part + 1) * len(chains) // 3]
        thirds.append(round(statistics.median(
            chain["gpu_copy_end_us"] - chain["cpu_sync_end_us"] for chain in group
        ), 3))
    return {
        "matched_chains": len(chains),
        "feasible_shift_us": [lower, upper],
        "interval_width_us": upper - lower,
        "applied_shift_us": shift,
        "uncorrected_gpu_end_minus_sync_end_us_by_third": thirds,
        "method": "constant midpoint of copy/event causal bounds",
        "precision": "approximate; the interval is conditional on correct event identity",
    }


def shift_gpu_events(events, shift):
    gpu_pids = {event["pid"] for event in events
                if event.get("cat") in GPU_CATEGORIES}
    cpu_pids = {event["pid"] for event in events
                if event.get("cat") in {"cpu_op", "cuda_runtime", "user_annotation"}}
    if gpu_pids & cpu_pids:
        raise ValueError("CPU/GPU pid collision makes flow-endpoint correction ambiguous")
    counts = {}
    for event in events:
        category = event.get("cat")
        is_gpu_flow = (category == "ac2g" and event.get("ph") in {"s", "t", "f"}
                       and event.get("pid") in gpu_pids)
        if "ts" in event and (category in GPU_CATEGORIES or is_gpu_flow):
            event["ts"] += shift
            counts[category] = counts.get(category, 0) + 1
    return counts


def write_trace(path, trace):
    # Exclusive creation prevents overwriting either the original or another run.
    with path.open("xb") as raw:
        if path.suffix == ".gz":
            with gzip.GzipFile(fileobj=raw, mode="wb") as compressed:
                with io.TextIOWrapper(compressed, encoding="utf-8") as text:
                    json.dump(trace, text, ensure_ascii=False, separators=(",", ":"))
        else:
            with io.TextIOWrapper(raw, encoding="utf-8") as text:
                json.dump(trace, text, ensure_ascii=False, separators=(",", ":"))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trace", type=Path)
    parser.add_argument("--output", type=Path, help="New file; omit for audit only")
    parser.add_argument("--shm-native-publisher", action="store_true",
                        help="Assert this trace uses gpu_copy.c's copy/event publication protocol")
    parser.add_argument("--min-samples", type=int,
                        help="Default: 8 explicit probes or 32 SHM publisher chains")
    args = parser.parse_args()
    if args.min_samples is not None and args.min_samples < 3:
        parser.error("--min-samples must be at least 3")
    try:
        if args.output and (args.output.resolve() == args.trace.resolve() or args.output.exists()):
            raise ValueError("Output must be a new file distinct from the input")
        trace = read_trace(args.trace)
        has_probes = any(event.get("cat") == "user_annotation" and
                         event.get("name", "").startswith("CLOCK_PROBE::")
                         for event in trace["traceEvents"])
        if has_probes:
            finder, minimum, anchor = find_probe_chains, 8, "explicit CLOCK_PROBE scopes"
        elif args.shm_native_publisher:
            finder, minimum, anchor = find_chains, 32, "asserted native publisher protocol"
        else:
            raise ValueError("No CLOCK_PROBE scopes; historical SHM traces require "
                             "--shm-native-publisher to assert the event protocol")
        minimum = args.min_samples or minimum
        chains = finder(trace["traceEvents"])
        boundary_counts = {}
        if has_probes:
            boundary_counts = {
                phase: sum(chain["probe"].startswith(f"CLOCK_PROBE::{phase}::")
                           for chain in chains)
                for phase in ("start", "stop")
            }
            has_boundaries = any(event.get("name", "").startswith(
                ("CLOCK_PROBE::start::", "CLOCK_PROBE::stop::"))
                for event in trace["traceEvents"])
            if has_boundaries and min(boundary_counts.values()) < 3:
                raise ValueError("Need at least three captured copies at each profile boundary; "
                                 f"found {boundary_counts}")
        report = estimate(chains, minimum)
        report["anchors"] = anchor
        if boundary_counts:
            report["boundary_counts"] = boundary_counts
        report["source"] = str(args.trace)
        if args.output:
            report["shifted_events"] = shift_gpu_events(
                trace["traceEvents"], report["applied_shift_us"])
            # Recheck the same protocol after shifting, before writing anything.
            check = estimate(finder(trace["traceEvents"]), minimum)
            if not check["feasible_shift_us"][0] <= 0 <= check["feasible_shift_us"][1]:
                raise ValueError("Post-repair causal validation failed")
            trace["gan_shm_clock_repair"] = report
            write_trace(args.output, trace)
            report["output"] = str(args.output)
        print(json.dumps(report, ensure_ascii=False, indent=2))
    except (ValueError, OSError, KeyError) as exc:
        parser.exit(1, f"Clock repair refused: {exc}\n")


if __name__ == "__main__":
    main()
