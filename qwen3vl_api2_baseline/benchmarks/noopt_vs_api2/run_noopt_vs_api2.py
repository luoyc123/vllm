#!/usr/bin/env python3
"""Foreground A/B on GPU 7: all-optimizations-removed baseline vs the current best
image-input/text-output configuration (--api-server-count 2).

Baseline arm ("noopt") keeps only neutral, non-optimizing settings and switches the
attention backend to FLASH_ATTN with CUDA Graph left at the vLLM default (on).
Optimized arm ("api2") reuses the December 2 api-server-count=2 serve command unchanged.
Both arms use the official `vllm bench serve` client in the foreground.
"""
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import re
import runpy
import shlex
import signal
import subprocess
import sys
import time
import traceback

ROOT = Path("/home/ubuntu/qwen3vl_data")
RUN = Path(__file__).resolve().parent
BASE = RUN.parent / "vit-graph-c8-512-auto-20261202T065105Z"
API2_REF = RUN.parent / "vit-api2-500-c8-20261202T082247Z"
TOOL = runpy.run_path(str(BASE / "run.py"))
NUM_PROMPTS = int(sys.argv[1]) if len(sys.argv) > 1 else 500
MAX_CONCURRENCY = int(sys.argv[2]) if len(sys.argv) > 2 else 8
METRICS = (
    "completed",
    "failed",
    "duration",
    "request_throughput",
    "output_throughput",
    "mean_ttft_ms",
    "p50_ttft_ms",
    "p95_ttft_ms",
    "p99_ttft_ms",
    "mean_tpot_ms",
    "p95_tpot_ms",
    "mean_itl_ms",
    "p95_itl_ms",
    "mean_e2el_ms",
    "p95_e2el_ms",
    "p99_e2el_ms",
    "spec_decode_acceptance_rate",
)
CASES = {"noopt": True, "api2": False}
DROP_ENV = (
    "VLLM_USE_V2_MODEL_RUNNER=",
    "QWEN_FUSED_MROPE_KV=",
    "QWEN_DOWN_SPLIT_K=",
    "PYTHONPATH=",
)
DROP_FLAG_WITH_VALUE = (
    "--speculative-config",
    "--compilation-config",
    "--api-server-count",
)
DROP_FLAG = ("--async-scheduling", "--enable-prefix-caching")
state = {"run": str(RUN), "cases": {}}


def now():
    return datetime.now(timezone.utc).isoformat()


def stage(next_stage, **info):
    state.update(stage=next_stage, updated_utc=now(), **info)
    TOOL["dump"](RUN / "status.json", state)
    print(state["updated_utc"], next_stage, flush=True)


def read_command(path):
    return shlex.split(path.read_text().splitlines()[-1])[1:]


def option(args, key):
    return args[args.index(key) + 1]


def strip_optimizations(args):
    out = []
    i = 0
    while i < len(args):
        arg = args[i]
        if arg == "-e" and i + 1 < len(args) and args[i + 1].startswith(DROP_ENV):
            i += 2
            continue
        if arg in DROP_FLAG_WITH_VALUE:
            i += 2
            continue
        if arg in DROP_FLAG:
            i += 1
            continue
        if arg == "--attention-backend":
            out += [arg, "FLASH_ATTN"]
            i += 2
            continue
        out.append(arg)
        i += 1
    joined = " ".join(out)
    for forbidden in (
        "--api-server-count",
        "--async-scheduling",
        "--speculative-config",
        "--enable-prefix-caching",
        "--compilation-config",
        "PYTHONPATH=",
        "QWEN_FUSED_MROPE_KV",
        "QWEN_DOWN_SPLIT_K",
        "VLLM_USE_V2_MODEL_RUNNER",
        "FLASHINFER",
    ):
        assert forbidden not in joined, forbidden
    assert option(out, "--attention-backend") == "FLASH_ATTN"
    for kept in (
        "--dtype bfloat16",
        "--max-model-len 4096",
        "--max-num-batched-tokens 4096",
        "--mm-processor-cache-gb 0",
        "--generation-config vllm",
        "--limit-mm-per-prompt",
    ):
        assert kept in joined, kept
    return out


def build_arm_commands(case_name: str, noopt: bool):
    sub = RUN / case_name
    sub.mkdir(parents=True, exist_ok=True)
    name = f"qwen3vl-{case_name}-" + RUN.name.split("-")[-1]

    server = read_command(API2_REF / "serve.sh")
    old = option(server, "--name")
    assert option(server, "--gpus") == "device=7"
    assert option(server, "--api-server-count") == "2"
    assert option(server, "--attention-backend") == "FLASHINFER"
    assert "QWEN_FUSED_MROPE_KV=1" in server and "QWEN_DOWN_SPLIT_K=1" in server
    server[server.index(old)] = name

    new_server = []
    for arg in server:
        if arg.startswith("qwen3vl.benchmark.run="):
            new_server.append(f"qwen3vl.benchmark.run={sub}")
        else:
            new_server.append(arg)
    if noopt:
        new_server = strip_optimizations(new_server)

    bench = read_command(API2_REF / "bench.sh")
    assert option(bench, "--num-prompts") == "500"
    assert option(bench, "--max-concurrency") == "8" and option(bench, "--num-warmups") == "0"
    assert option(bench, "--custom-output-len") == "1024"
    bench[bench.index("--num-prompts") + 1] = str(NUM_PROMPTS)
    bench[bench.index("--max-concurrency") + 1] = str(MAX_CONCURRENCY)
    bench[bench.index(old)] = name
    bench[bench.index("--result-dir") + 1] = f"/runs/{RUN.name}/{case_name}"

    TOOL["write_command"](sub / "serve.sh", new_server)
    TOOL["write_command"](sub / "bench.sh", bench)
    return sub, name


def gpu_sample():
    d = TOOL["gpu"]()
    return f"{now()},{d['used_mib']},{d['utilization_pct']}\n"


def collect_bench(sub: Path, server):
    with (sub / "bench.log").open("wb") as log, (sub / "gpu.csv").open("w") as gp:
        gp.write("utc,memory_mib,utilization_pct\n")
        bench = subprocess.Popen(
            ["bash", str(sub / "bench.sh")],
            cwd=ROOT,
            stdin=subprocess.DEVNULL,
            stdout=log,
            stderr=subprocess.STDOUT,
        )
        until = time.monotonic() + 2700
        try:
            while bench.poll() is None:
                if server.poll() is not None:
                    raise RuntimeError("Server exited during official bench")
                if time.monotonic() > until:
                    raise TimeoutError("Official bench exceeded deadline")
                gp.write(gpu_sample())
                gp.flush()
                try:
                    bench.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    pass
        finally:
            if bench.poll() is None:
                bench.terminate()
                bench.wait(timeout=15)
        if bench.returncode:
            raise RuntimeError(f"Official bench exited {bench.returncode}")


def validate_arm(sub: Path, noopt: bool):
    result = json.loads((sub / "result.json").read_text())
    assert (result["completed"], result["failed"]) == (NUM_PROMPTS, 0)
    assert len(result["input_lens"]) == NUM_PROMPTS and set(result["input_lens"]) == {266}
    assert len(result["output_lens"]) == NUM_PROMPTS and set(result["output_lens"]) == {1024}
    bench_log = (sub / "bench.log").read_text(errors="replace")
    assert "Skipping endpoint ready check." in bench_log
    assert "Warming up with" not in bench_log and "Starting profiler..." not in bench_log
    logs = (sub / "server.log").read_text(errors="replace")
    apis = {int(rank): int(pid) for rank, pid in re.findall(r"\(apiserver_(\d+) pid=(\d+)\)", logs, re.I)}
    if noopt:
        assert len(apis) <= 1, apis
        assert "apiserver_1" not in logs.lower()
        for marker in (
            "QWEN_FUSED_MROPE_KV_INSTALLED",
            "QWEN_GEMM_INSTALLED",
            "GPU Suffix backport active",
            "QWEN_FUSED_MROPE_KV_FIRST_HIT",
            "QWEN_GEMM_FIRST_HIT",
            "Encoder CUDA graph capture complete",
        ):
            assert marker not in logs, marker
        assert re.search(r"Using AttentionBackendEnum\.FLASH_ATTN backend", logs), "FLASH_ATTN backend missing"
        assert re.search(r"Graph capturing finished", logs, re.I), "CUDA Graph capture missing"
    else:
        assert set(apis) == {0, 1} and len(set(apis.values())) == 2, apis
        for marker in (
            "QWEN_FUSED_MROPE_KV_INSTALLED",
            "QWEN_GEMM_INSTALLED",
            "GPU Suffix backport active",
            "QWEN_FUSED_MROPE_KV_FIRST_HIT",
            "QWEN_GEMM_FIRST_HIT",
            "Encoder CUDA graph capture complete",
            f"hits={NUM_PROMPTS}, misses=0",
        ):
            assert marker in logs, marker
        assert re.search(r"Using AttentionBackendEnum\.FLASHINFER backend", logs), "FLASHINFER backend missing"
    kv = re.search(r"GPU KV cache size:\s*([\d,]+)\s*tokens", logs)
    assert kv, "automatic KV capacity missing"
    delta = TOOL["aggregate_metrics"](sub / "metrics-before.txt", sub / "metrics-after.txt")
    metrics = {k: result[k] for k in METRICS if k in result}
    gpu_peak = max(int(line.split(",")[1]) for line in (sub / "gpu.csv").read_text().splitlines()[1:])
    arm_summary = {
        "bench": metrics,
        "actual_api_pids": apis,
        "actual_kv_tokens": int(kv[1].replace(",", "")),
        "gpu_peak_mib": gpu_peak,
        "worker_metrics_deltas": delta,
    }
    TOOL["dump"](sub / "summary.json", arm_summary)
    return arm_summary


def run_arm(case_name: str, noopt: bool):
    gpu_before = TOOL["gpu_idle"]()
    sub, name = build_arm_commands(case_name, noopt)
    state["cases"][case_name] = {"container": name, "noopt": noopt, "gpu_before": gpu_before}
    server = None
    try:
        with (sub / "server.log").open("wb") as log:
            stage(f"{case_name}:server-starting", case=case_name)
            server = subprocess.Popen(
                ["bash", str(sub / "serve.sh")],
                cwd=ROOT,
                stdin=subprocess.DEVNULL,
                stdout=log,
                stderr=subprocess.STDOUT,
            )
            TOOL["wait_ready"](server, name, sub / "health-retries.log")
            top = TOOL["output"]("docker", "top", name, "-eo", "pid,args")
            (sub / "server-processes.txt").write_text(top + "\n")
            (sub / "metrics-before.txt").write_text(TOOL["http"](name, "/metrics") + "\n")
            stage(f"{case_name}:bench-running", case=case_name)
            collect_bench(sub, server)
            (sub / "metrics-after.txt").write_text(TOOL["http"](name, "/metrics") + "\n")
            stage(f"{case_name}:validating", case=case_name)
            arm_summary = validate_arm(sub, noopt)
            state["cases"][case_name]["completed"] = NUM_PROMPTS
            state["cases"][case_name]["output_throughput"] = arm_summary["bench"]["output_throughput"]
    finally:
        TOOL["terminate_container"](name, server)
    state["cases"][case_name]["gpu_after"] = TOOL["gpu_idle"]()
    return arm_summary


def main():
    stage("preflight")
    initial = TOOL["gpu_idle"]()
    image = TOOL["output"]("docker", "image", "inspect", "--format", "{{.Id}}", "qwen3vl:vllm0.33.0")
    assert image == TOOL["IMAGE_ID"]
    original = json.loads((BASE / "protocol.json").read_text())
    current = TOOL["dataset_integrity"]()
    assert current == original["inputs"]
    TOOL["dump"](
        RUN / "protocol.json",
        {
            "reference": str(API2_REF),
            "image_id": image,
            "gpu": initial,
            "inputs": current,
            "api_server_count": {"noopt": 1, "api2": 2},
            "attention_backend": {"noopt": "FLASH_ATTN", "api2": "FLASHINFER"},
            "cuda_graph": {"noopt": "vLLM default (on)", "api2": "FULL_AND_PIECEWISE + mm encoder"},
            "removed_in_noopt": [
                "--api-server-count 2",
                "--async-scheduling",
                "--speculative-config suffix/3",
                "--enable-prefix-caching",
                "--compilation-config FULL_AND_PIECEWISE + cudagraph_mm_encoder",
                "VLLM_USE_V2_MODEL_RUNNER=1",
                "QWEN_FUSED_MROPE_KV=1",
                "QWEN_DOWN_SPLIT_K=1",
                "PYTHONPATH overlays (dp-ops, gpu-suffix baseline)",
            ],
            "temperature": "default sampling (no --temperature override)",
            "concurrency": MAX_CONCURRENCY,
            "output_tokens": 1024,
            "requests": NUM_PROMPTS,
            "warmups": 0,
            "profiled": False,
            "kv_cache_allocation": "automatic",
            "seed": 42,
            "cases": {"noopt": True, "api2": False},
            "started_utc": now(),
        },
    )

    summaries = {}
    for case_name, noopt in CASES.items():
        summaries[case_name] = run_arm(case_name, noopt)
        time.sleep(3)

    n = summaries["noopt"]["bench"]
    a = summaries["api2"]["bench"]
    shared = [k for k in METRICS if k in n and k in a]
    diff_pct = {k: 100.0 * (a[k] - n[k]) / n[k] for k in shared if n[k]}
    diff_abs = {k: a[k] - n[k] for k in shared}
    TOOL["dump"](
        RUN / "summary.json",
        {
            "noopt": summaries["noopt"],
            "api2": summaries["api2"],
            "api2_vs_noopt_percent": diff_pct,
            "api2_vs_noopt_abs": diff_abs,
        },
    )
    manifest = {}
    for path in (RUN / "protocol.json", RUN / "summary.json", Path(__file__)):
        manifest[path.name] = hashlib.sha256(path.read_bytes()).hexdigest()
    for case_name in CASES:
        for path in sorted((RUN / case_name).glob("*")):
            if path.is_file():
                manifest[str(path.relative_to(RUN))] = hashlib.sha256(path.read_bytes()).hexdigest()
    TOOL["dump"](RUN / "artifact-sha256.json", manifest)
    stage("complete", case=None, gpu_after=TOOL["gpu_idle"]())


def stop(number, frame):
    raise KeyboardInterrupt(f"Interrupted by signal {number}")


signal.signal(signal.SIGTERM, stop)
try:
    main()
except BaseException as exc:
    traceback.print_exc()
    stage("failed", error=f"{type(exc).__name__}: {exc}")
    raise
