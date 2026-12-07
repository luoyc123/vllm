#!/usr/bin/env python3
"""C1 video torch-profiler run on GPU 7 with the full optimization stack.

Serve: December 2 api2 command (FLASHINFER + async + FULL_AND_PIECEWISE +
ViT CUDA Graph + prefix caching + suffix/3 + fused kernels + api-server-count 2),
switched to the 30 s / 512x512 / 4 fps video workload. Profiling starts at the
first engine step of the profile bench so the trace spans request prefills
(ViT encoder + chunked LLM prefill) and long pure-decode stretches.
"""
from datetime import datetime, timezone
import json
from pathlib import Path
import re
import runpy
import shlex
import signal
import subprocess
import time
import traceback

ROOT = Path("/home/ubuntu/qwen3vl_data")
RUN = Path(__file__).resolve().parent
BASE = RUN.parent / "vit-graph-c8-512-auto-20261202T065105Z"
API2_REF = RUN.parent / "vit-api2-500-c8-20261202T082247Z"
VIDEO_BENCH = ROOT / "benchmarks/tp8-video-4fps-20261123-152712"
TOOL = runpy.run_path(str(BASE / "run.py"))
NAME = "qwen3vl-video-prof-" + RUN.name.split("-")[-1]
CONCURRENCY = 1
EXPECTED_INPUT = 15890
PARTITIONS = {"prime": (2, 32), "profile": (4, 1024)}
state = {"run": str(RUN), "container": NAME}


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


def set_arg(args, key, value):
    args[args.index(key) + 1] = value


def prepare():
    (RUN / "traces").mkdir(exist_ok=True)
    serve = read_command(API2_REF / "serve.sh")
    old = option(serve, "--name")
    assert option(serve, "--gpus") == "device=7"
    assert option(serve, "--api-server-count") == "2"
    assert option(serve, "--attention-backend") == "FLASHINFER"
    serve[serve.index(old)] = NAME
    new_serve = []
    for arg in serve:
        if arg.startswith("qwen3vl.benchmark.run="):
            new_serve.append(f"qwen3vl.benchmark.run={RUN}")
        elif arg == "VLLM_CUSTOM_SCOPES_FOR_PROFILING=0":
            new_serve.append("VLLM_CUSTOM_SCOPES_FOR_PROFILING=1")
        else:
            new_serve.append(arg)
    set_arg(new_serve, "--max-model-len", "20480")
    set_arg(new_serve, "--limit-mm-per-prompt", '{"image":0,"video":{"count":1,"width":512,"height":512}}')
    set_arg(new_serve, "--mm-processor-kwargs", '{"videos_kwargs":{"size":{"longest_edge":31457280,"shortest_edge":4096},"do_sample_frames":false}}')
    at = new_serve.index("--workdir")
    new_serve[at:at] = [
        "--mount",
        f"type=bind,source={VIDEO_BENCH},target=/experiment/benchmarks/{VIDEO_BENCH.name},readonly",
        "-e", "VLLM_SERVER_DEV_MODE=1",
    ]
    profiler = {
        "profiler": "torch",
        "torch_profiler_dir": f"/runs/{RUN.name}/traces",
        "torch_profiler_with_stack": False,
        "torch_profiler_record_shapes": False,
        "torch_profiler_with_memory": False,
        "torch_profiler_dump_cuda_time_total": False,
        "torch_profiler_use_gzip": True,
        "ignore_frontend": True,
        "delay_iterations": 0,
        "max_iterations": 160,
    }
    new_serve += [
        "--media-io-kwargs",
        '{"video":{"video_backend":"qwen3_vl","fps":4,"max_frames":120}}',
        "--allowed-local-media-path",
        f"/experiment/benchmarks/{VIDEO_BENCH.name}/videos",
        "--gpu-memory-utilization",
        "0.85",
        "--profiler-config",
        json.dumps(profiler, separators=(",", ":")),
    ]
    TOOL["write_command"](RUN / "serve.sh", new_serve)

    rows = (VIDEO_BENCH / "videos.jsonl").read_bytes().splitlines(keepends=True)
    raw = (VIDEO_BENCH / "c8/bench-command.sh").read_text()
    line = next(l for l in raw.splitlines() if l.startswith("docker exec"))
    base_bench = shlex.split(line.split(" 2>&1 | tee")[0])
    base_bench[base_bench.index("/opt/qwen3vl-venv/bin/vllm") - 1] = NAME
    base_bench += ["--ready-check-timeout-sec", "0", "--disable-tqdm"]
    offset = 0
    for label, (count, output) in PARTITIONS.items():
        (RUN / f"{label}.jsonl").write_bytes(b"".join(rows[offset:offset + count]))
        offset += count
        args = base_bench.copy()
        set_arg(args, "--dataset-path", f"/runs/{RUN.name}/{label}.jsonl")
        set_arg(args, "--num-prompts", str(count))
        set_arg(args, "--max-concurrency", str(CONCURRENCY))
        set_arg(args, "--custom-output-len", str(output))
        set_arg(args, "--extra-body", json.dumps({"max_completion_tokens": output, "min_tokens": output}, separators=(",", ":")))
        set_arg(args, "--result-dir", f"/runs/{RUN.name}")
        set_arg(args, "--result-filename", f"{label}-result.json")
        if label == "profile":
            args.append("--profile")
        TOOL["write_command"](RUN / f"{label}.sh", args)


def run_bench(label, count, output):
    with (RUN / f"{label}.log").open("wb") as log:
        proc = subprocess.run(
            ["bash", str(RUN / f"{label}.sh")],
            cwd=ROOT,
            stdin=subprocess.DEVNULL,
            stdout=log,
            stderr=subprocess.STDOUT,
            timeout=2400,
        )
    assert proc.returncode == 0, f"{label} bench exited {proc.returncode}"
    result = json.loads((RUN / f"{label}-result.json").read_text())
    assert (result["completed"], result["failed"]) == (count, 0)
    assert set(result["input_lens"]) == {EXPECTED_INPUT}
    assert set(result["output_lens"]) == {output}
    cols = (
        "completed", "failed", "duration", "output_throughput",
        "mean_ttft_ms", "p95_ttft_ms", "mean_tpot_ms", "mean_e2el_ms",
        "spec_decode_acceptance_rate",
    )
    return {k: result[k] for k in cols if k in result}


def main():
    stage("preflight")
    state["gpu_before"] = TOOL["gpu_idle"]()
    prepare()
    server = None
    try:
        with (RUN / "server.log").open("wb") as log:
            stage("server-starting")
            server = subprocess.Popen(
                ["bash", str(RUN / "serve.sh")],
                cwd=ROOT,
                stdin=subprocess.DEVNULL,
                stdout=log,
                stderr=subprocess.STDOUT,
            )
            TOOL["wait_ready"](server, NAME, RUN / "health-retries.log")
            logs = (RUN / "server.log").read_text(errors="replace")
            kv = re.search(r"GPU KV cache size:\s*([\d,]+)\s*tokens", logs)
            assert kv, "KV capacity missing"
            kv_tokens = int(kv[1].replace(",", ""))
            state["kv_tokens"] = kv_tokens
            state["max_resident_requests"] = kv_tokens // (EXPECTED_INPUT + 1024)
            stage("priming", kv_tokens=kv_tokens)
            prime = run_bench("prime", *PARTITIONS["prime"])
            stage("profiling")
            profile = run_bench("profile", *PARTITIONS["profile"])
            logs = (RUN / "server.log").read_text(errors="replace")
            for marker in (
                "QWEN_FUSED_MROPE_KV_INSTALLED",
                "GPU Suffix backport active",
                "Encoder CUDA graph capture complete",
                "Max profiling iterations reached",
            ):
                assert marker in logs, marker
            traces = sorted(p.name for p in (RUN / "traces").glob("*.pt.trace.json.gz"))
            assert traces, "no trace files produced"
            TOOL["dump"](
                RUN / "summary.json",
                {
                    "kv_tokens": kv_tokens,
                    "max_resident_requests": state["max_resident_requests"],
                    "prime": prime,
                    "profile": profile,
                    "trace_files": traces,
                },
            )
    finally:
        TOOL["terminate_container"](NAME, server)
    stage("complete", gpu_after=TOOL["gpu_idle"]())


def stop(number, frame):
    raise KeyboardInterrupt(f"Interrupted by signal {number}")


signal.signal(signal.SIGTERM, stop)
try:
    main()
except BaseException as exc:
    traceback.print_exc()
    stage("failed", error=f"{type(exc).__name__}: {exc}")
    raise
