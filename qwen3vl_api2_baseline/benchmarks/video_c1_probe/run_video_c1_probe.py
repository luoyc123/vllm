#!/usr/bin/env python3
"""C1 video probe on GPU 7 with the full optimization stack.

Serve: December 2 api2 command (FLASHINFER + async + FULL_AND_PIECEWISE +
ViT CUDA Graph + prefix caching + suffix/3 + fused kernels + api-server-count 2),
switched to the 30 s / 512x512 / 4 fps video workload from the TP8 video study.
Bench: the November 23 video bench command, 16 prompts at concurrency 1,
fixed 1024-token output. Reports KV capacity vs the C8 residency requirement.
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
NAME = "qwen3vl-video-c1-" + RUN.name.split("-")[-1]
NUM_PROMPTS = 16
CONCURRENCY = 1
OUTPUT = 1024
EXPECTED_INPUT = 15890
state = {"run": str(RUN), "container": NAME}
METRICS = (
    "completed",
    "failed",
    "duration",
    "request_throughput",
    "output_throughput",
    "mean_ttft_ms",
    "p50_ttft_ms",
    "p95_ttft_ms",
    "mean_tpot_ms",
    "p95_tpot_ms",
    "mean_itl_ms",
    "mean_e2el_ms",
    "p95_e2el_ms",
    "spec_decode_acceptance_rate",
)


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
        else:
            new_serve.append(arg)
    set_arg(new_serve, "--max-model-len", "20480")
    set_arg(new_serve, "--limit-mm-per-prompt", '{"image":0,"video":{"count":1,"width":512,"height":512}}')
    set_arg(new_serve, "--mm-processor-kwargs", '{"videos_kwargs":{"size":{"longest_edge":31457280,"shortest_edge":4096},"do_sample_frames":false}}')
    at = new_serve.index("--workdir")
    new_serve[at:at] = [
        "--mount",
        f"type=bind,source={VIDEO_BENCH},target=/experiment/benchmarks/{VIDEO_BENCH.name},readonly",
    ]
    new_serve += [
        "--media-io-kwargs",
        '{"video":{"video_backend":"qwen3_vl","fps":4,"max_frames":120}}',
        "--allowed-local-media-path",
        f"/experiment/benchmarks/{VIDEO_BENCH.name}/videos",
    ]
    TOOL["write_command"](RUN / "serve.sh", new_serve)

    rows = (VIDEO_BENCH / "videos.jsonl").read_bytes().splitlines(keepends=True)
    (RUN / "c1.jsonl").write_bytes(b"".join(rows[:NUM_PROMPTS]))

    raw = (VIDEO_BENCH / "c8/bench-command.sh").read_text()
    line = next(l for l in raw.splitlines() if l.startswith("docker exec"))
    bench = shlex.split(line.split(" 2>&1 | tee")[0])
    bench[bench.index("/opt/qwen3vl-venv/bin/vllm") - 1] = NAME
    set_arg(bench, "--dataset-path", f"/runs/{RUN.name}/c1.jsonl")
    set_arg(bench, "--num-prompts", str(NUM_PROMPTS))
    set_arg(bench, "--max-concurrency", str(CONCURRENCY))
    set_arg(bench, "--result-dir", f"/runs/{RUN.name}")
    set_arg(bench, "--result-filename", "c1-result.json")
    bench += ["--ready-check-timeout-sec", "0", "--disable-tqdm"]
    TOOL["write_command"](RUN / "bench.sh", bench)


def main():
    stage("preflight")
    initial = TOOL["gpu_idle"]()
    prepare()
    state["gpu_before"] = initial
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
            per_request = EXPECTED_INPUT + OUTPUT
            state["kv_tokens"] = kv_tokens
            state["per_request_tokens"] = per_request
            state["max_resident_requests"] = kv_tokens // per_request
            for marker in (
                "QWEN_FUSED_MROPE_KV_INSTALLED",
                "GPU Suffix backport active",
                "Encoder CUDA graph capture complete",
            ):
                assert marker in logs, marker
            stage("bench-running", kv_tokens=kv_tokens,
                  max_resident=state["max_resident_requests"])
            with (RUN / "bench.log").open("wb") as blog:
                proc = subprocess.run(
                    ["bash", str(RUN / "bench.sh")],
                    cwd=ROOT,
                    stdin=subprocess.DEVNULL,
                    stdout=blog,
                    stderr=subprocess.STDOUT,
                    timeout=3600,
                )
            assert proc.returncode == 0, f"bench exited {proc.returncode}"
            result = json.loads((RUN / "c1-result.json").read_text())
            assert (result["completed"], result["failed"]) == (NUM_PROMPTS, 0)
            assert set(result["input_lens"]) == {EXPECTED_INPUT}
            assert set(result["output_lens"]) == {OUTPUT}
            summary = {
                "kv_tokens": kv_tokens,
                "per_request_tokens": per_request,
                "max_resident_requests": state["max_resident_requests"],
                "c8_residency_tokens_needed": 8 * per_request,
                "bench": {k: result[k] for k in METRICS if k in result},
            }
            TOOL["dump"](RUN / "summary.json", summary)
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
