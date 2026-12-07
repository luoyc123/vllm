"""Exercise real PPHandler feedback between isolated CUDA/HIP child processes.

The host driver copies the test code into private /tmp directories so existing
containers need not mount this checkout. Both containers need --ipc=host.
"""

import argparse
from collections import deque
import os
from pathlib import Path
import statistics
import subprocess
import sys
import tempfile
import time
from types import SimpleNamespace


def wait_file(path, seconds=60):
    deadline = time.monotonic() + seconds
    while not path.exists():
        if time.monotonic() >= deadline:
            raise TimeoutError(f"Peer did not create {path.name}")
        time.sleep(0.001)


def worker(role, directory):
    import numpy as np
    import torch
    import shm_transport as transport

    torch.set_num_threads(1)
    max_sample_len = 3
    baseline = transport._FEEDBACK_GPU_GATE == "0"

    def batch(n, step):
        maximum = np.full(n, 100, dtype=np.int32)
        if step % 4 == 1:
            maximum[-1] = 11  # A row that does not need a subsequent sample.
        return SimpleNamespace(
            num_reqs=n, idx_mapping_np=np.arange(n, dtype=np.int32),
            idx_mapping=torch.arange(n, device="cuda", dtype=torch.int32),
            num_computed_tokens_np=np.full(n, 10, dtype=np.int32),
            prefill_len_np=np.ones(n, dtype=np.int32), max_seq_len_np=maximum,
            num_scheduled_tokens=np.ones(n, dtype=np.int32))

    def packet(n, step):
        tokens = torch.arange(n * max_sample_len, dtype=torch.int64,
                              device="cuda").reshape(n, max_sample_len) + step * 100
        sampled = torch.full((n,), 1 + step % 3, dtype=torch.int32, device="cuda")
        rejected = torch.full((n,), step % 2, dtype=torch.int32, device="cuda")
        return tokens, sampled, rejected

    if role == "nv":
        handler = transport.pp.PPHandler.__new__(transport.pp.PPHandler)
        handler.is_last_rank = False
        handler.device = torch.device("cuda", torch.cuda.current_device())
        handler.main_stream = torch.cuda.current_stream()
        handler.broadcast_stream = torch.cuda.Stream()
        handler.max_sample_len = max_sample_len
        handler.req_idx_gen_np = np.zeros(8, dtype=np.int32)
        handler.queue = deque([None, None])
        assert (transport._get_feedback_gate_driver() is None) == baseline
        transport._receiver("feedback")
        # Warm the partial-mask helper before an unreleased gate is queued.
        transport.pp.async_copy_to_gpu(np.array([-1, 1], dtype=np.int32),
                                       device=handler.device)
    else:
        handler = SimpleNamespace(is_last_rank=True)
        assert transport._get_feedback_gate_driver() is None
        transport._sender("feedback")
    for n in (1, 2, 4):
        batch(n, 0)
        for value in packet(n, 0):
            value.clone().cpu()
    torch.cuda.synchronize()
    (directory / f"initialized-{role}").touch()
    wait_file(directory / f"initialized-{'amd' if role == 'nv' else 'nv'}")

    durations = []
    for step in range(13 if baseline else 15):
        n = (1, 2, 4, 1)[step % 4]
        if step >= 12:
            n = 1
        current = batch(n, step if step < 12 else 0)
        failure = step == (12 if baseline else 14)
        go = directory / f"produce-{step}"
        if role == "amd":
            wait_file(go)
            tokens, sampled, rejected = packet(n, step)
            if failure:
                counts = torch.stack((sampled, rejected))
                transport._sender("feedback").send((tokens, counts), "invalid-feedback")
                print(f"PASS amd: {step} feedback packets and invalid-metadata injection", flush=True)
                # The receiver intentionally aborts the last packet/channel.
                os._exit(0)
            transport.pp.PPHandler.broadcast(handler, tokens, sampled, rejected, current)
            tokens.fill_(-99)
            sampled.fill_(-99)
            rejected.fill_(-99)
            continue

        if step == 12 and not baseline:
            inflight = []
            for item in (12, 13):
                assert handler.get_prev_sampled_outputs() is None
                handler.receive(batch(1, 0))
                inflight.append(handler.queue[-1])
            # Both signals are unreleased; neither producer has been allowed to
            # send. CPU consumption must still post both dependencies and return.
            outputs = [handler.get_prev_sampled_outputs() for _ in inflight]
            assert len(transport._feedback_gates) >= 2
            assert all(not entry.event.query() for entry in inflight)
            for item in (12, 13):
                (directory / f"produce-{item}").touch()
            for item, result, entry in zip((12, 13), outputs, inflight):
                expected = packet(1, item)
                torch.testing.assert_close(result["sampled_tokens"].cpu(), expected[0].cpu())
                torch.testing.assert_close(result["num_sampled"].cpu(), expected[1].cpu())
                entry.gan_shm_future.result(timeout=30)
            print("PASS nv: two pending transfers, pinned signal lifetime and FIFO", flush=True)
            continue
        if step == 13:
            continue

        assert handler.get_prev_sampled_outputs() is None
        assert handler.receive(current) == bool(transport.pp.compute_need_sampled_mask(current).all())
        pending = handler.queue[-1]
        if not baseline:
            assert hasattr(pending, "gan_shm_gate") and pending.gan_shm_gate.recorded
            assert not pending.event.query()
        assert handler.get_prev_sampled_outputs() is None
        if step % 4 == 2:
            handler.req_idx_gen_np[1] += 1  # Freed/reused request index.
        elif step % 4 == 3:
            handler.req_idx_gen_np[:n] += 1  # Entire pending batch is obsolete.
        if baseline:
            go.touch()  # The legacy CPU wait requires the producer to run first.
        begin = time.perf_counter()
        try:
            outputs = handler.get_prev_sampled_outputs()
        except RuntimeError as exc:
            if not baseline or not failure:
                raise
            assert "metadata" in str(exc).lower()
            print("PASS nv: legacy host-wait fallback and receive-error propagation", flush=True)
            return
        durations.append((time.perf_counter() - begin) * 1e6)
        # In gate mode AMD still waits for this file, so returning proves there
        # was no host payload wait. Do independent CPU preparation before release.
        assert int(np.arange(4096, dtype=np.int64).sum()) == 8386560
        if not baseline:
            assert not pending.event.query()
        go.touch()
        if failure:
            try:
                outputs["sampled_tokens"].sum().item()
            except RuntimeError as exc:
                assert "device-side assert" in str(exc).lower()
                print("PASS nv: asynchronous failure prevented GPU consumption", flush=True)
                print(f"get_prev CPU median_us={statistics.median(durations):.1f}", flush=True)
                os._exit(0)  # Device assert intentionally invalidates this child context.
            raise AssertionError("Invalid feedback was consumed without a GPU error")
        if outputs is None:
            assert step % 4 == 3
            pending.event.synchronize()
        else:
            expected = packet(n, step)
            torch.testing.assert_close(outputs["sampled_tokens"].cpu(), expected[0].cpu())
            torch.testing.assert_close(outputs["num_sampled"].cpu(), expected[1].cpu())
            torch.testing.assert_close(outputs["num_rejected"].cpu(), expected[2].cpu())
            mapping = np.arange(n, dtype=np.int32)
            if step % 4 == 1:
                mapping[-1] = -1
            if step % 4 == 2:
                mapping[1] = -1
            np.testing.assert_array_equal(outputs["idx_mapping"].cpu().numpy(), mapping)
        pending.gan_shm_future.result(timeout=30)
        mode = "legacy host wait" if baseline else "CPU proceeded before producer"
        print(f"PASS nv packet={step} n={n} {mode}", flush=True)


def run(nv, amd, baseline=False):
    root = Path(__file__).resolve().parents[1]
    sys.path.insert(0, str(root / "patch_shm"))
    from shm_native import create, unlink

    session = f"fbgate_{os.getpid()}_{time.time_ns()}"
    remote = f"/tmp/gloo-feedback-check-{session}"
    processes, staged = [], []
    create(session, "feedback", 2, 4096, 4096)
    try:
        with tempfile.TemporaryDirectory(prefix="ganpp-feedback-", dir="/dev/shm") as shared:
            for container in (nv, amd):
                subprocess.run(["docker", "exec", container, "mkdir", "-p", remote], check=True)
                staged.append(container)
                for folder in ("patch_shm", "native"):
                    subprocess.run(["docker", "cp", str(root / folder),
                                    f"{container}:{remote}/{folder}"], check=True)
                subprocess.run(["docker", "cp", str(Path(__file__).resolve()),
                                f"{container}:{remote}/check.py"], check=True)
            for role, container in (("nv", nv), ("amd", amd)):
                flags = {"PYTHONPATH": f"{remote}/patch_shm", "GAN_SHM_SPSC": "0",
                         "GAN_SHM_PP_DECODE_BALANCE": "0", "GAN_SHM_SESSION": session,
                         "GAN_SHM_EARLY_META": "1", "GAN_SHM_FUSED": "1",
                         "GAN_SHM_D2D_STAGE": "1", "GAN_SHM_RAW_DMA": "1",
                         "GAN_SHM_NATIVE_PUBLISHER": "1", "GAN_SHM_PACKED_RECV": "1",
                         "GAN_SHM_FEEDBACK_GPU_GATE": ("0" if baseline else
                                                       "1" if role == "nv" else "auto"),
                         "GAN_SHM_PROFILE": "0",
                         "GAN_SHM_TIMEOUT_MS": "30000", "OMP_NUM_THREADS": "1"}
                command = ["docker", "exec"]
                for key, value in flags.items():
                    command.extend(["-e", f"{key}={value}"])
                command.extend([container, "python3", f"{remote}/check.py", "--role", role,
                                "--shared-dir", shared])
                processes.append(subprocess.Popen(command, stdout=subprocess.PIPE,
                                                   stderr=subprocess.STDOUT, text=True))
            failed = False
            for process in processes:
                output, _ = process.communicate(timeout=150)
                print(output, end="", flush=True)
                failed |= process.returncode != 0
            if failed:
                raise SystemExit("Feedback GPU gate check failed")
    finally:
        for process in processes:
            if process.poll() is None:
                process.terminate()
                process.wait(timeout=10)
        for container in staged:
            subprocess.run(["docker", "exec", container, "python3", "-c",
                            "import shutil,sys; shutil.rmtree(sys.argv[1])", remote], check=True)
        unlink(session, "feedback")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--nv-container", default="linshuili-vllm-nv")
    parser.add_argument("--amd-container", default="linshuili-vllm-amd")
    parser.add_argument("--baseline", action="store_true", help="check GPU_GATE=0 fallback")
    parser.add_argument("--role", choices=("nv", "amd"))
    parser.add_argument("--shared-dir", type=Path)
    args = parser.parse_args()
    if args.role:
        import torch
        with torch.inference_mode():
            worker(args.role, args.shared_dir)
    else:
        run(args.nv_container, args.amd_container, args.baseline)
