"""Isolated CUDA/HIP transport check; no model weights or server restart.

Run on the host: python3 tests/check_fused_early_meta.py
Both named containers must mount this repository at /work and use --ipc=host.
"""

import argparse
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time


def worker(role, ack_dir):
    import torch
    import shm_transport as transport

    torch.set_num_threads(1)
    outgoing, incoming = (("forward", "feedback") if role == "nv"
                          else ("feedback", "forward"))
    sender = transport._sender(outgoing)
    receiver = transport._receiver(incoming)
    native = sender.dma

    class GatedDMA:
        fail_next = False
        submissions = 0

        def __getattr__(self, name):
            return getattr(native, name)

        def fused(self, region, slot, sequence, *args):
            # The peer must receive metadata while no DMA is even submitted.
            ack = ack_dir / f"{outgoing}-{sequence}"
            deadline = time.monotonic() + 10
            while not ack.exists():
                if time.monotonic() >= deadline:
                    raise AssertionError("Metadata was not published before fused DMA")
                time.sleep(0.001)
            self.submissions += 1
            if self.fail_next:
                raise RuntimeError("injected fused submission failure")
            return native.fused(region, slot, sequence, *args)

    sender.dma = gated = GatedDMA()

    def packet(direction, step):
        if step % 4 == 3:
            return [torch.tensor([step], dtype=torch.int32)]  # CPU-only fallback.
        if direction == "forward":
            values = [torch.arange(24, device="cuda", dtype=torch.float32)
                      .reshape(4, 6).t() + step]
        else:
            values = [torch.arange(8, device="cuda", dtype=torch.int64).reshape(2, 4) + step,
                      torch.full((2, 2), step, device="cuda", dtype=torch.int32)]
        if step % 4 == 1:
            values.insert(0, torch.tensor([step, -step], dtype=torch.int64))
        if step % 4 == 2:
            values.append(torch.empty(0, device="cuda"))
        return values

    def send(step):
        values = packet(outgoing, step)
        handle = sender.send(values, (outgoing, step))
        handle.wait()
        # Overwriting original allocations must not corrupt staged payloads.
        for value in values:
            value.fill_(-99)

    def receive(step, expect_failure=False):
        slot, metadata, descriptors, length = receiver.receive()
        assert metadata == (incoming, step)
        expected = packet(incoming, step)
        targets = [torch.empty_like(value, memory_format=torch.contiguous_format)
                   for value in expected]
        (ack_dir / f"{incoming}-{receiver.expected}").touch()
        try:
            event = receiver.copy_to(slot, targets, descriptors, length,
                                     torch.cuda.current_stream())
        except OSError:
            if not expect_failure or not receiver.region.error():
                raise
            return
        assert not expect_failure, "A peer submit failure must abort ready wait"
        event.synchronize()
        for target, value in zip(targets, expected):
            torch.testing.assert_close(target.cpu(), value.cpu(), rtol=0, atol=0)

    # Initialize both vendors' lazy GPU kernels before either peer starts a
    # timed queue wait. This is outside the transport behavior under test.
    for direction in (outgoing, incoming):
        for step in range(4):
            for value in packet(direction, step):
                value.contiguous().clone().cpu()
    torch.cuda.synchronize()
    (ack_dir / f"initialized-{role}").touch()
    deadline = time.monotonic() + 60
    while not all((ack_dir / f"initialized-{peer}").exists() for peer in ("nv", "amd")):
        if time.monotonic() >= deadline:
            raise AssertionError("Peer GPU initialization did not finish")
        time.sleep(0.01)

    for step in range(12):
        if role == "nv":
            send(step)
            receive(step)
        else:
            receive(step)
            send(step)
    assert gated.submissions == 9  # Three GPU cases plus CPU-only fallback.
    sender.dma.drain()
    receiver.dma.drain()
    if role == "nv":
        gated.fail_next = True
        try:
            sender.send(packet(outgoing, 12), (outgoing, 12))
        except RuntimeError as exc:
            assert "injected fused submission failure" in str(exc)
            assert sender.region.error()
        else:
            raise AssertionError("The injected submit failure was not propagated")
        # No DMA was submitted for the failed packet; drain/close explicitly.
        sender.publisher.shutdown(wait=True)
        sender.dma.close()
        sender.inflight = []
        transport._senders.pop(outgoing)
    else:
        receive(12, expect_failure=True)
    print(f"PASS {role}: early metadata, fused payload, slot reuse, source lifetime, peer abort",
          flush=True)


def run_containers(nv, amd):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "patch_shm"))
    from shm_native import create, unlink

    session = f"fusedmeta_{os.getpid()}_{time.time_ns()}"
    created, processes = [], []
    try:
        for direction in ("forward", "feedback"):
            create(session, direction, 2, 65536, 65536)
            created.append(direction)
        with tempfile.TemporaryDirectory(prefix="ganpp-fused-", dir="/dev/shm") as directory:
            for role, container in (("nv", nv), ("amd", amd)):
                flags = {"PYTHONPATH": "/work/patch_shm", "GAN_SHM_SPSC": "0",
                         "GAN_SHM_PP_DECODE_BALANCE": "0", "GAN_SHM_SESSION": session,
                         "GAN_SHM_EARLY_META": "1", "GAN_SHM_FUSED": "1",
                         "GAN_SHM_D2D_STAGE": "1", "GAN_SHM_RAW_DMA": "1",
                         "GAN_SHM_NATIVE_PUBLISHER": "1", "GAN_SHM_PROFILE": "0",
                         "GAN_SHM_TIMEOUT_MS": "30000", "OMP_NUM_THREADS": "1"}
                command = ["docker", "exec"]
                for key, value in flags.items():
                    command.extend(["-e", f"{key}={value}"])
                command.extend([container, "python3", "/work/tests/check_fused_early_meta.py",
                                "--role", role, "--ack-dir", directory])
                processes.append(subprocess.Popen(command, stdout=subprocess.PIPE,
                                                   stderr=subprocess.STDOUT, text=True))
            failed = False
            for process in processes:
                output, _ = process.communicate(timeout=120)
                print(output, end="", flush=True)
                failed |= process.returncode != 0
            if failed:
                raise SystemExit("Fused/early-metadata transport check failed")
    finally:
        for process in processes:
            if process.poll() is None:
                process.terminate()
                process.wait(timeout=10)
        for direction in created:
            unlink(session, direction)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--nv-container", default="linshuili-vllm-nv")
    parser.add_argument("--amd-container", default="linshuili-vllm-amd")
    parser.add_argument("--role", choices=("nv", "amd"))
    parser.add_argument("--ack-dir", type=Path)
    args = parser.parse_args()
    if args.role:
        if args.ack_dir is None:
            parser.error("--role requires --ack-dir")
        worker(args.role, args.ack_dir)
    else:
        run_containers(args.nv_container, args.amd_container)
