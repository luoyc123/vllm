"""Prepost CUDA feedback copies while a CPU worker fills private pinned memory.

The signal is local to the receiving GPU. No cross-vendor GPU atomics or events
are used. A status word in the same H2D copy guards failure before consumers run.
"""

import ctypes
import ctypes.util


class CudaGateDriver:
    def __init__(self):
        import torch

        if torch.version.hip:
            raise RuntimeError("CUDA feedback gate is unavailable on HIP")
        self.cuda = ctypes.CDLL("libcuda.so.1")
        self.map_host = self.cuda.cuMemHostGetDevicePointer_v2
        self.map_host.argtypes = [ctypes.POINTER(ctypes.c_uint64), ctypes.c_void_p,
                                  ctypes.c_uint]
        self.map_host.restype = ctypes.c_int
        self.wait_value = self.cuda.cuStreamWaitValue32_v2
        self.wait_value.argtypes = [ctypes.c_void_p, ctypes.c_uint64,
                                    ctypes.c_uint32, ctypes.c_uint]
        self.wait_value.restype = ctypes.c_int
        atomic_path = ctypes.util.find_library("atomic")
        if not atomic_path:
            raise RuntimeError("libatomic is required for the feedback signal")
        self.atomic = ctypes.CDLL(atomic_path)
        self.store = getattr(self.atomic, "__atomic_store_4")
        self.store.argtypes = [ctypes.c_void_p, ctypes.c_uint32, ctypes.c_int]
        self.store.restype = None

        # Probe with an already-released signal, before posting any real wait.
        probe = torch.ones(1, dtype=torch.int32, pin_memory=True)
        stream = torch.cuda.Stream()
        self.wait(stream, self.device_pointer(probe))
        # Lazy loading a CUDA kernel behind an unreleased wait can synchronize
        # the context. Load the failure guard before posting the first gate.
        with torch.cuda.stream(stream):
            status = torch.ones((), dtype=torch.int32, device="cuda")
            torch._assert_async(status, "SHM feedback receive failed")
        stream.synchronize()

    def device_pointer(self, host):
        pointer = ctypes.c_uint64()
        result = self.map_host(ctypes.byref(pointer), host.data_ptr(), 0)
        if result:
            raise RuntimeError(f"Feedback flag mapping failed: CUDA status {result}")
        return pointer.value

    def wait(self, stream, pointer):
        # CU_STREAM_WAIT_VALUE_EQ: one signal per transfer, never reset in flight.
        result = self.wait_value(stream.cuda_stream, pointer, 1, 1)
        if result:
            raise RuntimeError(f"Feedback stream wait failed: CUDA status {result}")

    def release(self, flag):
        self.store(flag.data_ptr(), 1, 3)  # GCC __ATOMIC_RELEASE.


class FeedbackGate:
    def __init__(self, driver, packed, payload_bytes):
        import torch

        if packed.numel() != payload_bytes + 4:
            raise ValueError("Feedback gate requires a trailing int32 status word")
        self.driver = driver
        self.packed = packed
        self.payload_bytes = payload_bytes
        self.host = torch.empty(packed.numel(), dtype=torch.uint8, pin_memory=True)
        self.host_status = self.host[payload_bytes:].view(torch.int32)
        self.host_status.zero_()
        self.flag = torch.zeros(1, dtype=torch.int32, pin_memory=True)
        self.flag_pointer = driver.device_pointer(self.flag)
        self.event = torch.cuda.Event()
        self.recorded = False
        self.released = False
        self.stream = None

    def prepost(self, stream, ready):
        import torch

        self.stream = stream
        with torch.cuda.stream(stream):
            stream.wait_event(ready)
            self.driver.wait(stream, self.flag_pointer)
            try:
                self.packed.copy_(self.host, non_blocking=True)
                status = self.packed[self.payload_bytes:].view(torch.int32).reshape(())
                torch._assert_async(status, "SHM feedback receive failed")
                self.event.record(stream)
                self.recorded = True
                self.packed.record_stream(stream)
            except BaseException:
                self.complete(False)
                raise
        return self.event

    def load_payload(self, address, length):
        if length != self.payload_bytes:
            raise ValueError("Feedback payload length mismatch")
        ctypes.memmove(self.host.data_ptr(), address, length)

    def complete(self, success):
        if self.released:
            raise RuntimeError("Feedback gate was signaled twice")
        try:
            # The worker can run outside the inference-mode scope that created
            # this storage. It only writes CPU memory, like load_payload().
            ctypes.c_int32.from_address(self.host_status.data_ptr()).value = int(success)
        finally:
            self.driver.release(self.flag)
            self.released = True

    def is_completed(self):
        return self.recorded and self.event.query()

    def synchronize(self):
        if self.recorded:
            self.event.synchronize()
        elif self.stream is not None:
            self.stream.synchronize()
