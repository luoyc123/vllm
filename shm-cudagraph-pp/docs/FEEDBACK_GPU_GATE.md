# Feedback GPU gate

## What changes

The old feedback receiver allocates output tensors and starts a background
receive. `get_prev_sampled_outputs()` then calls `future.result()` on the model
thread, waiting for metadata, payload readiness and H2D submission before CPU
input preparation can continue. Fused DMA plus early metadata alone does not
remove this wait.

The new CUDA receiver preposts this chain on the feedback broadcast stream:

```text
main-stream ready event
  -> wait for a receiver-local pinned signal to equal 1
  -> H2D from private pinned staging memory, including an int32 status
  -> asynchronous status assertion
  -> completion event
```

The completion event is recorded before `receive()` returns. The original
vLLM `get_prev_sampled_outputs()` can therefore insert its normal GPU event
dependency and return immediately. Independent CPU input preparation can run
while feedback is still in flight. GPU kernels that need sampled outputs
remain ordered after their H2D and status check.

The background worker waits for metadata and DMA readiness, validates the
expected token/count descriptors, and copies the payload from SHM into private
pinned memory. It returns the SHM slot, writes success status and publishes the
local signal with a CPU release atomic. No GPU API is needed in this worker.
Each transfer has its own signal; its pinned storage and GPU destination are
retained until the preposted completion event finishes, including when vLLM
discards all rows because requests were freed.

The AMD sender keeps the existing fused + early metadata path and wire format.
This does not require cross-vendor GPU atomics or shared CUDA/HIP events. The
signal is a separate CUDA-mapped pinned allocation, not a SHM control page.
The CUDA driver interface is documented in
[Stream Memory Operations](https://docs.nvidia.com/cuda/archive/13.4.2/cuda-driver-api/cuda_driver_api/group__CUDA__MEMOP.html).

## Configuration

All eight run/profile scripts pass through `GAN_SHM_FEEDBACK_GPU_GATE`:

| Value | Behavior |
| --- | --- |
| `auto` (default) | Enable on a supported CUDA receiver with packed receive; otherwise log a reason once and retain the host-wait path. |
| `0` | Use the previous implementation for comparison. |
| `1` | Require the CUDA gate; report an initialization error if unavailable. |

The gate requires `GAN_SHM_PACKED_RECV=1`, CUDA mapped pinned host memory,
`cuStreamWaitValue32_v2`, and `libatomic`. HIP receivers currently use the host
fallback. The AMD feedback sender does not initialize or need the gate.
No native-library rebuild is needed. Load the changed Python files through
the usual two-rank launch procedure. Existing running workers keep their
already imported implementation until restarted.

For example, select the rank0 comparison mode before launching both ranks
through the usual SHM initialization procedure:

```bash
GAN_SHM_FEEDBACK_GPU_GATE=0 bash cudagraph_nv_model.sh
# Or require the new path:
GAN_SHM_FEEDBACK_GPU_GATE=1 bash cudagraph_nv_model.sh
```

On success rank0 logs `SHM feedback GPU gate enabled (CUDA)`. With profiling
enabled, the new path has `CROSS_PP::FEEDBACK::GPU_GATE_PREPOST` and
`CROSS_PP::FEEDBACK::GPU_GATE_ERROR_CHECK`; it removes the main-thread
`CROSS_PP::FEEDBACK::PENDING_FUTURE_WAIT`. The background metadata/ready waits
remain. Judge overlap using CPU preparation and the actual GPU kernels,
including timestamp correction when comparing CUDA and ROCm traces.

## Costs and errors

There is one additional small CPU payload copy, private pinned memory per
in-flight transfer, four extra H2D bytes, and one status-check kernel. The gate
does not eliminate the sender's D2H, receiver's H2D or a genuine GPU dependency
on the previous sampled output. End-to-end latency gains depend on how much
independent CPU work can overlap this interval.

If the worker fails, it marks the channel failed and releases the signal with
failure status. An already-finished future surfaces its error on the CPU;
otherwise the queued device assertion aborts before dependent GPU consumers.
A device assertion invalidates that worker's CUDA context and requires worker
restart. Startup warms the assertion kernel before any unreleased wait, so
CUDA lazy kernel loading cannot block initialization behind that wait.

## Isolated hardware check

With CUDA and HIP vLLM containers already running with `--ipc=host`:

```bash
python3 tests/check_feedback_gpu_gate.py \
  --nv-container shm-cg-repro-4090 --amd-container shm-cg-repro-7900xt
python3 tests/check_feedback_gpu_gate.py \
  --nv-container shm-cg-repro-4090 --amd-container shm-cg-repro-7900xt --baseline
```

The driver stages this checkout into unique temporary container directories
and uses a unique SHM session. Existing model processes and their imported
code are not changed. The gate check uses the installed vLLM `PPHandler` in
inference mode, tests varying batches, partial masks, reused request indices,
obsolete batches, source overwrite, two-slot recycling and multiple pending
receives. A handshake prevents the AMD producer from sending until rank0 CPU
consumption has returned, proving the absence of a host payload wait.

The final malformed packet deliberately triggers a device assertion in the
isolated test child; its expected assertion message is followed by a PASS
line. The baseline check instead verifies CPU error propagation. These checks
validate transport and ordering, not full-model TPOT or throughput.
