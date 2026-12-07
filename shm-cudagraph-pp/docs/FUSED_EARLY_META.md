# Fused DMA with early metadata

The forward and feedback senders both support:

```bash
GAN_SHM_FUSED=1
GAN_SHM_EARLY_META=1
```

The CUDA Graph run/profile launch scripts enable both flags on both ranks.
The fused path also requires the existing `GAN_SHM_D2D_STAGE=1`,
`GAN_SHM_RAW_DMA=1` and `GAN_SHM_NATIVE_PUBLISHER=1` settings. Other combinations
keep their existing fallback paths.

After taking a free slot, the fused sender prepares CPU payloads, writes the
header/metadata, retains tensor references, and publishes the metadata queue.
It then submits the existing native fused D2D/event/D2H operation. The receiver
can allocate targets and prepare the model before payload completion; it still
waits for the matching ready slot before reading payload or submitting H2D.

The native publisher continues to publish ready only after D2H completion.
The ordinary receiver returns the slot to free only after H2D completion;
the [feedback GPU gate](FEEDBACK_GPU_GATE.md) instead copies payload into
private pinned memory before returning the SHM slot. Existing
sequence checks and source-safe events are retained. A submission exception
after metadata publication marks the channel failed and wakes a peer waiting
for ready.

No native-library rebuild is needed. Load the Python change and matching flags
by following the normal SHM initialization and two-rank restart procedure.
Early metadata alone does not remove the feedback main-thread
`PENDING_FUTURE_WAIT`. The separate [feedback GPU gate](FEEDBACK_GPU_GATE.md)
removes that host dependency on supported CUDA receivers.

## Transport check

With the two containers already running and the repository mounted at `/work`:

```bash
python3 tests/check_fused_early_meta.py
```

Use `--nv-container` and `--amd-container` for different container names. The
check creates and removes a unique SHM session. Each direction sends 12 packets
through two slots, covering GPU tensors, mixed CPU/GPU payloads, noncontiguous
sources, empty tensors and CPU-only fallbacks. It overwrites original sources
after the source-safe handle and checks the received values.

For fused packets, DMA submission is gated until the receiving process has read
metadata. This proves the receiver does not need payload completion to obtain
metadata. Finally, a submit failure after metadata publication checks that the
peer aborts its ready wait. No model weights are loaded and existing model
processes are not restarted. This validates transport behavior, not end-to-end
model latency or throughput.
