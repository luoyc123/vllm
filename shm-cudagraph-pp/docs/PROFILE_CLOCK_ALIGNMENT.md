# ROCTracer trace clock alignment

The current AMD trace stack (torch 2.11.0+gitd0c8b1f, ROCm 7.2.3,
ROCTracer 4.1) can report GPU copies ending about 5.9 ms **after** the CPU has
returned from synchronizing an event recorded after those copies. This violates
the program's event dependency and makes raw CPU/GPU or cross-rank gaps unsafe
to interpret.

The exact underlying cause is not established. A tested `getTimeOffset`
interposer using 101 samples and a 57 ns calibration bracket did **not** remove
the discrepancy. That experiment was removed; no PyTorch library or running
server was patched. A single preempted Kineto calibration is therefore not an
adequate explanation of the observed bias.

## Existing single-request trace

The original remains `rank1fused0early1.gz`. Open the new
`rank1fused0early1.clock_fixed.approx.gz` beside the original rank0 trace.

The corrected copy shifts GPU timestamps by -5987.295 us. It leaves CPU events
and every event duration unchanged, and shifts GPU annotation ranges and GPU
ends of CPU-to-GPU flow links consistently. Its metadata records the correction.

349 native-publisher copy/event chains constrain the feasible shift to
[-6053.675, -5920.914] us: a 132.761 us interval. The midpoint is an **estimate**,
not a uniquely recovered clock offset. These historical anchors rely on the
unchanged `native/gpu_copy.c` publication protocol because ROCTracer does not
export the event handles needed to establish event identity directly.

Audit a historical trace without writing anything:

```bash
python3 tools/repair_rocm_trace_clock.py rank1fused0early1.gz \
  --shm-native-publisher
```

To create another correction, add `--output` with a new filename. The tool rejects
existing outputs, repeated corrections, insufficient anchors and inconsistent
constant-offset constraints. Never apply an AMD correction to the NVIDIA trace.

## Subsequent profiles

Both `profile_amd_model.sh` and `profile_amd_model_cudagraph.sh` now pass:

```bash
-e GAN_SHM_PROFILE_CLOCK_PROBE=1
```

Restart the AMD vLLM process through the profiling script to load the hook. No
native rebuild, LD_PRELOAD, PyTorch rebuild or NVIDIA change is needed. The
currently running server is unaffected by editing the scripts.

At profile start and stop, the hook records eight `CLOCK_PROBE::start::*` and
eight `CLOCK_PROBE::stop::*` scopes. Each scope contains exactly one 64 KiB H2D
copy into a private allocation, followed by an event record and host synchronize.
The stop hook also adds 20 ms of CPU padding before export to retain GPU records
whose timestamps are a few milliseconds late. These operations occur at profile
boundaries, outside the inference loop. Exclude the probe/padding regions when
measuring workload latency. This workflow targets immediate start/stop torch
profiling, not delayed or cyclic capture schedules.

After profiling, use the new rank1 filename:

```bash
python3 tools/repair_rocm_trace_clock.py rank1.NEW.pt.trace.json.gz \
  --output rank1.NEW.clock_fixed.approx.gz
```

Explicit probes take precedence over inferred publisher chains. The tool needs
captured probes at both boundaries and fits a constant shift that satisfies all
of them. Its reported interval is the available precision; it refuses to invent
a shift if the constraints do not overlap. It uses copy/synchronize dependencies,
not neighboring rank kernels or an assumed NCCL latency, as the target.

Disable the boundary hook with `GAN_SHM_PROFILE_CLOCK_PROBE=0` in the Docker
arguments. This disables anchors only; it does not fix the raw profiler clock.

## Validation

```bash
python3 -m unittest discover -s tests -p test_trace_clock_repair.py -v
bash -n profile_amd_model.sh profile_amd_model_cudagraph.sh
```

An independent GPU diagnostic is available without loading model weights:

```bash
docker exec -e GAN_SHM_SPSC=0 -e GAN_SHM_PP_DECODE_BALANCE=0 \
  linshuili-vllm-amd python3 /work/tools/profile_clock_probe.py \
  /tmp/clock_probe.json
```

It uses the same boundary-probe implementation as the worker hook. A nonzero
exit after printing `causally_aligned_with_2us_tolerance: false` means the raw
timestamps failed the causal check; repair a copy of that file before inspecting
cross-domain gaps. Original raw traces remain the evidence for diagnosing the
profiler itself.
