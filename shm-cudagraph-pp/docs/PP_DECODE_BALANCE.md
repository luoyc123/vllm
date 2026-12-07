# Configurable async PP decode balancing

Adaptation of [vllm-project/vllm#57433](https://github.com/vllm-project/vllm/pull/57433),
commit `795766d`, for the installed vLLM 0.27.1 / 0.27.1+rocm723.

`pp_decode_balance.py` installs a decode-only request limit in memory for MRV2 +
AsyncScheduler + PP>1. Select the limit with
`GAN_SHM_PP_DECODE_BALANCE_MODE`:

| Mode | Per-step decode limit |
| --- | --- |
| `dynamic` (default) | `max(1, ceil(resident_decode_requests / pipeline_parallel_size))` |
| `fixed` | `ceil(max_num_seqs / pipeline_parallel_size)` (the original PR backport) |

Resident decodes include RUNNING requests temporarily ineligible under the PP
step cadence. Prefills and requests still in WAITING do not inflate the dynamic
limit. Either limit is frozen at the start of each schedule step.
Prefill, chunked prefill and prompt-completing chunks keep their existing limits.
RUNNING and resumed WAITING decodes share the same per-step counter; priority
preemption restores a selected decode's slot. PP1, MRV1 and synchronous scheduling
retain the full decode limit. The SHM protocol and transport are unchanged.

## Run and compare

The `cudagraph_{nv,amd}_model.sh`, `profile_{nv,amd}_model_cudagraph.sh`,
and sweep scripts pass the selected mode to both containers. To compare modes,
set the same host environment variable before starting each rank in its usual
terminal:

```bash
GAN_SHM_PP_DECODE_BALANCE_MODE=fixed ./cudagraph_amd_model.sh
GAN_SHM_PP_DECODE_BALANCE_MODE=fixed ./cudagraph_nv_model.sh
```

Use `dynamic` in place of `fixed` for the current behavior. Both launch scripts
default to `dynamic`. Restart both vLLM processes after changing the mode; no
container or native-library rebuild is needed. Startup prints the selected mode:

```text
GAN_SHM_PP_DECODE_BALANCE loaded: fixed vLLM PR #57433
```

For an unpatched baseline, change `-e GAN_SHM_PP_DECODE_BALANCE=1` to `0`
in both launch scripts. The Docker arguments in those scripts set the flag
explicitly, so an outer shell environment variable does not override it.

Run these commands in separate terminals, following the existing SHM
initialization/startup procedure. For other launch scripts, explicitly pass
`-e GAN_SHM_PP_DECODE_BALANCE=1` and
`-e GAN_SHM_PP_DECODE_BALANCE_MODE=fixed` (or `dynamic`) to `docker exec`.
The startup shim requires
`GAN_SHM_SPSC=1` and `PYTHONPATH=/work/patch_shm` as before. The balancing flag
defaults to off when not supplied.

With `max_num_seqs=8` and PP2, both modes allow four decodes when eight are
resident. With two resident decodes, `dynamic` allows one per step and `fixed`
allows up to four. With `max_num_seqs=256`, `fixed` allows up to 128 per step
while `dynamic` continues to follow the resident decode count. Total RUNNING
capacity remains max_num_seqs. Mixed/prefill batches may exceed the decode limit.
Keep the layer partition, workload and other settings identical for A/B runs;
compare output throughput, ITL/TPOT, cohort sizes and actual GPU graph gaps.

## Compatibility and validation

Installation checks the exact original schedule-function and AsyncScheduler
source hashes, then inserts the upstream logic at seven checked locations.
It does not overwrite the installed package. If either source has changed,
startup aborts with `GAN_SHM_PP_DECODE_BALANCE failed` instead of silently
running an unpatched benchmark. Review/update the backport when upgrading vLLM.

CPU-side tests execute the real installed scheduler without loading weights or
launching GPU kernels. They use the local model configuration:

```bash
docker exec -e GAN_SHM_SPSC=0 -e GAN_SHM_PP_DECODE_BALANCE=0 \
  -e PYTHONPATH=/work/patch_shm -e PYTHONDONTWRITEBYTECODE=1 \
  -e VLLM_USE_V2_MODEL_RUNNER=1 linshuili-vllm-nv \
  python3 -m pytest -q -p no:cacheprovider /work/tests/test_pp_decode_balance.py
```

Replace the container name with `linshuili-vllm-amd` to check the ROCm build.
The tests cover uncapped prefill, chunk boundaries, PP2/PP4 and uneven capacities,
request completion, WAITING resumption, priority-preemption rollback, unaffected
scheduling modes, baseline behavior, idempotence and source-version rejection.
