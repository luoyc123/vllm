"""Opt-in transport shim loaded by Python when this directory is PYTHONPATH."""

import os
import sys

# tvm_ffi launches this helper in a fresh Python interpreter when its optional
# DLPack addon is not cached.  Importing shm_transport in that interpreter
# imports vLLM, which imports tvm_ffi again and would launch another helper.
# Keep the transport shim enabled for every real vLLM process; suppress it
# only for this internal, standalone build script.
_script = os.path.normpath(sys.argv[0])
_is_tvm_ffi_dlpack_builder = _script.endswith(
    os.path.join("tvm_ffi", "utils", "_build_optional_torch_c_dlpack.py")
)

if os.environ.get("GAN_SHM_SPSC") == "1" and not _is_tvm_ffi_dlpack_builder:
    if os.environ.get("GAN_SHM_PP_DECODE_BALANCE", "0") == "1":
        try:
            from pp_decode_balance import install

            install()
        except Exception as exc:
            # Python otherwise logs sitecustomize exceptions and keeps serving
            # with the original scheduler, invalidating the intended A/B run.
            raise SystemExit(f"GAN_SHM_PP_DECODE_BALANCE failed: {exc}") from exc
    import shm_transport  # noqa: F401
    if os.environ.get("GAN_SHM_PROFILE_CLOCK_PROBE", "0") == "1":
        try:
            from profile_clock import install as install_clock_probe

            install_clock_probe()
        except Exception as exc:
            raise SystemExit(f"GAN_SHM_PROFILE_CLOCK_PROBE failed: {exc}") from exc
