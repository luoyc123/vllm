"""Inductor mm/addmm dispatch for Qwen3-VL down_proj (K=12288, N=4096) via cuBLASLt Split-K."""
import ctypes as C
import functools
import json
import os
from pathlib import Path
import torch

LIB_PATH = Path('/gemm_study/liblt_probe.so')
STATES = {}
HITS = 0
LIB = None
TARGET_SHAPES = (1, 2, 3, 4, 8, 12, 16, 20, 24, 28, 32)


def library():
    global LIB
    if LIB is None:
        LIB = C.CDLL(str(LIB_PATH))
        LIB.lt_set_reduction_mask.argtypes = [C.c_int]
        LIB.lt_create.argtypes = [C.c_int] * 4 + [C.c_size_t, C.c_int]
        LIB.lt_create.restype = C.c_void_p
        LIB.lt_count.argtypes = [C.c_void_p]
        LIB.lt_details.argtypes = [C.c_void_p, C.c_int, C.POINTER(C.c_int)]
        LIB.lt_workspace_required.argtypes = [C.c_void_p, C.c_int]
        LIB.lt_workspace_required.restype = C.c_size_t
        LIB.lt_run.argtypes = [C.c_void_p, C.c_int] + [C.c_void_p] * 6 + [C.c_int]
        LIB.lt_error.restype = C.c_char_p
    return LIB


def initialize(device=None):
    device = torch.cuda.current_device() if device is None else device
    if device in STATES:
        return STATES[device]
    assert not torch.cuda.is_current_stream_capturing(), 'Initialize before capture'
    lib = library()
    lib.lt_set_reduction_mask(-1)
    preferred_split = int(os.environ.get('QWEN_GEMM_SPLIT_K', '16'))
    plans = {}
    max_ws = 0
    for m in TARGET_SHAPES:
        plan = lib.lt_create(m, 4096, 12288, 0, 8 * 1024 * 1024, 64)
        assert plan, lib.lt_error()
        selected = None
        for target_split in (preferred_split, 5, 2):
            for i in range(lib.lt_count(plan)):
                attrs = (C.c_int * 7)()
                lib.lt_details(plan, i, attrs)
                a = list(attrs)
                if a[2] == target_split:
                    if selected is None or a[3] == 2:
                        selected = (i, a)
                        if a[3] == 2:
                            break
            if selected is not None:
                break
        if selected is not None:
            index, attrs = selected
            max_ws = max(max_ws, lib.lt_workspace_required(plan, index))
            plans[m] = (plan, index, attrs)
    work = torch.empty(max(max_ws, 4096), device=device, dtype=torch.uint8)
    w = torch.zeros(4096, 12288, device=device, dtype=torch.bfloat16)
    for m, (plan, index, _) in plans.items():
        x = torch.zeros(m, 12288, device=device, dtype=torch.bfloat16)
        r = torch.zeros(m, 4096, device=device, dtype=torch.bfloat16)
        y = torch.empty_like(r)
        code = lib.lt_run(plan, index, x.data_ptr(), w.data_ptr(), r.data_ptr(),
                          y.data_ptr(), work.data_ptr(), torch.cuda.current_stream().cuda_stream, 1)
        assert code == 0, lib.lt_error()
    torch.cuda.synchronize(device)
    state = dict(plans=plans, workspace=work)
    STATES[device] = state
    print('QWEN_GEMM_READY ' + json.dumps({
        'pid': os.getpid(), 'device': device, 'workspace_bytes': work.numel(),
        'plans': {str(m): v[2] for m, v in plans.items()},
    }), flush=True)
    return state


def install():
    from torch._inductor.select_algorithm import extern_kernels
    original = extern_kernels.addmm
    original_mm = extern_kernels.mm
    if getattr(original, '_qwen_split_k', False):
        return

    @functools.wraps(original)
    def addmm(residual, x, wt, *, beta=1, alpha=1, out=None):
        global HITS
        if (out is not None and x.is_cuda and x.dtype == torch.bfloat16
                and residual.dtype == wt.dtype == out.dtype == x.dtype
                and x.ndim == 2 and wt.shape == (12288, 4096) and x.shape[1] == 12288
                and residual.shape == out.shape == (x.shape[0], 4096)
                and x.stride() == (12288, 1) and wt.stride() == (1, 12288)
                and residual.stride() == out.stride() == (4096, 1)
                and x.device == wt.device == residual.device == out.device
                and alpha == 1 and beta == 1):
            state = STATES.get(x.device.index)
            if state is not None and x.shape[0] in state['plans']:
                plan, index, attrs = state['plans'][x.shape[0]]
                code = library().lt_run(plan, index, x.data_ptr(), wt.data_ptr(),
                                        residual.data_ptr(), out.data_ptr(),
                                        state['workspace'].data_ptr(),
                                        torch.cuda.current_stream().cuda_stream, 1)
                assert code == 0, library().lt_error()
                HITS += 1
                if HITS == 1:
                    print(f'QWEN_GEMM_FIRST_HIT op=addmm m={x.shape[0]} attrs={attrs}', flush=True)
                return out
        return original(residual, x, wt, beta=beta, alpha=alpha, out=out)

    addmm._qwen_split_k = True
    extern_kernels.addmm = addmm

    @functools.wraps(original_mm)
    def mm(x, wt, *, out=None):
        global HITS
        if (out is not None and x.is_cuda and x.dtype == torch.bfloat16
                and wt.dtype == out.dtype == x.dtype
                and x.ndim == 2 and wt.shape == (12288, 4096) and x.shape[1] == 12288
                and out.shape == (x.shape[0], 4096)
                and x.stride() == (12288, 1) and wt.stride() == (1, 12288)
                and out.stride() == (4096, 1) and x.device == wt.device == out.device):
            state = STATES.get(x.device.index)
            if state is not None and x.shape[0] in state['plans']:
                plan, index, attrs = state['plans'][x.shape[0]]
                code = library().lt_run(plan, index, x.data_ptr(), wt.data_ptr(),
                                        0, out.data_ptr(),
                                        state['workspace'].data_ptr(),
                                        torch.cuda.current_stream().cuda_stream, 0)
                assert code == 0, library().lt_error()
                HITS += 1
                if HITS == 1:
                    print(f'QWEN_GEMM_FIRST_HIT op=mm m={x.shape[0]} attrs={attrs}', flush=True)
                return out
        return original_mm(x, wt, out=out)

    extern_kernels.mm = mm
    from vllm.v1.worker.gpu_worker import Worker
    original_load = Worker.load_model

    @functools.wraps(original_load)
    def load(self, *args, **kwargs):
        result = original_load(self, *args, **kwargs)
        initialize()
        return result

    Worker.load_model = load
    print(f"QWEN_GEMM_INSTALLED pid={os.getpid()}", flush=True)