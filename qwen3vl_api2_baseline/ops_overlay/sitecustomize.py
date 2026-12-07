import os
if os.environ.get('QWEN_FUSED_MROPE_KV') == '1':
    try:
        import fused_mrope_kv
        fused_mrope_kv.install()
    except Exception:
        import traceback
        traceback.print_exc()
        os._exit(91)
if os.environ.get('QWEN_DOWN_SPLIT_K') == '1':
    try:
        import gemm_down_hook
        gemm_down_hook.install()
    except Exception:
        import traceback
        traceback.print_exc()
        os._exit(92)