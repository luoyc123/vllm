"""BF16 QK RMSNorm + Qwen MRoPE + paged KV append, adapted for vLLM 0.33.0 + FlashInfer.

Experimental, opt-in runtime integration. Original vLLM and GPU Suffix files are never edited.
"""
import torch
import triton
import triton.language as tl
from triton.language.extra.cuda import libdevice


@triton.jit
def _qknorm_mrope_kv(
    QKV, POS, QW, KW, CS, QOUT, KC, VC, SLOTS,
    T: tl.constexpr, HQ: tl.constexpr, HK: tl.constexpr, D: tl.constexpr,
    QKV_S0: tl.constexpr, PS0: tl.constexpr, PS1: tl.constexpr,
    MULTI: tl.constexpr, INTERLEAVED: tl.constexpr,
    SEC0: tl.constexpr, SEC1: tl.constexpr, SEC2: tl.constexpr,
    CS_S0: tl.constexpr, CS_S1: tl.constexpr, MAX_POS: tl.constexpr,
    K0: tl.constexpr, K1: tl.constexpr, K2: tl.constexpr, K3: tl.constexpr,
    V0: tl.constexpr, V1: tl.constexpr, V2: tl.constexpr, V3: tl.constexpr,
    PAGE: tl.constexpr, NUM_BLOCKS: tl.constexpr, NSLOTS: tl.constexpr,
    WRITE_CACHE: tl.constexpr, EPS: tl.constexpr,
):
    token = tl.program_id(0)
    head = tl.program_id(1)
    d = tl.arange(0, D)
    is_k = head >= HQ
    local_head = tl.where(is_k, head - HQ, head)
    offset = tl.where(is_k, HQ * D, 0) + local_head * D
    x = tl.load(QKV + token * QKV_S0 + offset + d).to(tl.float32)
    inv = libdevice.rsqrt(tl.sum(x * x, 0) / D + EPS)
    weight = tl.load(tl.where(is_k, KW, QW) + d).to(tl.float32)
    y = (x * inv) * weight
    partner = tl.gather(y, (d + D // 2) % D, axis=0)
    pair = d % (D // 2)
    axis = tl.full((D,), 0, tl.int32)
    if MULTI:
        if INTERLEAVED:
            axis = tl.where((pair % 3 == 1) & (pair < 3 * SEC1), 1, axis)
            axis = tl.where((pair % 3 == 2) & (pair < 3 * SEC2), 2, axis)
        else:
            axis = tl.where(pair < SEC0, 0, tl.where(pair < SEC0 + SEC1, 1, 2))
    position = tl.load(POS + axis * PS0 + token * PS1)
    valid_pos = (position >= 0) & (position < MAX_POS)
    cos = tl.load(CS + position * CS_S0 + pair * CS_S1, valid_pos, other=1).to(tl.float32)
    sin = tl.load(CS + position * CS_S0 + (pair + D // 2) * CS_S1, valid_pos, other=0).to(tl.float32)
    sign = tl.where(d < D // 2, -1., 1.)
    rotated = y * cos + sign * partner * sin
    if head < HQ:
        tl.store(QOUT + token * HQ * D + head * D + d, rotated)
    elif WRITE_CACHE:
        slot = tl.load(SLOTS + token, token < NSLOTS, other=-1)
        valid = (slot >= 0) & (slot < NUM_BLOCKS * PAGE)
        block = slot // PAGE
        row = slot % PAGE
        tl.store(KC + block * K0 + row * K1 + local_head * K2 + d * K3, rotated, valid)
        raw_v = tl.load(QKV + token * QKV_S0 + (HQ + HK) * D + local_head * D + d)
        tl.store(VC + block * V0 + row * V1 + local_head * V2 + d * V3, raw_v, valid)


def fused_qknorm_mrope_kv(qkv, positions, q_weight, k_weight, cos_sin,
                          key_cache=None, value_cache=None, slot_mapping=None,
                          *, num_q_heads=32, num_kv_heads=8, eps=1e-6,
                          sections=(24, 20, 20), interleaved=True, num_warps=1):
    """Return Q; write K/V for valid slots only. Cache views use [block,page,head,D]."""
    assert qkv.is_cuda and qkv.dtype == torch.bfloat16
    assert qkv.ndim == 2 and qkv.stride(1) == 1
    assert q_weight.numel() == 128 and k_weight.numel() == 128
    assert qkv.shape[1] == (num_q_heads + 2 * num_kv_heads) * 128
    assert positions.ndim in (1, 2) and positions.shape[-1] == qkv.shape[0]
    assert positions.ndim == 1 or positions.shape[0] == 3
    assert sum(sections) == 64 and cos_sin.shape[1] == 128
    assert cos_sin.dtype == qkv.dtype
    t = qkv.shape[0]
    q = torch.empty((t, num_q_heads * 128), device=qkv.device, dtype=qkv.dtype)
    write = key_cache is not None and key_cache.numel() > 0 and slot_mapping is not None
    if write:
        assert key_cache.dtype == value_cache.dtype == torch.bfloat16
        assert key_cache.shape == value_cache.shape and key_cache.ndim == 4
        assert key_cache.shape[2:] == (num_kv_heads, 128)
        assert slot_mapping.is_cuda and slot_mapping.dtype == torch.int64
        assert slot_mapping.ndim == 1 and slot_mapping.stride(0) == 1
        ks = key_cache.stride()
        vs = value_cache.stride()
        blocks, page = key_cache.shape[:2]
        nslots = slot_mapping.numel()
    else:
        key_cache = value_cache = q
        slot_mapping = positions
        ks = vs = (0, 0, 0, 0)
        blocks = page = nslots = 0
    if t:
        _qknorm_mrope_kv[(t, num_q_heads + num_kv_heads)](
            qkv, positions, q_weight, k_weight, cos_sin, q, key_cache, value_cache, slot_mapping,
            t, num_q_heads, num_kv_heads, 128, qkv.stride(0),
            positions.stride(0) if positions.ndim == 2 else 0, positions.stride(-1),
            positions.ndim == 2, interleaved, *sections, cos_sin.stride(0), cos_sin.stride(1), cos_sin.shape[0],
            *ks, *vs, page, blocks, nslots, write, eps, num_warps=num_warps, enable_fp_fusion=True)
    return q


def install():
    """Patch eligible Qwen3 language-attention layers in this server process."""
    import os
    from vllm.model_executor.layers.attention.attention import (
        LayerNameType,
        _encode_layer_name,
        _resolve_layer_name,
        get_attention_context,
    )
    from vllm.model_executor.models.qwen3 import Qwen3Attention
    from vllm.utils.torch_utils import direct_register_custom_op

    logged = False

    def op(qkv: torch.Tensor, positions: torch.Tensor, qw: torch.Tensor,
           kw: torch.Tensor, cs: torch.Tensor, layer_name: LayerNameType,
           eps: float) -> torch.Tensor:
        nonlocal logged
        resolved = _resolve_layer_name(layer_name)
        _, layer, cache, slots = get_attention_context(resolved)
        assert layer.attn_backend.get_name() == 'FLASHINFER'
        assert layer.kv_cache_dtype in ('auto', 'bfloat16')
        assert layer.kv_sharing_target_layer_name is None
        assert layer.query_quant is None
        if cache.numel() and slots is not None:
            kc, vc = cache.transpose(1, 2).split(128, dim=-1)
        else:
            kc = vc = None
        if not logged and cache.numel() and slots is not None:
            print(
                f"QWEN_FUSED_MROPE_KV_FIRST_HIT pid={os.getpid()} layer={resolved} "
                f"cache_shape={list(cache.shape)} slots={slots.numel()} "
                f"capturing={torch.cuda.is_current_stream_capturing()}",
                flush=True,
            )
            logged = True
        return fused_qknorm_mrope_kv(qkv, positions, qw, kw, cs, kc, vc, slots, eps=eps)

    def fake(qkv, positions, qw, kw, cs, layer_name, eps):
        return torch.empty((qkv.shape[0], 32 * 128), device=qkv.device, dtype=qkv.dtype)

    direct_register_custom_op(
        op_name='qwen_fused_mrope_kv',
        op_func=op,
        fake_impl=fake,
    )

    original = Qwen3Attention.forward

    def forward(self, positions, hidden_states):
        rope = self.rotary_emb
        eligible = (
            self.num_heads == 32
            and self.num_kv_heads == 8
            and self.head_dim == 128
            and getattr(rope, 'mrope_interleaved', False)
            and tuple(getattr(rope, 'mrope_section', ())) == (24, 20, 20)
            and self.attn.attn_backend.get_name() == 'FLASHINFER'
            and self.attn.kv_cache_dtype in ('auto', 'bfloat16')
            and self.attn.kv_sharing_target_layer_name is None
            and self.attn.query_quant is None
        )
        if not eligible:
            if not getattr(forward, "_logged_ineligible", False):
                forward._logged_ineligible = True
                print(
                    f"QWEN_FUSED_MROPE_KV_SKIPPED h={self.num_heads} kv={self.num_kv_heads} d={self.head_dim} "
                    f"interleaved={getattr(rope, 'mrope_interleaved', None)} sec={getattr(rope, 'mrope_section', None)} "
                    f"backend={self.attn.attn_backend.get_name()} kv_dtype={self.attn.kv_cache_dtype}",
                    flush=True,
                )
            return original(self, positions, hidden_states)
        qkv, _ = self.qkv_proj(hidden_states)
        cs = rope._match_cos_sin_cache_dtype(qkv)
        layer_arg = self.attn.layer_name if self.attn.use_direct_call else _encode_layer_name(self.attn.layer_name)
        q = torch.ops.vllm.qwen_fused_mrope_kv(
            qkv,
            positions,
            self.q_norm.weight,
            self.k_norm.weight,
            cs,
            layer_arg,
            self.q_norm.variance_epsilon,
        )
        attn_output = self.attn(q, None, None)
        output, _ = self.o_proj(attn_output)
        return output

    Qwen3Attention.forward = forward
    print(f"QWEN_FUSED_MROPE_KV_INSTALLED pid={os.getpid()}", flush=True)