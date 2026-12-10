"""MetaX fused Q/K rotary embeddings with Diffusers-compatible BF16 gradients."""

import torch
import triton
import triton.language as tl


@triton.jit
def _bf16_payload(value):
    # Round FP32 ties to even and preserve NaNs.
    bits = value.to(tl.float32).to(tl.uint32, bitcast=True)
    upper = bits >> 16
    rounded = (bits + 0x7FFF + (upper & 1)) >> 16
    return tl.where((bits & 0x7FFFFFFF) > 0x7F800000, upper | 0x40, rounded)


@triton.jit
def _bf16_rounded_as_f32(value):
    return (_bf16_payload(value) << 16).to(tl.float32, bitcast=True)


@triton.jit
def _rotate_qk(Query, Key, RotatedQuery, RotatedKey, Cosine, Sine, pair_count, HEADS: tl.constexpr, HALF: tl.constexpr, BACKWARD: tl.constexpr, TILE: tl.constexpr):
    pair = tl.program_id(0) * TILE + tl.arange(0, TILE)
    token = pair // (HEADS * HALF)
    channel = pair % HALF
    use_query = tl.program_id(1) == 0
    source = tl.where(use_query, Query, Key) + pair * 2
    destination = tl.where(use_query, RotatedQuery, RotatedKey) + pair * 2
    valid = pair < pair_count

    frequency = 2 * (token * HALF + channel)
    cos_even = tl.load(Cosine + frequency, mask=valid, other=0)
    cos_odd = tl.load(Cosine + frequency + 1, mask=valid, other=0)
    sin_even = tl.load(Sine + frequency, mask=valid, other=0)
    sin_odd = tl.load(Sine + frequency + 1, mask=valid, other=0)
    even = tl.load(source, mask=valid, other=0).to(tl.float32)
    odd = tl.load(source + 1, mask=valid, other=0).to(tl.float32)
    if BACKWARD:
        # The eager cosine and sine branches each round before their gradients are added.
        rotated_even = _bf16_rounded_as_f32(even * cos_even) + _bf16_rounded_as_f32(odd * sin_odd)
        rotated_odd = _bf16_rounded_as_f32(odd * cos_odd) - _bf16_rounded_as_f32(even * sin_even)
    else:
        rotated_even = even * cos_even - odd * sin_even
        rotated_odd = odd * cos_odd + even * sin_odd

    destination = destination.to(tl.pointer_type(tl.uint16))
    tl.store(destination, _bf16_payload(rotated_even).to(tl.uint16), mask=valid)
    tl.store(destination + 1, _bf16_payload(rotated_odd).to(tl.uint16), mask=valid)


def _rotate(query, key, cosine, sine, *, backward):
    heads, width = query.shape[-2:]
    query_out = torch.empty_like(query, memory_format=torch.contiguous_format)
    key_out = torch.empty_like(key, memory_format=torch.contiguous_format)
    pair_count = query.numel() // 2
    tile = 256
    _rotate_qk[(triton.cdiv(pair_count, tile), 2)](
        query.contiguous(),
        key.contiguous(),
        query_out,
        key_out,
        cosine,
        sine,
        pair_count,
        heads,
        width // 2,
        backward,
        tile,
        enable_fp_fusion=False,
    )
    return query_out, key_out


class _HunyuanQKRoPE(torch.autograd.Function):
    @staticmethod
    def forward(ctx, query, key, cosine, sine):
        ctx.save_for_backward(cosine, sine)
        return _rotate(query, key, cosine, sine, backward=False)

    @staticmethod
    def backward(ctx, grad_query, grad_key):
        cosine, sine = ctx.saved_tensors
        grad_query, grad_key = _rotate(grad_query, grad_key, cosine, sine, backward=True)
        return grad_query, grad_key, None, None


def hunyuan_video_qk_rope(query, key, frequencies):
    """Rotate BF16 video Q/K, or return None for the eager fallback."""
    if (
        not query.is_cuda
        or query.ndim != 4
        or query.shape != key.shape
        or query.size(0) != 1
        or not query.numel()
        or query.size(-1) % 2
        or query.dtype != torch.bfloat16
        or key.dtype != query.dtype
        or query.device != key.device
    ):
        return None
    cosine, sine = frequencies
    expected_shape = (query.size(1), query.size(-1))
    if any(table.shape != expected_shape or table.dtype != torch.float32 or table.device != query.device or table.requires_grad or not table.is_contiguous() for table in (cosine, sine)):
        return None
    return _HunyuanQKRoPE.apply(query, key, cosine, sine)
