"""Optional fused Q/K rotary embeddings for Z-Image training."""

import torch
from diffusers.models.attention_dispatch import dispatch_attention_fn
from diffusers.models.transformers.transformer_z_image import ZSingleStreamAttnProcessor

from ...blocks import transformer_blocks


def _native_rotary(tensor, frequencies):
    with torch.amp.autocast("cuda", enabled=False):
        pairs = torch.view_as_complex(tensor.float().reshape(*tensor.shape[:-1], -1, 2))
        return torch.view_as_real(pairs * frequencies.unsqueeze(2)).flatten(3).type_as(tensor)


class ZImageTrainingAttnProcessor(ZSingleStreamAttnProcessor):
    def __init__(self, previous, rotate_qk):
        super().__init__()
        self.rotate_qk = rotate_qk
        self._attention_backend = previous._attention_backend
        self._parallel_config = previous._parallel_config

    def __call__(self, attn, hidden_states, encoder_hidden_states=None, attention_mask=None, freqs_cis=None):
        if not attn.training or not hidden_states.is_cuda or freqs_cis is None:
            return super().__call__(attn, hidden_states, encoder_hidden_states, attention_mask, freqs_cis)

        query = attn.to_q(hidden_states).unflatten(-1, (attn.heads, -1))
        key = attn.to_k(hidden_states).unflatten(-1, (attn.heads, -1))
        value = attn.to_v(hidden_states).unflatten(-1, (attn.heads, -1))
        if attn.norm_q is not None:
            query = attn.norm_q(query)
        if attn.norm_k is not None:
            key = attn.norm_k(key)

        rotated = self.rotate_qk(query, key, freqs_cis)
        if rotated is None:
            rotated = _native_rotary(query, freqs_cis), _native_rotary(key, freqs_cis)
        query, key = rotated
        if attention_mask is not None and attention_mask.ndim == 2:
            attention_mask = attention_mask[:, None, None, :]
        output = dispatch_attention_fn(
            query,
            key.to(query.dtype),
            value,
            attn_mask=attention_mask,
            dropout_p=0.0,
            is_causal=False,
            backend=self._attention_backend,
            parallel_config=self._parallel_config,
        )
        output = attn.to_out[0](output.flatten(2, 3).to(query.dtype))
        if len(attn.to_out) > 1:
            output = attn.to_out[1](output)
        return output


def configure_qk_rope(blocks, rotate_qk):
    for block in blocks:
        attention = block.attention
        previous = attention.get_processor()
        if type(previous) is ZSingleStreamAttnProcessor:
            attention.set_processor(ZImageTrainingAttnProcessor(previous, rotate_qk))


def configure(transformer, features):
    if "qk_rope" in features:
        from lightx2v_train.runtime.ops.fusion.metax.complex_rope import complex_qk_rope

        configure_qk_rope(transformer_blocks(transformer), complex_qk_rope)
