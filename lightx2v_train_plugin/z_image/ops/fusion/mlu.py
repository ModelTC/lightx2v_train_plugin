import torch
from diffusers.models.transformers.transformer_z_image import RopeEmbedder

from ...blocks import transformer_blocks


class _MluRopeEmbedder(RopeEmbedder):
    @staticmethod
    def precompute_freqs_cis(dim, end, theta=256.0):
        # MLU's advanced indexing requires real-valued tables. Preserve the
        # complex64 layout expected by Diffusers after gathering the positions.
        tables = RopeEmbedder.precompute_freqs_cis(dim, end, theta)
        return [torch.view_as_real(table).flatten(-2) for table in tables]

    def __call__(self, ids):
        pairs = super().__call__(ids).unflatten(-1, (-1, 2))
        return torch.view_as_complex(pairs)


def prepare_rope_embedder(transformer):
    rope = transformer.rope_embedder
    transformer.rope_embedder = _MluRopeEmbedder(rope.theta, rope.axes_dims, rope.axes_lens)


def configure(transformer, features):
    if "rms_norm" in features:
        from lightx2v_train.runtime.ops.fusion.mlu.normalization import enable_rms_norm

        enable_rms_norm(transformer_blocks(transformer))
