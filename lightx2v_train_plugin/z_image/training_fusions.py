"""Select the fusion installer provided by the training host."""

from importlib.util import find_spec

if find_spec("lightx2v_train.runtime.ops.fusion") is not None:
    from lightx2v_train.runtime.ops.fusion import apply_training_fusions as apply_training_fusions
else:
    from lightx2v_train.runtime.backend import get_backend

    # The older MetaX host exposes the RoPE kernel without a fusion dispatcher.
    def apply_training_fusions(transformer, config):
        if get_backend().name != "metax_cuda":
            return
        ops = config.get("runtime", {}).get("ops", {})
        fusion = ops.get("fusion", {})
        if "metax" in fusion:
            features = fusion["metax"]
            if not isinstance(features, list) or any(name != "qk_rope" for name in features):
                raise ValueError("runtime.ops.fusion.metax for Z-Image supports only qk_rope.")
        else:
            enabled = ops.get("z_image_fused_qk_rope", False)
            if not isinstance(enabled, bool):
                raise ValueError("runtime.ops.z_image_fused_qk_rope must be a boolean.")
            features = ["qk_rope"] if enabled else []
        if features:
            from lightx2v_train.runtime.ops.video_qk_rope import complex_qk_rope

            from .blocks import transformer_blocks
            from .ops.fusion.metax import configure_qk_rope

            configure_qk_rope(transformer_blocks(transformer), complex_qk_rope)
