"""Z-Image training matmul costs for the single-image flow-matching path."""

from diffusers.models.transformers.transformer_z_image import SEQ_MULTI_OF
from lightx2v_train.runtime.mfu_ops import attention, linear


def _trainable(module):
    return module is not None and any(p.requires_grad for p in module.parameters())


def _stack(layers, dx, time_grad):
    """Compile the cost per sample as constant + linear * S + quadratic * S²."""
    fixed = per_token = per_pair = 0
    for layer in layers:
        if layer.modulation:
            cost, mod_grad = linear(layer.adaLN_modulation[0], 1, time_grad)
            fixed += cost
            dx = dx or mod_grad

        attn = layer.attention
        norm_grad = dx or _trainable(layer.attention_norm1)
        q, dq = linear(attn.to_q, 1, norm_grad)
        k, dk = linear(attn.to_k, 1, norm_grad)
        v, dv = linear(attn.to_v, 1, norm_grad)
        pair_cost, attn_grad = attention(1, 1, layer.dim, dq or _trainable(attn.norm_q), dk or _trainable(attn.norm_k), dv)
        per_pair += pair_cost
        out, dout = linear(attn.to_out[0], 1, attn_grad)
        per_token += q + k + v + out
        dx = dx or dout or _trainable(layer.attention_norm2)

        ffn = layer.feed_forward
        norm_grad = dx or _trainable(layer.ffn_norm1)
        w1, d1 = linear(ffn.w1, 1, norm_grad)
        w3, d3 = linear(ffn.w3, 1, norm_grad)
        w2, d2 = linear(ffn.w2, 1, d1 or d3)
        per_token += w1 + w2 + w3
        dx = dx or d2 or _trainable(layer.ffn_norm2)

    def cost(tokens):
        return fixed + tokens * (per_token + tokens * per_pair)

    return cost, dx


def _padded(tokens):
    return tokens + (-tokens) % SEQ_MULTI_OF


def build_estimator(transformer):
    """Inspect trainable projections once. The returned callable only reads shapes."""
    patch = transformer.config.all_patch_size[0]
    frame_patch = transformer.config.all_f_patch_size[0]
    key = f"{patch}-{frame_patch}"
    time = transformer.t_embedder.mlp
    t1, dt = linear(time[0], 1, False)
    t2, dt = linear(time[2], 1, dt)
    image_embed, di = linear(transformer.all_x_embedder[key], 1, False)
    text_embed, dc = linear(transformer.cap_embedder[1], 1, _trainable(transformer.cap_embedder[0]))
    image_cost, di = _stack(transformer.noise_refiner, di or transformer.x_pad_token.requires_grad, dt)
    text_cost, dc = _stack(transformer.context_refiner, dc or transformer.cap_pad_token.requires_grad, dt)
    joint_cost, dj = _stack(transformer.layers, di or dc, dt)
    final = transformer.all_final_layer[key]
    modulation, dm = linear(final.adaLN_modulation[1], 1, dt)
    projection, _ = linear(final.linear, 1, dj or dm)

    def estimate(args, kwargs):
        images = args[0] if args else kwargs["x"]
        captions = args[2] if len(args) > 2 else kwargs["cap_feats"]
        if kwargs.get("patch_size", patch) != patch or kwargs.get("f_patch_size", frame_patch) != frame_patch:
            raise ValueError("Z-Image MFU expects the patch sizes configured by the training adapter.")
        batch = len(images)
        if not batch or batch != len(captions) or isinstance(images[0], list):
            raise ValueError("Z-Image MFU requires one image and one caption per sample.")

        # Each modality is aligned independently before embedding. The refiners
        # and joint transformer then pad to their own batch maxima.
        embeds = max_image = max_text = max_joint = 0
        for image, caption in zip(images, captions):
            _, frames, height, width = image.shape
            n = _padded((frames // frame_patch) * (height // patch) * (width // patch))
            m = _padded(caption.shape[0])
            embeds += image_embed * n + text_embed * m
            max_image = max(max_image, n)
            max_text = max(max_text, m)
            max_joint = max(max_joint, n + m)
        per_sample = t1 + t2 + image_cost(max_image) + text_cost(max_text) + joint_cost(max_joint) + modulation + projection * max_joint
        return embeds + batch * per_sample, batch

    return estimate
