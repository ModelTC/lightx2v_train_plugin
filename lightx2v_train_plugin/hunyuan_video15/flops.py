"""Logical matmul FLOPs of the HunyuanVideo 1.5 base T2V transformer.

Use the global widths of the active, PEFT-injected modules. Count joint
attention on valid token pairs across dense and packed kernels. The stream
projections/FFNs and Qwen refiner still process their padded shapes.
"""

import math

from lightx2v_train.runtime.mfu_ops import attention, linear


def _trainable(module):
    return module is not None and any(p.requires_grad for p in module.parameters())


def _valid_lengths(mask):
    # Called only after the timing fence when using TrainingMeter. The compact
    # [B,T] masks are small. Avoid device-side counting and integer overflows.
    return [sum(bool(v) for v in row) for row in mask.cpu().tolist()]


def build_estimator(transformer):
    cfg = transformer.config
    if cfg.task_type != "t2v" or cfg.use_meanflow or not transformer.transformer_blocks:
        raise ValueError("HunyuanVideo 1.5 MFU requires a non-MeanFlow T2V base transformer.")
    width = cfg.num_attention_heads * cfg.attention_head_dim
    patch = transformer.x_embedder.proj
    kernel = (cfg.patch_size_t, cfg.patch_size, cfg.patch_size)
    if (hasattr(patch, "lora_A") or patch.kernel_size != kernel or patch.stride != kernel
            or patch.groups != 1 or any(patch.padding) or tuple(patch.dilation) != (1, 1, 1)):
        raise ValueError("HunyuanVideo 1.5 MFU expects the native Conv3d patch projection.")

    # Linear terms per sample or per token, plus two attention pair terms.
    rate = dict(sample=0, video=0, qwen=0, byt5=0, image=0, context=0, refiner_pairs=0, joint_pairs=0)
    rate["video"] = 2 * math.prod(kernel) * patch.in_channels * patch.out_channels * (1 + int(patch.weight.requires_grad))

    def project(layer, stream, dx, *, backward=True):
        cost, grad = linear(layer, 1, dx, backward=backward)
        rate[stream] += cost
        return grad

    def mlp(layer, stream="sample", dx=False):
        hidden = project(layer.linear_1, stream, dx)
        return project(layer.linear_2, stream, hidden)

    def ffn(layer, stream, dx, *, backward=True):
        hidden = project(layer.net[0].proj, stream, dx, backward=backward)
        return project(layer.net[2], stream, hidden, backward=backward)

    def qkv(attn, stream, dx):
        if stream == "context":
            q, k, v = attn.add_q_proj, attn.add_k_proj, attn.add_v_proj
            nq, nk = attn.norm_added_q, attn.norm_added_k
        else:
            q, k, v = attn.to_q, attn.to_k, attn.to_v
            nq, nk = attn.norm_q, attn.norm_k
        return (project(q, stream, dx) or _trainable(nq),
                project(k, stream, dx) or _trainable(nk),
                project(v, stream, dx))

    # Frozen cache inputs. Norm parameters can require gradients in full SFT.
    time = mlp(transformer.time_embed.timestep_embedder)
    ref = transformer.context_embedder
    ref_time = mlp(ref.time_text_embed.timestep_embedder)
    ref_time |= mlp(ref.time_text_embed.text_embedder)
    text = project(ref.proj_in, "qwen", False)
    for block in ref.token_refiner.refiner_blocks:
        a = block.attn
        grads = qkv(a, "qwen", text or _trainable(block.norm1))
        cost, attended = attention(1, 1, width, *grads)
        rate["refiner_pairs"] += cost
        text |= project(a.to_out[0], "qwen", attended)
        text |= project(block.norm_out.linear, "sample", ref_time)
        text |= ffn(block.ff, "qwen", text or _trainable(block.norm2))

    by = transformer.context_embedder_2
    glyph = mlp(by, "byt5", _trainable(by.norm))
    glyph = project(by.linear_3, "byt5", glyph)
    image = transformer.image_embedder
    # Zero image placeholders are projected and the output is multiplied by
    # zero. Autograd still traverses this branch during full training.
    vision = mlp(image, "image", _trainable(image.norm_in)) or _trainable(image.norm_out)
    ctx = text or glyph or vision or _trainable(transformer.cond_type_embed)
    video = _trainable(patch)

    depth = len(transformer.transformer_blocks)
    for i, block in enumerate(transformer.transformer_blocks):
        a = block.attn
        vgate = project(block.norm1.linear, "sample", time)
        cgate = project(block.norm1_context.linear, "sample", time)
        vgrads = qkv(a, "video", video or vgate or _trainable(block.norm1.norm))
        cgrads = qkv(a, "context", ctx or cgate or _trainable(block.norm1_context.norm))
        grads = [x or y for x, y in zip(vgrads, cgrads, strict=True)]
        cost, attended = attention(1, 1, width, *grads)
        rate["joint_pairs"] += cost
        video |= project(a.to_out[0], "video", attended)
        video |= vgate
        video |= ffn(block.ff, "video", video or _trainable(block.norm2))

        # Last block returns a discarded text output. Its QKV still participates
        # in joint attention but its output projection and FFN have no backward.
        used = i + 1 < depth
        ctx |= project(a.to_add_out, "context", attended, backward=used)
        ctx |= cgate
        ctx |= ffn(block.ff_context, "context", ctx or _trainable(block.norm2_context), backward=used)

    video |= project(transformer.norm_out.linear, "sample", time)
    project(transformer.proj_out, "video", video or _trainable(transformer.norm_out.norm))

    pending = []

    def joint(tokens, qmask, bmask):
        pairs = sum((tokens + q + b)**2 for q, b in zip(_valid_lengths(qmask), _valid_lengths(bmask), strict=True))
        return rate["joint_pairs"] * pairs

    def finish_joint_attention():
        result = sum(joint(*item) for item in pending)
        pending.clear()
        return result

    def estimate(args, kwargs, *, defer_masks=False):
        def arg(pos, key):
            return args[pos] if pos < len(args) else kwargs[key]

        latent = arg(0, "hidden_states")
        qwen, qmask = arg(2, "encoder_hidden_states"), arg(3, "encoder_attention_mask")
        byt5, bmask = arg(5, "encoder_hidden_states_2"), arg(6, "encoder_attention_mask_2")
        images = arg(7, "image_embeds")
        batch = latent.shape[0]
        if (latent.ndim != 5 or not batch or latent.shape[1] != patch.in_channels
                or any(x.ndim != 3 or x.shape[0] != batch for x in (qwen, byt5, images))
                or qmask.shape != qwen.shape[:2] or bmask.shape != byt5.shape[:2]):
            raise ValueError("Expected [B,C,F,H,W] latents, [B,T,D] embeddings and [B,T] text masks.")
        sizes = list(zip(latent.shape[2:], kernel, strict=True))
        if any(n <= 0 or n % k for n, k in sizes):
            raise ValueError("Invalid latent dimensions for HunyuanVideo 1.5 patching.")
        tokens = math.prod(n // k for n, k in sizes)
        q, b, v = qwen.shape[1], byt5.shape[1], images.shape[1]
        flops = batch * (
            rate["sample"] + rate["video"] * tokens + rate["context"] * (q + b + v)
            + rate["qwen"] * q + rate["refiner_pairs"] * q * q + rate["byt5"] * b + rate["image"] * v
        )
        if defer_masks:
            pending.append((tokens, qmask.detach(), bmask.detach()))
        else:
            flops += joint(tokens, qmask, bmask)
        return int(flops), batch

    estimate.finish_joint_attention = finish_joint_attention
    estimate.rates = dict(rate)
    return estimate
