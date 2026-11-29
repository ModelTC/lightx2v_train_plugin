def transformer_blocks(transformer):
    # The refiners execute before the joint image/text layers.
    siglip = getattr(transformer, "siglip_refiner", None)
    return (*transformer.noise_refiner, *transformer.context_refiner, *(siglip or ()), *transformer.layers)
