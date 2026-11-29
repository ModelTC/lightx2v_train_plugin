"""Image preprocessing for Z-Image training."""

from diffusers.image_processor import VaeImageProcessor
from lightx2v_train.model_zoo.longcat_image.data_process import LongCatImageDataProcessor
from lightx2v_train.utils.registry import SAMPLE_PROCESSOR_REGISTER


@SAMPLE_PROCESSOR_REGISTER("z_image")
class ZImageDataProcessor(LongCatImageDataProcessor):
    """Use the shared aspect-ratio crop with Z-Image's RGB and alignment policy."""

    image_mode = "RGB"

    def __init__(self, config):
        modules = config.get("plugins", [])
        self.legacy_geometry = "lightx2v_train.model_zoo.z_image" in modules and "lightx2v_train_plugin.z_image" not in modules
        if self.legacy_geometry:
            # Old host YAML derives its crop multiple from the VAE.
            super().__init__(config)
        else:
            data = config.get("data", {})
            multiple = int(data.get("processor", {}).get("size_multiple", 16))
            if multiple <= 0 or multiple % 16:
                raise ValueError("Z-Image size_multiple must be a positive multiple of 16")
            self.image_processor = VaeImageProcessor(vae_scale_factor=multiple)
            self.target_area = 1024 * 1024
            for section in ("processor", "train", "val"):
                area = data.get(section, {}).get("target_area")
                if area is not None:
                    self.target_area = int(area)
                    break
            if self.target_area <= 0:
                raise ValueError("Z-Image target_area must be positive")
        self.size_multiple = self.image_processor.config.vae_scale_factor
        self.unconditional_prompt = config["model"].get("unconditional_prompt", "")

    def __call__(self, sample):
        image = sample["inputs"].get("target_image")
        if self.legacy_geometry or image is None:
            return super().__call__(sample)
        sample["inputs"]["target_image"] = image.convert(self.image_mode)
        sample = super().__call__(sample)
        height, width = sample["inputs"]["target_pixel_values"].shape[-2:]
        sample["meta"].update(target_height=height, target_width=width)
        return sample
