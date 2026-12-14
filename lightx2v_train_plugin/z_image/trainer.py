"""Z-Image full DiT training with portable exports and resume provenance."""

import json
from collections.abc import Mapping
from pathlib import Path

import yaml
from diffusers.models.modeling_utils import SAFETENSORS_WEIGHTS_NAME, SAFE_WEIGHTS_INDEX_NAME
from lightx2v_train.runtime.distributed import barrier, is_main_process
from lightx2v_train.trainers.flow_matching import FlowMatchingTrainer
from lightx2v_train.utils.registry import TRAINER_REGISTER


@TRAINER_REGISTER("z_image_sft")
class ZImageSFTTrainer(FlowMatchingTrainer):
    trainer_name = "z_image_sft"

    def __init__(self, config):
        if config["model"].get("name") != "z_image":
            raise ValueError("z_image_sft requires model.name=z_image.")
        super().__init__(config)

    def _training_identity(self):
        root = Path(self.model_config["pretrained_model_name_or_path"]).expanduser()
        transformer_path = self.model_config.get("transformer_path") or root / "transformer"
        identity = {
            "pretrained_model_name_or_path": str(root.resolve()),
            "transformer_path": str(Path(transformer_path).expanduser().resolve()),
            "train_type": self.train_type,
            "transformer_param_dtype": self.model_config.get("transformer_param_dtype", "fp32"),
        }
        if self.train_type == "lora":
            identity["lora"] = {"rank": self.lora_rank, "alpha": self.lora_alpha, "target_modules": self.lora_target_modules}
        return identity

    def save_checkpoint(self, iteration, save_total_limit):
        super().save_checkpoint(iteration, save_total_limit)
        checkpoint_dir = Path(self.output_train_dir) / f"checkpoint-{iteration:09d}"
        if self.train_type == "full":
            # For FSDP, all ranks participate in the portable export.
            self.model.save_full_model(str(checkpoint_dir))
            barrier()
        if is_main_process():
            saved = {**self.config, "z_image_training_identity": self._training_identity()}
            path = checkpoint_dir / "config.yaml"
            temporary = path.with_suffix(".yaml.tmp")
            temporary.write_text(yaml.safe_dump(saved, sort_keys=False), encoding="utf-8")
            temporary.replace(path)
        barrier()

    def _validate_checkpoint_metadata(self, state, state_path, resume_ckpt_path):
        super()._validate_checkpoint_metadata(state, state_path, resume_ckpt_path)
        path = Path(resume_ckpt_path) / "config.yaml"
        if not path.is_file():
            raise RuntimeError(f"Z-Image resume requires the saved resolved configuration: {path}")
        saved = yaml.safe_load(path.read_text(encoding="utf-8"))
        previous = saved.get("z_image_training_identity") if isinstance(saved, Mapping) else None
        current = self._training_identity()
        if previous != current:
            raise RuntimeError(f"Cannot resume Z-Image checkpoint with changed training identity: saved={previous!r}, current={current!r}; {path}")
        if self.train_type == "full":
            transformer = Path(resume_ckpt_path) / "transformer"
            index = transformer / SAFE_WEIGHTS_INDEX_NAME
            if index.is_file():
                weight_map = json.loads(index.read_text(encoding="utf-8")).get("weight_map", {})
                weights_complete = bool(weight_map) and all((transformer / name).is_file() for name in set(weight_map.values()))
            else:
                weights_complete = (transformer / SAFETENSORS_WEIGHTS_NAME).is_file()
            if not (transformer / "config.json").is_file() or not weights_complete:
                raise RuntimeError(f"Z-Image full checkpoint is incomplete: Diffusers transformer export missing from {transformer}.")
