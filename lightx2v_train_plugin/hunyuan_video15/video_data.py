"""Uniform full-clip video sampling for the 544p / 81-frame training profile."""

import numpy as np
import torch
from lightx2v_train.data.utils import VideoFrameSampler, VideoFrameSelection
from lightx2v_train.data.video_dataset import VideoDataset, _build_dataloader
from lightx2v_train.utils.registry import DATA_REGISTER

from .data_process import validate_video_shape

SAMPLING_POLICY = "uniform_full_video_rint_linspace_v1"


class FullVideoFrameSampler(VideoFrameSampler):
    def __init__(self, num_frames):
        validate_video_shape(int(num_frames), 16, 16)
        super().__init__(num_frames=int(num_frames), fix_frame_rate=False, random_start=False)
        self.last_selection = None
        self.source_frame_count = None

    def sample(self, reader):
        count = int(reader.count_frames())
        if count < self.num_frames:
            raise ValueError(f"Cannot sample {self.num_frames} distinct frames from a {count}-frame video.")
        ids = tuple(int(index) for index in np.rint(np.linspace(0, count - 1, self.num_frames)))
        if len(set(ids)) != self.num_frames:
            raise ValueError("Uniform full-video sampling produced repeated frame IDs.")
        self.source_frame_count = count
        self.last_selection = VideoFrameSelection(frame_ids=ids, start_time=0.0)
        return self.last_selection


class FullVideoDataset(VideoDataset):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.frame_sampler = FullVideoFrameSampler(self.frame_sampler.num_frames)

    def __getitem__(self, index):
        self.frame_sampler.last_selection = None
        sample = super().__getitem__(index)
        selection = self.frame_sampler.last_selection
        if selection is None:
            raise RuntimeError("Video decoding did not record its frame selection.")
        sample["meta"].update(
            sampled_frame_ids=torch.tensor(selection.frame_ids, dtype=torch.int64),
            source_frame_count=self.frame_sampler.source_frame_count,
            sampling_policy=SAMPLING_POLICY,
            target_height=int(sample["inputs"]["video"].shape[-2]),
            target_width=int(sample["inputs"]["video"].shape[-1]),
            num_frames=len(selection.frame_ids),
        )
        return sample


@DATA_REGISTER("hunyuan_video15_full_video")
def build_full_video_dataset(data_config, train_or_val="train", sample_processor=None, unconditional_prompt=" "):
    if data_config.get("random_start", False) or data_config.get("fix_frame_rate", False):
        raise ValueError("Full-video sampling requires random_start=false and fix_frame_rate=false.")
    dataset = FullVideoDataset(
        metadata_paths=data_config["data_path"],
        height=data_config.get("height", 544),
        width=data_config.get("width", 960),
        num_frames=data_config.get("num_frames", 81),
        dataset_repeat=data_config.get("dataset_repeat", 1),
        prompt_dropout_rate=data_config.get("prompt_dropout_rate", 0.0),
        video_column=data_config.get("video_column", "target_data"),
        prompt_column=data_config.get("prompt_column", "prompt"),
        video_root=data_config.get("video_root"),
        media_root=data_config.get("media_root"),
        skip_missing=data_config.get("skip_missing", False),
        max_samples=data_config.get("max_samples"),
        frame_rate=data_config.get("frame_rate", 24),
        decode_retries=data_config.get("decode_retries", 1),
        preserve_records=data_config.get("preserve_records", False),
        sample_processor=sample_processor,
        unconditional_prompt=unconditional_prompt,
        validate_on_init=data_config.get("validate_on_init", True),
    )
    return _build_dataloader(dataset, data_config, train_or_val)
