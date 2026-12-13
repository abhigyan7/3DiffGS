import random
from typing import Optional

import torch
from einops import rearrange

from rwd.model.types import PerspectiveCameras
from rwd.utils.rays_opencv import (
    CoordinateSystem,
    ScaleFixMethod,
    normalize_cameras_batch,
)
from rwd.utils.step_tracker import StepTracker

from .augmentations import AugmentationCfg, augment_camera_crops
from .data_types import (
    AnyViews,
    UnbatchedExample,
    UnbatchedViews,
    index_examples,
)


class RandomImageSubsampler:
    def __init__(self, gen: Optional[random.Random] = None):
        self.gen = gen
        if gen is None:
            self.gen = random.Random()

    def set_seed(self, seed: int):
        self.gen = random.Random(seed)

    @torch.autocast(device_type="cuda", enabled=False)
    def get_random_num_images(
        self, examples: list[UnbatchedExample]
    ) -> list[UnbatchedExample]:
        num_images = len(examples[0]["context"]["image"])
        idx = slice(0, self.gen.randint(2, num_images))
        return [index_examples(example, idx) for example in examples]


@torch.autocast(device_type="cuda", enabled=False)
def get_random_num_images(examples: list[UnbatchedExample]) -> list[UnbatchedExample]:
    num_images = len(examples[0]["context"]["image"])
    idx = slice(0, random.randint(2, num_images))
    return [index_examples(example, idx) for example in examples]


@torch.autocast(device_type="cuda", enabled=False)
def inflate_image(examples: list[UnbatchedExample]) -> list[UnbatchedExample]:
    # images are at this point int8s and lists of (potentially differently) sized Views

    def inflate_example(example: UnbatchedExample) -> UnbatchedExample:
        example["context"]["image"] = example["context"]["image"].float() / 255.0
        if example["novel"] is not None:
            example["novel"]["image"] = example["novel"]["image"].float() / 255.0
        if example["target"] is not None:
            example["target"]["image"] = example["target"]["image"].float() / 255.0
        return example

    return [inflate_example(example) for example in examples]


@torch.autocast(device_type="cuda", enabled=False)
def augment_view_crop(
    views: UnbatchedViews,
    max_angle_deg: float,
    swell_range: float,
    crop_scale_range: float,
    out_size: int,
) -> AnyViews:
    spatial_maps = [
        views["depth"],
        views["object_masks"],
        views["depth_masks"],
    ]
    images, spatial_maps, intrinsics, extrinsics = augment_camera_crops(
        views["image"],
        views["cameras"].intrinsics,
        views["cameras"].extrinsics,
        views["bboxes"],
        spatial_maps_for_nn=spatial_maps,
        out_size=out_size,
        max_angle_deg=max_angle_deg,
        swell_range=swell_range,
        crop_scale_range=crop_scale_range,
    )
    cameras = PerspectiveCameras(
        extrinsics, intrinsics, width=out_size, height=out_size
    )
    depths, object_masks, depth_masks = spatial_maps

    views["image"] = images
    views["cameras"] = cameras
    views["depth"] = depths
    views["object_masks"] = object_masks
    views["depth_masks"] = depth_masks

    return views


@torch.autocast(device_type="cuda", enabled=False)
def augment_example_crop(
    examples: list[UnbatchedExample],
    out_size: int,
    augmentation_cfg: AugmentationCfg,
    step_tracker: Optional[StepTracker] = None,
) -> list[UnbatchedExample]:
    step = 0
    if step_tracker is not None:
        step = step_tracker.get_step()
    max_angle_deg, swell, crop_scale = augmentation_cfg(step)
    swell_range = (1.0, swell)
    crop_scale_range = (crop_scale, 1.0)

    def augment_example(example: UnbatchedExample):
        example["context"] = augment_view_crop(
            example["context"], max_angle_deg, swell_range, crop_scale_range, out_size
        )
        if example["novel"] is not None:
            example["novel"] = augment_view_crop(
                example["novel"], max_angle_deg, swell_range, crop_scale_range, out_size
            )
        if example["target"] is not None:
            example["target"] = augment_view_crop(
                example["target"],
                max_angle_deg,
                swell_range,
                crop_scale_range,
                out_size,
            )
        return example

    return [augment_example(example) for example in examples]


@torch.autocast(device_type="cuda", enabled=False)
def normalize_cameras(
    example: UnbatchedExample,
    scale_fix_method: ScaleFixMethod,
    coordinate_system: CoordinateSystem,
) -> UnbatchedExample:

    _, scene_scale, C2W0 = normalize_cameras_batch(
        example["context"]["cameras"],
        scale_fix_method=scale_fix_method,
        coordinate_system=coordinate_system,
        depths=example["context"]["depth"],
        num_patches_x=example["context"]["cameras"].width,
        num_patches_y=example["context"]["cameras"].height,
        constant_scale=1.0,
        median_depths=example["context"]["median_depths"][0],
    )

    def normalize_pose(cams: PerspectiveCameras):
        """not pure!"""
        cams.extrinsics = cams.extrinsics @ C2W0
        cams.extrinsics[..., :3, 3] *= rearrange(scene_scale, "... -> ... () ()")
        return cams

    example["context"]["cameras"] = normalize_pose(example["context"]["cameras"])
    if example["context"]["depth"] is not None:
        example["context"]["depth"] *= scene_scale
    if example["target"] is not None:
        example["target"]["cameras"] = normalize_pose(example["target"]["cameras"])
        if example["target"]["depth"] is not None:
            example["target"]["depth"] *= scene_scale
    if example["novel"] is not None:
        example["novel"]["cameras"] = normalize_pose(example["novel"]["cameras"])
        if example["novel"]["depth"] is not None:
            example["novel"]["depth"] *= scene_scale

    example["scene_scale"] = scene_scale

    return example


@torch.autocast(device_type="cuda", enabled=False)
def normalize_cameras_examples(
    examples: list[UnbatchedExample],
    scale_fix_method: ScaleFixMethod,
    coordinate_system: CoordinateSystem,
) -> list[UnbatchedExample]:
    return [
        normalize_cameras(example, scale_fix_method, coordinate_system)
        for example in examples
    ]
