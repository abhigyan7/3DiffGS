from dataclasses import dataclass
from typing import Self

import numpy as np
import torch
from einops import rearrange
from jaxtyping import Float
from torch import Tensor

from rwd.eval.pose_metrics import (
    compute_angular_error,
    compute_pairwise_rotations,
    compute_translation_error,
)


@dataclass
class Gaussians:
    means: Float[Tensor, "batch gaussian dim"]
    harmonics: Float[Tensor, "batch gaussian k 3"]
    opacities: Float[Tensor, "batch gaussian"]
    quaternions: Float[Tensor, "B gaussian 4"]
    scales: Float[Tensor, "B gaussian 3"]

    def apply(self, func) -> Self:
        return Gaussians(
            func(self.means),
            func(self.harmonics),
            func(self.opacities),
            func(self.quaternions),
            func(self.scales),
        )

    def detach(self) -> Self:
        return self.apply(lambda x: x.detach())

    def apply_inplace(self, func) -> Self:
        self.means = func(self.means)
        self.quaternions = func(self.quaternions)
        self.scales = func(self.scales)
        self.harmonics = func(self.harmonics)
        self.opacities = func(self.opacities)
        return self

    def contiguous(self) -> Self:
        return self.apply(lambda x: x.contiguous())

    def __getitem__(self, index):
        return Gaussians(
            self.means[index],
            self.harmonics[index],
            self.opacities[index],
            self.quaternions[index],
            self.scales[index],
        )


@dataclass
class PerspectiveCameras:
    extrinsics: Float[Tensor, "... 4 4"]
    intrinsics: Float[Tensor, "... 3 3"]
    width: int
    height: int

    def __getitem__(self, index):
        return PerspectiveCameras(
            self.extrinsics[index],
            self.intrinsics[index],
            self.width,
            self.height,
        )

    def __len__(self):
        # This is different from _N - this is the batch size (B)
        # if we have B x N cameras
        return self.extrinsics.shape[0]

    def clone(self) -> Self:
        return PerspectiveCameras(
            self.extrinsics.clone(),
            self.intrinsics.clone(),
            self.width,
            self.height,
        )

    @property
    def shape(self):
        return self.extrinsics.shape[:-2]

    @property
    def device(self):
        return self.extrinsics.device

    @property
    def dtype(self):
        return self.extrinsics.dtype

    @property
    def _N(self) -> int:
        # This is different from len(self) - this is the number of views (N)
        # if we have B x N cameras
        return self.extrinsics.shape[-3]

    def get_camera_position(self) -> Tensor:
        t = self.extrinsics[..., :3, 3:4]
        R = self.extrinsics[..., :3, :3]
        R_inv = rearrange(R, "... d1 d2 -> ... d2 d1")
        return -(R_inv @ t).squeeze(-1)

    def get_camera_rotation(self) -> Tensor:
        R = self.extrinsics[..., :3, :3]
        R_inv = rearrange(R, "... d1 d2 -> ... d2 d1")
        return R_inv

    @staticmethod
    def stack(cams: list[Self], dim=0) -> Self:
        # make sure all cameras have same image dimensions
        assert len(set(cam.width for cam in cams)) == 1
        assert len(set(cam.height for cam in cams)) == 1
        return PerspectiveCameras(
            extrinsics=torch.stack([cam.extrinsics for cam in cams], dim=dim),
            intrinsics=torch.stack([cam.intrinsics for cam in cams], dim=dim),
            width=cams[0].width,
            height=cams[0].height,
        )

    @staticmethod
    def cat(cams: list[Self], dim=0) -> Self:
        # make sure all cameras have same image dimensions
        assert len(set(cam.width for cam in cams)) == 1, cams
        assert len(set(cam.height for cam in cams)) == 1, cams
        return PerspectiveCameras(
            extrinsics=torch.cat([cam.extrinsics for cam in cams], dim=dim),
            intrinsics=torch.cat([cam.intrinsics for cam in cams], dim=dim),
            width=cams[0].width,
            height=cams[0].height,
        )

    def scale(self, scale: float) -> Self:
        ret = self.clone()
        ret.intrinsics[..., :2, :] *= scale
        ret.width = int(ret.width * scale)
        ret.height = int(ret.height * scale)
        return ret

    def scale_to_size(self, height: int, width: int) -> Self:
        ret = self.clone()
        scale = height / ret.height
        ret = self.scale(scale)
        ret.width = width
        ret.height = height
        return ret

    def to(self, device) -> Self:
        return PerspectiveCameras(
            self.extrinsics.to(device),
            self.intrinsics.to(device),
            self.width,
            self.height,
        )

    def detach(self) -> Self:
        return PerspectiveCameras(
            self.extrinsics.detach(),
            self.intrinsics.detach(),
            self.width,
            self.height,
        )


@torch.autocast(device_type="cuda", enabled=False)
def calculate_pose_errors(
    gt_cams: PerspectiveCameras,
    pred_cams: PerspectiveCameras,
    scene_scale: float,
    scene_extent: float,
    return_sRT: float=False,
):
    # we're assuming batch_size=1
    assert gt_cams.shape[0] == 1

    rotation_gt = gt_cams.get_camera_rotation()[0]
    rotation_pred = pred_cams.get_camera_rotation()[0]

    # bring these up to original co3d scale
    translation_gt = gt_cams.get_camera_position()[0]
    translation_pred = pred_cams.get_camera_position()[0]

    rotation_gt = gt_cams.extrinsics[0, ..., :3, :3]
    rotation_pred = pred_cams.extrinsics[0, ..., :3, :3]

    relative_rotation_gt = compute_pairwise_rotations(rotation_gt)
    relative_rotation_pred = compute_pairwise_rotations(rotation_pred)
    rotation_error = compute_angular_error(
        relative_rotation_gt,
        relative_rotation_pred,
    )

    translation_error, aligned_points, sRT = compute_translation_error(
        translation_pred,
        translation_gt,
        scene_extent * scene_scale,
        return_sRT=True,
    )

    if return_sRT:
        return np.array(rotation_error), np.array(translation_error), aligned_points, sRT
    return np.array(rotation_error), np.array(translation_error), aligned_points
