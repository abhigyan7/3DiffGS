from pathlib import Path

import torch
import torchvision
from torchvision import transforms
from vggt.models.vggt import VGGT
from vggt.utils.pose_enc import pose_encoding_to_extri_intri

from rwd.dataset.data_types import BatchedExample
from rwd.model.types import PerspectiveCameras
from einops import rearrange

from .baseline import Baseline, BaselineOutput
from rwd.utils.misc import resize_images
from rwd.utils.rays_opencv import (
    cameras_unproject_points,
)


class BaselineVGGT(Baseline):
    def __init__(self, path: Path, device: str):
        super().__init__()
        self.model = VGGT.from_pretrained("facebook/VGGT-1B").to(device)
        self.model.eval()
        self.device = device

    @torch.no_grad()
    def forward(self, batch: BatchedExample) -> BaselineOutput:
        images: torch.Tensor = batch["context"]["image"].to(self.device)
        resized_images = resize_images(images, height=518, width=518)
        # resized_images = images

        *_, H, W = resized_images.shape
        predictions = self.model(resized_images)

        pred_points = predictions["world_points"]
        Rt_3x4, K = pose_encoding_to_extri_intri(predictions["pose_enc"], resized_images.shape[-2:])

        bottom = torch.zeros(*Rt_3x4.shape[:-2], 1, 4, device=Rt_3x4.device, dtype=Rt_3x4.dtype)
        bottom[..., 0, 3] = 1

        Rt_4x4 = torch.cat([Rt_3x4, bottom], dim=-2)
        pred_cams = PerspectiveCameras(Rt_4x4, K, W, H).scale_to_size(224, 224)

        depth = rearrange(predictions["depth"], "b n h w c -> b n c h w")
        depth = resize_images(
            depth,
            height=224, width=224,
            mode="nearest-exact",
        )[..., 0, :, :] # get rid of C
        pred_points = cameras_unproject_points(
            pred_cams,
            224, 224,
            depth,
        )

        return BaselineOutput(pred_cams, gaussians=None, points=pred_points)
