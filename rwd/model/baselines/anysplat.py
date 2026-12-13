
from pathlib import Path

import torch
import torchvision
from torchvision import transforms
from einops import rearrange

from rwd.dataset.data_types import BatchedExample
from rwd.model.types import PerspectiveCameras, Gaussians
from rwd.model.rgb_decoder.rgb_decoder_pose import (
    RGBDecoderPose, RGBDecoderPoseCfg
)
from rwd.utils.rays_opencv import (
    cameras_unproject_points,
)

from anysplat.model.model.anysplat import AnySplat

from .baseline import Baseline, BaselineOutput
from rwd.utils.misc import resize_images


@torch.autocast(device_type='cuda', enabled=False)
def orthogonalize_Rt(Rt: torch.Tensor) -> torch.Tensor:
    """
    Projects the 3x3 rotation component of arbitrarily batched 4x4 Rt matrices
    to the nearest valid orthogonal rotation matrix (SO(3)).
    
    Args:
        Rt (torch.Tensor): Tensor of shape (*, 4, 4)
    Returns:
        torch.Tensor: Tensor of shape (*, 4, 4) with orthogonalized R.
    """

    Rt = Rt.double()
    # 1. Extract the R submatrix
    R = Rt[..., :3, :3].double()
    
    # 2. Compute SVD (handles arbitrary batch dimensions automatically)
    U, _, Vh = torch.linalg.svd(R)
    
    # 3. Calculate determinant to check for reflections
    det = torch.linalg.det(U @ Vh)
    
    # 4. Modify U to guarantee det(R) = 1 (removes reflection if det == -1)
    U_fixed = U.clone()
    U_fixed[..., :, -1] *= det.unsqueeze(-1)

    # 5. Reconstruct the orthogonal R
    R_ortho = U_fixed @ Vh

    # 6. Build the output 4x4 matrix
    Rt_out = Rt.clone()
    Rt_out[..., :3, :3] = R_ortho
    
    return Rt_out.float()


class BaselineAnySplat(Baseline):
    def __init__(self, path: Path, device: str):
        super().__init__()
        self.model = AnySplat.from_pretrained("lhjiang/anysplat").to(device)
        self.model.eval()
        # for param in self.model.parameters():
        #     param.requires_grad = False
 
        self.device = device

        self.renderer = RGBDecoderPose(
            RGBDecoderPoseCfg(
                background_color=[0, 0, 0], sh_degree=4))

    @torch.no_grad()
    def forward(self, batch: BatchedExample) -> BaselineOutput:
        images: torch.Tensor = batch["context"]["image"].to(self.device)

        resized_images = resize_images(images, height=448, width=448)
        *_, H, W = resized_images.shape

        predictions = self.model.inference(resized_images)
        gaussians, pred_context_pose = predictions
        gaussians = Gaussians(
            means=gaussians.means,
            harmonics=rearrange(gaussians.harmonics, "... c sh -> ... sh c"),
            # harmonics=gaussians.harmonics,
            opacities=gaussians.opacities,
            quaternions=gaussians.rotations,
            scales=gaussians.scales,
        )
        extr = orthogonalize_Rt(pred_context_pose['extrinsic'].clone().float().inverse())
        pred_cams = PerspectiveCameras(extr.clone(), pred_context_pose['intrinsic'].clone(), width=W, height=H)
        #pred_cams = PerspectiveCameras(pred_context_pose['extrinsic'].inverse().clone(), pred_context_pose['intrinsic'].clone(), width=W, height=H)
        pred_cams.intrinsics[..., 0, :] = pred_cams.intrinsics[..., 0, :] * W
        pred_cams.intrinsics[..., 1, :] = pred_cams.intrinsics[..., 1, :] * H
        pred_cams = pred_cams.scale_to_size(224, 224)

        rendered = self.renderer(
            gaussians,
            pred_cams,
            depth_mode="depth",
        )
        pred_points = cameras_unproject_points(
            pred_cams,
            224,
            224,
            rendered.depth,
        )

        return BaselineOutput(pred_cams, gaussians=gaussians, points=pred_points, renders=rendered)
