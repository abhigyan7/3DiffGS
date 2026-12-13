from pathlib import Path

import numpy as np
import torch
from ray_diffusion.inference.load_model import load_model
from ray_diffusion.inference.predict import predict_cameras
from torchvision import transforms

from rwd.dataset.data_types import BatchedExample
from rwd.model.types import PerspectiveCameras
from rwd.utils.camera import pytorch3d_to_opencv_Rt_K

from .baseline import Baseline, BaselineOutput


def square_bbox(bbox, padding=0.0, astype=None, tight=False):
    """
    Computes a square bounding box, with optional padding parameters.
    Args:
        bbox: Bounding box in xyxy format (4,).
    Returns:
        square_bbox in xyxy format (4,).
    """
    if astype is None:
        astype = type(bbox[0])
    bbox = np.array(bbox)
    center = (bbox[:2] + bbox[2:]) / 2
    extents = (bbox[2:] - bbox[:2]) / 2

    # No black bars if tight
    if tight:
        s = min(extents) * (1 + padding)
    else:
        s = max(extents) * (1 + padding)

    square_bbox = np.array(
        [center[0] - s, center[1] - s, center[0] + s, center[1] + s],
        dtype=astype,
    )
    return square_bbox


class BaselineRayDiffusion(Baseline):
    def __init__(self, path: Path, device: str):
        super().__init__()
        self.model, self.cfg = load_model(path, device=device)
        self.model = self.model.eval()
        self.device = device
        self.normalize_tx = transforms.Normalize(
            [0.485, 0.456, 0.406], [0.229, 0.224, 0.225]
        ).to(self.device)

    @torch.no_grad()
    def forward(self, batch: BatchedExample) -> BaselineOutput:
        images: torch.Tensor = self.normalize_tx(batch["context"]["image"])
        _, V, _, H, W = images.shape
        bbox = np.array([0, 0, W, H])
        bbox = square_bbox(bbox, tight=True)
        bbox = np.around(bbox).astype(int)

        width, height = W, H
        length = max(width, height)
        s = length / min(width, height)
        crop_center = (bbox[:2] + bbox[2:]) / 2
        crop_center = crop_center + (length - np.array([width, height])) / 2
        # convert to NDC
        cc = s - 2 * s * crop_center / length
        crop_width = 2 * s * (bbox[2] - bbox[0]) / length
        crop_params = (
            torch.tensor([-cc[0], -cc[1], crop_width, s])
            .unsqueeze(0)
            .repeat((V, 1))
            .to(self.device)
        )

        _, (pred_cams_pt3d_at_T30,) = predict_cameras(
            self.model,
            images[0],
            self.device,
            pred_x0=self.cfg.model.pred_x0,
            crop_parameters=crop_params,
            num_patches_x=self.cfg.model.num_patches_x,
            num_patches_y=self.cfg.model.num_patches_y,
            use_beta_tilde=False,
            normalize_moments=True,
            rescale_noise="zero",
            use_regression=self.cfg.training.regression,
            max_num_images=8,
            additional_timesteps=[70],
            stop_iteration=-1,
        )

        image_size = torch.tensor([224.0, 224.0]).repeat((V, 1))

        extrinsics, intrinsics = pytorch3d_to_opencv_Rt_K(
            pred_cams_pt3d_at_T30.focal_length,
            pred_cams_pt3d_at_T30.R,
            pred_cams_pt3d_at_T30.T,
            pred_cams_pt3d_at_T30.principal_point,
            image_size,
        )
        pred_cams = PerspectiveCameras(extrinsics, intrinsics, width, height)[None, ...]

        return BaselineOutput(
            pred_cams,
            gaussians=None,
            points=None,
        )
