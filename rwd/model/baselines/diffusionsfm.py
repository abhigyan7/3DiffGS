from pathlib import Path

import numpy as np
import torch
import torchvision
from diffusionsfm.inference.load_model import load_model
from diffusionsfm.inference.predict import predict_cameras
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


class BaselineDiffusionSfM(Baseline):
    def __init__(self, path: Path, device: str):
        super().__init__()
        self.model, self.cfg = load_model(path, device=device)
        self.model = self.model.eval()
        self.device = device
        self.normalize_tx = transforms.Normalize(
            [0.485, 0.456, 0.406], [0.229, 0.224, 0.225]
        ).to(self.device)
        self.depth_resize = torchvision.transforms.Resize(
            224,
            antialias=False,
            interpolation=torchvision.transforms.InterpolationMode.NEAREST_EXACT,
        )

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

        predictions, _ = predict_cameras(
            self.model,
            images[0],
            self.device,
            crop_parameters=crop_params,
            stop_iteration=90,
            num_patches_x=256,
            num_patches_y=256,
            calculate_intrinsics=True,
            max_num_images=8,
            mode="segment",
            return_rays=True,
            use_homogeneous=True,
            seed=0,
        )

        pred_cams_pt3d, pred_rays = predictions

        H_out = 256
        H_in = W_in = 224

        pred_points = pred_rays.get_segments()
        pred_points = pred_points.view(V, H_out, H_out, 3)
        pred_points = pred_points.permute(0, 3, 1, 2)
        pred_points = (
            self.depth_resize(pred_points)
            .permute(0, 2, 3, 1)
            .view(1, V, H_in * W_in, 3)
        )

        image_size = torch.tensor([224.0, 224.0]).repeat((V, 1))

        extrinsics, intrinsics = pytorch3d_to_opencv_Rt_K(
            pred_cams_pt3d.focal_length,
            pred_cams_pt3d.R,
            pred_cams_pt3d.T,
            pred_cams_pt3d.principal_point,
            image_size,
        )
        pred_cams = PerspectiveCameras(extrinsics, intrinsics, width, height)[None, ...]

        # pred points need to be transformed into opencv coordinates too
        pred_points[..., 0] *= 1.0
        pred_points[..., 1] *= 1.0

        return BaselineOutput(pred_cams, gaussians=None, points=pred_points)
