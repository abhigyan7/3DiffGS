from typing import Optional

import numpy as np
import rerun as rr
import torch
import torch.nn.functional as F
from einops import rearrange
from gsplat import spherical_harmonics
from jaxtyping import Float, Int8

from rwd.dataset.data_types import AnyExample
from rwd.model.encoder import InferenceStepOutput
from rwd.model.types import Gaussians, PerspectiveCameras
from rwd.utils.rays_opencv import (
    Rays,
)
from scipy.spatial.transform import Rotation as SciPyRotation


def log_cameras(
    cameras: PerspectiveCameras,
    tag: str,
    images: Optional[Int8[torch.Tensor, "V H W C"]] = None,
    depths: Optional[Float[torch.Tensor, "V H W"]] = None,
    static: bool = False,
    color=None,
    img_plane_dist: float = 1.5,
    line_width: float = 0.05,
):
    assert len(cameras.shape) == 1

    for i in range(len(cameras)):
        cam = cameras[i]
        R = cam.get_camera_rotation()
        t = cam.get_camera_position()
        quat = SciPyRotation.from_matrix(R.cpu()).as_quat()
        rr.log(
            f"/{tag}/{i}",
            rr.Transform3D(
                translation=t.cpu(),
                # mat3x3=R.cpu(),
                quaternion=quat,
                relation=rr.TransformRelation.ParentFromChild,
            ),
            static=static,
        )
        rr.log(
            f"/{tag}/{i}", rr.ViewCoordinates.RDF, static=True
        )  # X=Right, Y=Down, Z=Forward
        focals = (
            cam.intrinsics[0, 0].item(),
            cam.intrinsics[1, 1].item(),
        )
        pps = (
            cam.intrinsics[0, 2].item(),
            cam.intrinsics[1, 2].item(),
        )
        rr.log(
            f"/{tag}/{i}/image",
            rr.Pinhole(
                resolution=(cam.width, cam.height),
                focal_length=focals,
                principal_point=pps,
                image_plane_distance=img_plane_dist,
                color=color,
                line_width=line_width,
            ),
            rr.TransformAxes3D(0.0),
            static=static,
        )
        if images is not None:
            rr.log(
                f"/{tag}/{i}/image", rr.Image(images[i].cpu()).compress(), static=static
            )
        if depths is not None:
            rr.log(
                f"/{tag}/{i}/image/depth", rr.DepthImage(depths[i].cpu()), static=static
            )


def log_rays(
    rays: Rays,
    tag: str,
    colors: Optional[Float[np.ndarray, "V H W C"]] = None,
    arrows: bool = True,
    points: bool = False,
    lines: bool = False,
    linecolor = None,
):
    for i in range(rays.shape[1]):
        c = None
        if colors is not None:
            c = colors[i].reshape(-1, 3)
        if arrows:
            rr.log(
                f"/{tag}/dir_rays/{i}",
                rr.Arrows3D(
                    vectors=rays.get_directions()[0, i].cpu(),
                    origins=rays.get_origins()[0, i].cpu(),
                    colors=c,
                ),
            )
        if points:
            dirs = (
                rays.get_directions(normalize=True)[0, i].cpu()
                + rays.get_origins()[0, i].cpu(),
            )
            rr.log(
                f"/{tag}/dir_points/{i}",
                rr.Points3D(
                    dirs,
                    colors=c,
                ),
            )
        if lines:
            origins = rays.get_origins()[0, i].cpu()
            dirs = rays.get_directions(normalize=True)[0, i].cpu()
            line_strips = torch.stack([origins-0.8*dirs, origins-0.4*dirs], dim=1).numpy()
            rr.log(
                f"/{tag}/rays/{i}",
                rr.LineStrips3D(line_strips, colors=linecolor),
            )


@torch.no_grad()
def log_gaussians(
    gaussians: Gaussians,
    tag: str,
    sh_degree: Optional[int] = 2,
):
    # This produces very large rerun files
    if sh_degree is not None:
        harmonics = rearrange(gaussians.harmonics[0], "g n k -> g k n")
        dirs = torch.zeros_like(harmonics[..., 0, :])
        colors = spherical_harmonics(sh_degree, dirs, harmonics)
    else:
        colors = gaussians.harmonics[0]
    opacities = gaussians.opacities.detach()[0]
    radii = gaussians.scales[0] * opacities * 2.0 + 0.004
    radii = 0.01
    q = gaussians.quaternions.cpu().numpy()[0]
    q = np.roll(q, -1, axis=1)
    colors = colors.clamp(0.0, 1.0)
    rr.log(
        f"/{tag}",
        rr.Ellipsoids3D(
            half_sizes=radii.cpu().numpy(),
            centers=gaussians.means.cpu().numpy(),
            quaternions=q,
            colors=colors.cpu().numpy(),
            fill_mode=rr.components.FillMode.Solid,
        ),
    )


@torch.no_grad()
def log_gs_means(
    means: torch.Tensor,
    tag: str,
    colors: Optional[torch.Tensor] = None,
    scales: Optional[np.ndarray] = None,
):
    for i in range(means.shape[0]):
        c = None
        s = None
        if colors is not None:
            c = colors[i].cpu().numpy()
        if scales is not None:
            s = scales[i]
        rr.log(
            f"/{tag}/{i}",
            rr.Points3D(
                means[i].cpu().numpy(),
                colors=c,
                radii=s,
            ),
        )


@torch.no_grad()
def insert_inference_data_into_rerun(
    batch: AnyExample, output: InferenceStepOutput, i: int
):
    rr.set_time("time_idx", sequence=i)

    spatial_rays = output.structure
    if spatial_rays is None or output.gaussians is None:
        return
    pred_cameras = output.cameras
    renders = output.renders.color

    img_chw = F.interpolate(
        batch["context"]["image"][0], size=(256, 256), mode="bilinear"
    )
    img_hwc = rearrange(img_chw, "V C H W -> V H W C")
    img_hwc = (img_hwc * 255.0).clamp(0, 255).to(torch.uint8)
    log_cameras(batch["context"]["cameras"][0], "gt_cams", img_hwc)

    # img_chw = F.interpolate(
    #     batch["novel"]["image"][0], size=(256, 256), mode="bilinear"
    # )
    # img_hwc = rearrange(img_chw, "V C H W -> V H W C")
    # img_hwc = (img_hwc * 255.0).clamp(0, 255).to(torch.uint8)
    # log_cameras(batch["novel"]["cameras"][0], "novel_cams", img_hwc)

    # log_gaussians(gaussians, '/splats')

    xt_rays = Rays.from_spatial(output.rays_xt, mode='plucker', num_patches_x=16, num_patches_y=16, use_homogeneous=False)
    log_rays(output.rays, "pred_rays", arrows=False, points=True, lines=True)
    log_rays(xt_rays, "xt", arrows=False, points=False, lines=True)
    # log_rays(batch['context']['pose_rays_R3'], 'pred_rays', arrows=False, points=True)

    colors = renders[0]
    means = output.gaussians.means[0]
    means = rearrange(means, "(V HW) D -> V HW D", V=output.cameras._N)
    rendered_images = rearrange(colors, "... D H W -> ... H W D")
    rendered_images = (rendered_images * 255.0).clamp(0, 255).to(torch.uint8)

    colors = F.interpolate(
        colors,
        size=(output.cameras.height, output.cameras.width),
        mode="bilinear",
    )
    colors = rearrange(colors, "... D H W -> ... (H W) D")
    colors = (colors * 255.0).clamp(0, 255).to(torch.uint8)

    scales = rearrange(
        output.gaussians.scales[0], "(V HW) D -> V HW D", V=output.cameras._N
    )
    scales = np.linalg.norm(scales.cpu().numpy(), axis=-1)
    scales[scales > 0.05] = 0
    opacities = rearrange(
        output.gaussians.opacities[0, ..., 0], "(V HW) -> V HW", V=output.cameras._N
    )
    opacities = opacities.cpu().numpy()
    scales = scales * opacities * 3
    # scales = 0.04
    scales[opacities < 0.02] = 0
    # scales[opacities > 0.02] = 0.01
    log_gs_means(means, "means", colors, scales)

    log_cameras(pred_cameras[0], "pred_cams", rendered_images)
