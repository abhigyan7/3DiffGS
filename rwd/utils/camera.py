from typing import Tuple

import torch
from einops import rearrange
from pytorch3d.renderer import PerspectiveCameras as PerspectiveCamerasP3D
from pytorch3d.utils.camera_conversions import opencv_from_cameras_projection


def camera_to(x, device, *args, **kwargs):
    # x: pytorch3d.CamerasBase.to does not support torch.tensor.to (kw)args
    for k in dir(x):
        v = getattr(x, k)
        if k == "device":
            setattr(x, k, device)
        if torch.is_tensor(v) and v.device != device:
            setattr(x, k, v.to(device, *args, **kwargs))
    return x


# https://github.com/facebookresearch/pytorch3d/blob/main/pytorch3d/implicitron/dataset/frame_data.py#L708
def get_pytorch3d_camera(
    entry,
) -> PerspectiveCamerasP3D:
    entry_viewpoint = entry.viewpoint
    assert entry_viewpoint is not None
    # principal point and focal length
    principal_point = torch.tensor(entry_viewpoint.principal_point, dtype=torch.float)
    focal_length = torch.tensor(entry_viewpoint.focal_length, dtype=torch.float)

    format = entry_viewpoint.intrinsics_format
    if entry_viewpoint.intrinsics_format == "ndc_norm_image_bounds":
        # legacy PyTorch3D NDC format
        # convert to pixels unequally and convert to ndc equally
        image_size_as_list = list(reversed(entry.image.size))
        image_size_wh = torch.tensor(image_size_as_list, dtype=torch.float)
        per_axis_scale = image_size_wh / image_size_wh.min()
        focal_length = focal_length * per_axis_scale
        principal_point = principal_point * per_axis_scale
    elif entry_viewpoint.intrinsics_format != "ndc_isotropic":
        raise ValueError(f"Unknown intrinsics format: {format}")

    return PerspectiveCamerasP3D(
        focal_length=focal_length[None],
        principal_point=principal_point[None],
        R=torch.tensor(entry_viewpoint.R, dtype=torch.float)[None],
        T=torch.tensor(entry_viewpoint.T, dtype=torch.float)[None],
    )


def get_opencv_camera_from_list_of_pytorch3d_cameras(
    cams: list[PerspectiveCamerasP3D],
    image_size: tuple[int, int],
) -> tuple[torch.Tensor, torch.Tensor]:
    intrinsics = []
    extrinsics = []
    image_size = torch.tensor((image_size,), device=cams[0].device)
    for cameras_i in cams:
        Rs_i, ts_i, Ks_i = opencv_from_cameras_projection(cameras_i, image_size)
        intrinsics.append(Ks_i)

        # Turn R and t into Rt
        Rt = torch.zeros((cameras_i._N, 4, 4), device=Rs_i.device, dtype=Rs_i.dtype)
        Rt[..., :3, :3] = Rs_i
        Rt[..., :3, 3] = ts_i
        Rt[..., -1, -1] = 1.0

        extrinsics.append(Rt)
    extrinsics = torch.stack(extrinsics)
    intrinsics = torch.stack(intrinsics)
    return extrinsics, intrinsics


def pytorch3d_to_opencv_Rt_K(
    focal_length: torch.Tensor,
    R: torch.Tensor,
    t: torch.Tensor,
    principal_point: torch.Tensor,
    image_size: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor]:
    t[..., :2] *= -1
    R[..., :, :2] *= -1
    R = rearrange(R, "... d1 d2 -> ... d2 d1")

    # Retype the image_size correctly and flip to width, height.
    image_size_wh = image_size.to(R).flip(dims=(-1,))

    # NDC to screen conversion.
    scale = image_size_wh.to(R).min(dim=-1, keepdim=True)[0] / 2.0
    c0 = image_size_wh / 2.0

    principal_point = -principal_point * scale + c0
    focal_length = focal_length * scale

    K = torch.zeros_like(R)
    K[..., :2, 2] = principal_point
    K[..., 2, 2] = 1.0
    K[..., 0, 0] = focal_length[..., 0]
    K[..., 1, 1] = focal_length[..., 1]

    batch_dims = K.shape[:-2]
    Rt = torch.eye(4, dtype=K.dtype, device=K.device).view(
        *[1 for _ in batch_dims], 4, 4
    )
    Rt = Rt.repeat((*batch_dims, 1, 1))
    Rt[..., :3, :3] = R
    Rt[..., :3, 3] = t
    return Rt, K


def pytorch3d_to_opencv_Rt_K_lmdb(
    focal_length: torch.Tensor,
    R: torch.Tensor,
    t: torch.Tensor,
    principal_point: torch.Tensor,
    crop_size: int = 224,
) -> Tuple[torch.Tensor, torch.Tensor]:

    R = R.clone()
    t = t.clone()

    t[..., :2] *= -1
    R[..., :, :2] *= -1
    R = rearrange(R, "... d1 d2 -> ... d2 d1")

    scale = crop_size / 2.0
    c0 = crop_size / 2.0

    screen_principal_point = -principal_point * scale + c0
    screen_focal_length = focal_length * scale

    K = torch.zeros_like(R)
    K[..., :2, 2] = screen_principal_point
    K[..., 2, 2] = 1.0
    K[..., 0, 0] = screen_focal_length[..., 0]
    K[..., 1, 1] = screen_focal_length[..., 1]

    batch_dims = K.shape[:-2]
    Rt = torch.eye(4, dtype=K.dtype, device=K.device).view(
        *[1 for _ in batch_dims], 4, 4
    )
    Rt = Rt.repeat((*batch_dims, 1, 1))
    Rt[..., :3, :3] = R
    Rt[..., :3, 3] = t

    return Rt, K


def pytorch3d_to_opencv_Rt(
    R: torch.Tensor,
    t: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor]:
    t[..., :2] *= -1
    R[..., :, :2] *= -1
    R = rearrange(R, "... d1 d2 -> ... d2 d1")

    batch_dims = R.shape[:-2]
    Rt = torch.eye(4, dtype=R.dtype, device=R.device).view(
        *[1 for _ in batch_dims], 4, 4
    )
    Rt = Rt.repeat((*batch_dims, 1, 1))
    Rt[..., :3, :3] = R
    Rt[..., :3, 3] = t
    return Rt
