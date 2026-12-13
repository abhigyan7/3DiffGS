from typing import Literal, Optional, assert_never

import cv2
import numpy as np
import torch
from einops import einsum, rearrange, repeat
from jaxtyping import Float
from torch import Tensor

from rwd.model.types import PerspectiveCameras
from rwd.utils.geometry import dehomogenize
from rwd.utils.normalize import (
    intersect_skew_lines_high_dim,
)

ScaleFixMethod = Literal[
    # set the first view's median depth to 1
    "first_cam_mediod",
    # set the vector between first and second view's camera center to be length 1
    "unit_baseline",
    # set the largest pairwise camera center distance between views to be length 1
    "max_pairwise",
    # set the mean pairwise camera center distance between views to be length 1
    "mean_pairwise",
    # make the first view be at unit distance from origin
    "V0_at_dist_1",
    # do nothing
    "none",
    # scale by a constant factor
    "constant",
]

CoordinateSystem = Literal[
    # First view has Rt=I(4)
    "V0_Rt_I",
    # First view has R=I(3), world origin at least-squares intersection
    # of all optical axes
    "optical_axis_intersection",
    # origin at centroid of all camera centers
    "centroid",
    # First view has R=I(3), and t=[0,0,-sth]
    "V0_lookat_0",
]

RayMode = Literal[
    "ray",
    "segment",
    "plucker",
]


class Rays(object):
    _mode: RayMode

    def __init__(
        self,
        rays=None,
        origins=None,
        directions=None,
        moments=None,
        segments=None,
        num_patches_x=16,
        num_patches_y=16,
        mode: Optional[RayMode] = None,
        depth_resolution=1,
        row_form=False,
    ):
        """
        Ray class to keep track of current ray representation.

        Args:
            rays: (..., 6).
            origins: (..., 3).
            directions: (..., 3).
            moments: (..., 3).
            mode: One of "ray", "plucker" or "segment".
        """
        self.depth_resolution = depth_resolution
        self.num_patches_x = num_patches_x
        self.num_patches_y = num_patches_y

        if rays is not None:
            self.rays = rays
            assert mode is not None
            self._mode = mode
        elif segments is not None:
            if not row_form:
                segments = Rays.patches_to_rows(
                    segments,
                    num_patches_x=num_patches_x,
                    num_patches_y=num_patches_y,
                    depth_resolution=depth_resolution,
                )
            self.rays = torch.cat((origins, segments), dim=-1)
            self._mode = "segment"
        elif origins is not None and directions is not None:
            self.rays = torch.cat((origins, directions), dim=-1)
            self._mode = "ray"
        elif directions is not None and moments is not None:
            self.rays = torch.cat((directions, moments), dim=-1)
            self._mode = "plucker"
        else:
            raise Exception("Invalid combination of arguments")

    def __getitem__(self, index):
        return Rays(
            rays=self.rays[index],
            mode=self._mode,
            num_patches_x=self.num_patches_x,
            num_patches_y=self.num_patches_y,
            depth_resolution=self.depth_resolution,
        )

    def __len__(self):
        return self.rays.shape[0]

    def to_spatial(
        self,
        use_homogeneous=False,
        plucker=False,
    ):
        """
        Converts rays to spatial representation: (..., H * W, 6) --> (..., 6, H, W)

        If use_homogeneous is True, then each 3D component will be 4D and normalized.

        Returns:
            torch.Tensor: (..., 6, H, W)
        """
        if self._mode == "ray" and plucker:
            rays = self.to_plucker().rays
        else:
            rays = self.rays

        *batch_dims, P, D = rays.shape
        H = W = int(np.sqrt(P))
        assert H * W == P

        if use_homogeneous:
            rays_reshaped = rays.reshape(*batch_dims, P, D // 3, 3)
            ones = torch.ones_like(rays_reshaped[..., :1])
            rays_reshaped = torch.cat((rays_reshaped, ones), dim=-1)
            rays = torch.nn.functional.normalize(rays_reshaped, dim=-1)
            D = (4 * D) // 3
            rays = rays.reshape(*batch_dims, P, D)

        rays = torch.transpose(rays, -1, -2)  # (..., 6, H * W)
        rays = rays.reshape(*batch_dims, D, H, W)

        return rays

    @classmethod
    def patches_to_rows(cls, x, num_patches_x=16, num_patches_y=16, depth_resolution=1):
        *B, P, C = x.shape
        assert P == (depth_resolution**2 * num_patches_x * num_patches_y)

        x = x.reshape(
            *B,
            depth_resolution * num_patches_x,
            depth_resolution * num_patches_y,
            C,
        )

        new = x.unfold(1, depth_resolution, depth_resolution).unfold(
            2, depth_resolution, depth_resolution
        )
        new = new.permute((0, 1, 2, 4, 5, 3))
        new = new.reshape(
            (*B, num_patches_x * num_patches_y, depth_resolution * depth_resolution * C)
        )
        return new

    @classmethod
    def rows_to_patches(cls, x, num_patches_x=16, num_patches_y=16, depth_resolution=1):
        *B, P, CP = x.shape
        assert P == (num_patches_x * num_patches_y)
        C = CP // (depth_resolution**2)
        HP, WP = num_patches_x * depth_resolution, num_patches_y * depth_resolution

        x = x.reshape(
            *B, num_patches_x, num_patches_y, depth_resolution, depth_resolution, C
        )
        x = x.permute(0, 1, 3, 2, 4, 5)
        x = rearrange(x, "... Px Py Rd Rd C -> ... (Px Rd) (Py Rd) C")
        x = x.reshape(*B, HP * WP, C)
        return x

    @classmethod
    def from_plucker_chw(
        cls,
        rays,
        num_patches_x=16,
        num_patches_y=16,
    ):
        """
        Converts rays from chw plucker representation: (..., 6, H, W) --> (..., H * W, 6)

        Args:
            rays: Tensor[..., 6, H, W]

        Returns:
            Rays: (..., H * W, 6)
        """
        *batch_dims, D, H, W = rays.shape
        rays = rays.reshape(*batch_dims, D, H * W)
        rays = torch.transpose(rays, -1, -2)
        directions = rays[..., :3]
        moments = rays[..., 3:]

        return cls(
            directions=directions,
            moments=moments,
            num_patches_x=num_patches_x,
            num_patches_y=num_patches_y,
        )

    @classmethod
    def from_spatial(
        cls,
        rays,
        mode: RayMode,
        num_patches_x=16,
        num_patches_y=16,
        use_homogeneous=False,
    ):
        """
        Converts rays from spatial representation: (..., 6, H, W) --> (..., H * W, 6)

        Args:
            rays: (..., 6, H, W)

        Returns:
            Rays: (..., H * W, 6)
        """
        *batch_dims, D, H, W = rays.shape
        rays = rays.reshape(*batch_dims, D, H * W)
        rays = torch.transpose(rays, -1, -2)

        if use_homogeneous:
            D -= 2

        if D > 7:
            D += 2
            if use_homogeneous:
                rays_reshaped = rays.reshape((*batch_dims, H * W, D // 4, 4))
                rays_not_homo = rays_reshaped / rays_reshaped[..., :, 3].unsqueeze(-1)
                rays = rays_not_homo[..., :, :3].reshape(
                    (*batch_dims, H * W, (D // 4) * 3)
                )
                D = (D // 4) * 3

            ray = cls(
                origins=rays[:, :, :3],
                segments=rays[:, :, 3:],
                mode="segment",
                row_form=True,
                num_patches_x=num_patches_x,
                num_patches_y=num_patches_y,
                depth_resolution=int(((D - 3) // 3) ** 0.5),
            )

            if mode == "ray":
                return ray.to_point_direction()
            elif mode == "plucker":
                return ray.to_plucker()
            elif mode == "segment":
                return ray
            else:
                assert False
        else:
            if use_homogeneous:
                r1 = rays[..., :3] / (rays[..., 3:4] + 1e-6)
                r2 = rays[..., 4:7] / (rays[..., 7:8] + 1e-6)
                rays = torch.cat((r1, r2), dim=-1)
            return cls(
                rays=rays,
                mode=mode,
                num_patches_x=num_patches_x,
                num_patches_y=num_patches_y,
            )

    def normalize_direction(self):
        assert self._mode == "segment"
        origins = self.get_origins()

        direction = self.get_segments() - origins
        direction = torch.nn.functional.normalize(direction, dim=-1)

        return Rays(
            rays=torch.cat((origins, origins + direction), dim=-1),
            mode="segment",
            num_patches_x=self.num_patches_x,
            num_patches_y=self.num_patches_y,
            depth_resolution=self.depth_resolution,
        )

    def to_point_direction(self, normalize_moment=True):
        """
        Convert to point direction representation <O, D>.

        Returns:
            rays: (..., 6).
        """
        if self._mode == "ray":
            return self
        if self._mode == "plucker":
            direction = torch.nn.functional.normalize(self.rays[..., :3], dim=-1)
            moment = self.rays[..., 3:]
            if normalize_moment:
                c = torch.linalg.norm(direction, dim=-1, keepdim=True)
                moment = moment / c
            points = torch.cross(direction, moment, dim=-1)
            return Rays(
                rays=torch.cat((points, direction), dim=-1),
                mode="ray",
                num_patches_x=self.num_patches_x,
                num_patches_y=self.num_patches_y,
                depth_resolution=self.depth_resolution,
            )
        elif self._mode == "segment":
            origins = self.get_origins()

            direction = self.get_segments() - origins
            direction = torch.nn.functional.normalize(direction, dim=-1)

            return Rays(
                rays=torch.cat((origins, direction), dim=-1),
                mode="ray",
                num_patches_x=self.num_patches_x,
                num_patches_y=self.num_patches_y,
                depth_resolution=self.depth_resolution,
            )
        assert_never(self._mode)

    def to_plucker(self):
        """
        Convert to plucker representation <D, OxD>.
        """
        if self._mode == "plucker":
            return self
        elif self._mode == "ray":
            ray = self.rays.clone()
            ray_origins = ray[..., :3]
            ray_directions = ray[..., 3:]

            # Normalize ray directions to unit vectors
            ray_directions = ray_directions / torch.linalg.vector_norm(
                ray_directions, dim=-1, keepdim=True
            )
            plucker_normal = torch.cross(ray_origins, ray_directions, dim=-1)
            new_ray = torch.cat([ray_directions, plucker_normal], dim=-1)
            return Rays(
                rays=new_ray,
                mode="plucker",
                num_patches_x=self.num_patches_x,
                num_patches_y=self.num_patches_y,
                depth_resolution=self.depth_resolution,
            )
        elif self._mode == "segment":
            return self.to_point_direction().to_plucker()
        assert_never(self._mode)

    def get_directions(self, normalize=True):
        if self._mode == "plucker":
            directions = self.rays[..., :3]
        elif self._mode == "segment":
            directions = self.to_point_direction().get_directions(normalize=normalize)
        elif self._mode == "ray":
            directions = self.rays[..., 3:]
        if normalize:
            directions = torch.nn.functional.normalize(directions, dim=-1)
        return directions

    def get_origins(self):
        if self._mode == "plucker":
            origins = self.to_point_direction().get_origins()
        elif self._mode == "ray":
            origins = self.rays[..., :3]
        elif self._mode == "segment":
            origins = self.rays[..., :3]
        else:
            assert_never(self._mode)

        return origins

    def get_moments(self):
        if self._mode == "plucker":
            moments = self.rays[..., 3:]
        elif self._mode in ["ray", "segment"]:
            moments = self.to_plucker().get_moments()
        else:
            assert_never(self._mode)

        return moments

    def get_segments(self):
        assert self._mode == "segment"
        return self.rays[..., 3:]

    @property
    def mode(self) -> RayMode:
        return self._mode

    @mode.setter
    def mode(self, mode: RayMode):
        self._mode = mode

    @property
    def device(self):
        return self.rays.device

    def __repr__(self, *args, **kwargs):
        ray_str = self.rays.__repr__(*args, **kwargs)[6:]  # remove "tensor"

        if self._mode == "plucker":
            return "PluRay" + ray_str
        elif self._mode == "ray":
            return "DirRay" + ray_str
        else:
            return "SegRay" + ray_str

    def to(self, device):
        self.rays = self.rays.to(device)

    def clone(self):
        return Rays(rays=self.rays.clone(), mode=self._mode)

    @property
    def shape(self):
        return self.rays.shape

    def get_plucker_for_visualization(self):
        directions = torch.nn.functional.normalize(self.get_directions(), dim=-1).cpu()
        moments = torch.nn.functional.normalize(self.get_moments(), dim=-1).cpu()
        return (directions + 1) / 2, (moments + 1) / 2


@torch.autocast(device_type="cuda", enabled=False)
def rays_to_cameras(
    rays: Rays,
    num_patches_x,
    num_patches_y,
    intrinsics: torch.Tensor,
    average_centers=True,
    directions_from_averaged_center=True,
    crop: int = 0,
):
    device = rays.device
    rays.rays = rays.rays.float()
    intrinsics = intrinsics.float()
    origins = rays.get_origins()
    directions = rays.get_directions(normalize=True)

    if average_centers:
        camera_centers = torch.mean(origins, dim=-2)
    else:
        camera_centers, _ = intersect_skew_lines_high_dim(origins, directions)

    temp_intrinsics = intrinsics.clone()
    og_num_patches_y = num_patches_y
    if crop > 0:
        num_patches_x -= 2 * crop
        num_patches_y -= 2 * crop
        temp_intrinsics[..., 0, 2] -= crop
        temp_intrinsics[..., 1, 2] -= crop

        origins = rearrange(origins, "... (H W) D -> ... H W D", H=og_num_patches_y)
        directions = rearrange(
            directions, "... (H W) D -> ... H W D", H=og_num_patches_y
        )
        origins = origins[..., crop:-crop, crop:-crop, :]
        directions = directions[..., crop:-crop, crop:-crop, :]
        origins = rearrange(origins, "... H W D -> ... (H W) D")
        directions = rearrange(directions, "... H W D -> ... (H W) D")

    if directions_from_averaged_center:
        assert rays.mode == "segment"
        raise NotImplementedError
        directions = rays.get_segments() - camera_centers.unsqueeze(1).repeat(
            (1, num_patches_x * num_patches_y, 1)
        )

    K_inv = torch.linalg.inv(temp_intrinsics)
    uu, vv = torch.meshgrid(
        torch.arange(num_patches_x, device=device).to(torch.float32) + 0.5,
        torch.arange(num_patches_y, device=device).to(torch.float32) + 0.5,
        indexing="xy",
    )

    # [H, W, 3]
    grid = torch.stack(
        [
            uu,
            vv,
            torch.ones((num_patches_x, num_patches_y), device=device),
        ],
        dim=-1,
    ).to(device)

    grid = rearrange(grid, "H W D -> (H W) D")
    K_inv = rearrange(K_inv, "... d1 d2 -> ... d2 d1")
    I_directions = torch.matmul(grid, K_inv)

    B, V, *_ = rays.shape

    # Compute optimal rotation to align rays
    R = torch.zeros((B, V, 3, 3), device=device, dtype=torch.float32)
    for i in range(B):
        for j in range(V):
            R[i, j] = compute_optimal_rotation_alignment(
                I_directions[i, j],
                directions[i, j],
            )

    posemat = torch.zeros((B, V, 4, 4), device=device, dtype=torch.float32)

    posemat[..., :3, :3] = R
    posemat[..., 3, 3] = 1.0
    posemat[..., :3, 3] = camera_centers

    return PerspectiveCameras(
        extrinsics=posemat.inverse(),
        intrinsics=intrinsics.clone(),
        width=og_num_patches_y,  # this will hurt nonsquareness
        height=og_num_patches_y,
    )


# https://www.reddit.com/r/learnmath/comments/v1crd7/linear_algebra_qr_to_ql_decomposition/
def ql_decomposition(A):
    P = torch.tensor([[0, 0, 1], [0, 1, 0], [1, 0, 0]], device=A.device).float()
    A_tilde = torch.matmul(A, P)
    Q_tilde, R_tilde = torch.linalg.qr(A_tilde)
    Q = torch.matmul(Q_tilde, P)
    L = torch.matmul(torch.matmul(P, R_tilde), P)
    d = torch.diag(L)
    Q[:, 0] *= torch.sign(d[0])
    Q[:, 1] *= torch.sign(d[1])
    Q[:, 2] *= torch.sign(d[2])
    L[0] *= torch.sign(d[0])
    L[1] *= torch.sign(d[1])
    L[2] *= torch.sign(d[2])
    return Q, L


def compute_optimal_rotation_alignment(A, B):
    """
    Compute optimal R that minimizes: || A - B @ R ||_F

    Args:
        A (torch.Tensor): (N, 3)
        B (torch.Tensor): (N, 3)

    Returns:
        R (torch.tensor): (3, 3)
    """
    # normally with R @ B, this would be A @ B.T
    H = B.T @ A
    U, _, Vh = torch.linalg.svd(H, full_matrices=True)
    s = torch.linalg.det(U @ Vh)
    S_prime = torch.diag(torch.tensor([1, 1, torch.sign(s)], device=A.device))
    return U @ S_prime @ Vh


def compute_optimal_rotation_intrinsics(
    rays_origin, rays_target, z_threshold=1e-4, reproj_threshold=0.2
):
    """
    Note: for some reason, f seems to be 1/f.

    Args:
        rays_origin (torch.Tensor): (N, 3)
        rays_target (torch.Tensor): (N, 3)
        z_threshold (float): Threshold for z value to be considered valid.

    Returns:
        R (torch.tensor): (3, 3)
        focal_length (torch.tensor): (2,)
        principal_point (torch.tensor): (2,)
    """
    device = rays_origin.device
    z_mask = torch.logical_and(
        torch.abs(rays_target) > z_threshold, torch.abs(rays_origin) > z_threshold
    )[:, 2]

    rays_target = rays_target[z_mask]
    rays_origin = rays_origin[z_mask]
    rays_origin = rays_origin[:, :2] / rays_origin[:, -1:]
    rays_target = rays_target[:, :2] / rays_target[:, -1:]

    try:
        A, _ = cv2.findHomography(
            rays_origin.cpu().numpy(),
            rays_target.cpu().numpy(),
            cv2.RANSAC,
            reproj_threshold,
        )
    except Exception:
        A, _ = cv2.findHomography(
            rays_origin.cpu().numpy(),
            rays_target.cpu().numpy(),
            cv2.RANSAC,
            reproj_threshold,
        )
    A = torch.from_numpy(A).float().to(device)

    if torch.linalg.det(A) < 0:
        # TODO: Find a better fix for this. This gives the correct R but incorrect
        # intrinsics.
        A = -A

    R, L = ql_decomposition(A)
    L = L / L[2][2]

    f = torch.stack((L[0][0], L[1][1]))
    # f = torch.stack(((L[0][0] + L[1][1]) / 2, (L[0][0] + L[1][1]) / 2))
    pp = torch.stack((L[2][0], L[2][1]))
    return R, f, pp


# DONE
def compute_ndc_coordinates(
    crop_parameters: Optional[Float[Tensor, "... 4"]] = None,
    num_patches_x=16,
    num_patches_y=16,
    use_half_pix: bool = True,
    depths: Optional[Float[Tensor, "... H W"]] = None,
    device: Optional[str] = None,
):
    """
    Computes NDC Grid using crop_parameters. If crop_parameters is not provided,
    then it assumes that the crop is the entire image (corresponding to an NDC grid
    where top left corner is (1, 1) and bottom right corner is (-1, -1)).
    """

    if crop_parameters is None:
        cc_x, cc_y, width = 0, 0, 2
        batch_dims = tuple()
        device = depths.device if device is None else device
    else:
        cc_x, cc_y, width, _ = crop_parameters.unbind(dim=-1)
        batch_dims = crop_parameters.shape[:-1]
        device = crop_parameters.device
        # make these broadcast over H, W
        cc_x = cc_x.unsqueeze(-1).unsqueeze(-1)
        cc_y = cc_y.unsqueeze(-1).unsqueeze(-1)
        width = width.unsqueeze(-1).unsqueeze(-1)

    # TODO(abhigyan) Make sure this is correct for opencv
    # The way to test this is to unproject and ensure projections line up
    dx = 1 / num_patches_x
    dy = 1 / num_patches_y
    if use_half_pix:
        min_y = 1 - dy
        max_y = -min_y
        min_x = 1 - dx
        max_x = -min_x
    else:
        min_y = min_x = 1
        max_y = -1 + 2 * dy
        max_x = -1 + 2 * dx

    y, x = torch.meshgrid(
        torch.linspace(min_y, max_y, num_patches_y, dtype=torch.float32, device=device),
        torch.linspace(min_x, max_x, num_patches_x, dtype=torch.float32, device=device),
        indexing="ij",
    )
    y = y.view(*(1 for _ in batch_dims), *y.shape).expand((*batch_dims, *y.shape))
    x = x.view(*(1 for _ in batch_dims), *x.shape).expand((*batch_dims, *x.shape))

    x_prime = x * width / 2 - cc_x
    y_prime = y * width / 2 - cc_y

    z = depths if depths is not None else torch.ones_like(x)

    xyd_grid = torch.stack([x_prime, y_prime, z], dim=-1)

    return xyd_grid


def undistort_ndc_coordinates(
    ndc_coordinates, principal_point, focal_length, distortion_coefficients
):
    """
    Given NDC coordinates from a fisheye camera, computes where the coordinates would
    have been for a pinhole camera.

    Args:
        ndc_coordinates (torch.Tensor): (H, W, 3)
        principal_point (torch.Tensor): (2,)
        focal_length (torch.Tensor): (2,)
        distortion_coefficients (torch.Tensor): (4,)

    Returns:
        torch.Tensor: (H, W, 3)
    """
    device = ndc_coordinates.device
    x = ndc_coordinates[..., 0]
    y = ndc_coordinates[..., 1]
    d = ndc_coordinates[..., 2]
    # Compute normalized coordinates (using opencv convention where negative is top-left
    x = -(x - principal_point[0]) / focal_length[0]
    y = -(y - principal_point[1]) / focal_length[1]
    distorted = torch.stack((x.flatten(), y.flatten()), 1).unsqueeze(1).cpu().numpy()
    undistorted = cv2.fisheye.undistortPoints(
        distorted, np.eye(3), distortion_coefficients.cpu().numpy(), np.eye(3)
    )
    u = torch.tensor(undistorted[:, 0, 0], device=device)
    v = torch.tensor(undistorted[:, 0, 1], device=device)
    new_x = -u * focal_length[0] + principal_point[0]
    new_y = -v * focal_length[1] + principal_point[1]
    return torch.stack((new_x.reshape(x.shape), new_y.reshape(y.shape), d), -1)


def get_identity_cameras_with_intrinsics(cameras):
    D = len(cameras)
    device = cameras.R.device

    new_cameras = cameras.clone()
    new_cameras.R = torch.eye(3, device=device).unsqueeze(0).repeat((D, 1, 1))
    new_cameras.T = torch.zeros((D, 3), device=device)

    return new_cameras


@torch.autocast(device_type="cuda", enabled=False)
def normalize_cameras_batch(
    cameras: PerspectiveCameras,
    depths=None,
    num_patches_x=16,
    num_patches_y=16,
    scale_fix_method: ScaleFixMethod = "first_cam_mediod",
    coordinate_system: CoordinateSystem = "V0_Rt_I",
    constant_scale: float = 1.0,
    median_depths=None,
):

    if coordinate_system == "V0_Rt_I":
        cameras, C2W0 = make_first_camera_identity(cameras, rotation_only=False)
    elif coordinate_system == "optical_axis_intersection":
        cameras, C2W0 = setup_raydiffusion_coordinate_system(cameras)
    elif coordinate_system == "centroid":
        cameras, C2W0 = setup_origin_at_centroid(cameras)
    elif coordinate_system == "V0_lookat_0":
        cameras, C2W0 = make_first_camera_identity(cameras, rotation_only=True)
    else:
        assert_never(coordinate_system)

    *B, _ = cameras.shape

    if scale_fix_method == "first_cam_mediod":
        if median_depths is not None:
            s = 1.0 / median_depths
        else:
            s = scale_first_cam_mediod(
                cameras,
                depths=depths,
                num_patches_x=num_patches_x,
                num_patches_y=num_patches_y,
            )
    elif scale_fix_method == "unit_baseline":
        s = scale_unit_baseline(
            cameras,
        )
    elif scale_fix_method == "none":
        s = torch.ones(B, device=cameras.device, dtype=cameras.dtype)
    elif scale_fix_method == "constant":
        s = torch.zeros(B, device=cameras.device, dtype=cameras.dtype).fill_(
            constant_scale
        )
    elif scale_fix_method == "max_pairwise":
        s = scale_pairwise(cameras, "max")
    elif scale_fix_method == "mean_pairwise":
        s = scale_pairwise(cameras, "mean")
    elif scale_fix_method == "V0_at_dist_1":
        s = scale_to_first_view_dist_1(cameras)
    else:
        assert_never(scale_fix_method)

    cameras.extrinsics[..., :3, 3] *= rearrange(s, "... -> ... () ()")

    return cameras, s, C2W0


@torch.autocast(device_type="cuda", enabled=False)
def scale_to_first_view_dist_1(
    cameras: PerspectiveCameras,
):
    dist = cameras[0].get_camera_position().norm()
    return 1 / dist


@torch.autocast(device_type="cuda", enabled=False)
def scale_pairwise(
    cameras: PerspectiveCameras,
    reduction: Literal["mean", "max"],
):
    points = cameras.get_camera_position()
    sq_norms = torch.sum(points**2, dim=-1)
    dist_sq = sq_norms[:, None] + sq_norms[None, :] - 2 * torch.mm(points, points.t())
    dist = torch.sqrt(torch.relu(dist_sq))

    if reduction == "mean":
        mask = torch.eye(points.size(0), device=points.device).bool()
        dist = dist.masked_fill(mask, float("nan"))
        scale = torch.nanmean(dist)
    elif reduction == "max":
        scale = torch.max(dist)
    else:
        assert_never(reduction)
    return 1 / scale


@torch.autocast(device_type="cuda", enabled=False)
def scale_first_cam_mediod(
    cameras: PerspectiveCameras,
    depths,
    num_patches_x=16,
    num_patches_y=16,
):
    B, V = cameras.shape
    verts = cameras_unproject_points(
        cameras,
        num_patches_y,
        num_patches_x,
        depths,
    )
    verts = verts.reshape((B, V, -1, 3))
    first_cam_verts = verts[..., 0, :, :]
    p_intersect = torch.median(first_cam_verts, dim=-2).values
    first_camera_positions = cameras[:, 0].get_camera_position()
    d = torch.norm(p_intersect - first_camera_positions, dim=-1)
    d = d.clamp_min(0.001)
    return 1 / d


@torch.autocast(device_type="cuda", enabled=False)
def scale_unit_baseline(
    cameras: PerspectiveCameras,
    target_baseline_length: float = 1.0,
):
    # 15 is a rough guess for what the median scale is for Co3D
    T = cameras.extrinsics[..., :3, 3]
    first_two_cam_centers = T[..., :2, :]
    diff = first_two_cam_centers[..., 1, :] - first_two_cam_centers[..., 0, :]
    baseline_length = diff.norm(dim=-1)
    return target_baseline_length / baseline_length


@torch.autocast(device_type="cuda", enabled=False)
def setup_raydiffusion_coordinate_system(
    cameras: PerspectiveCameras,
) -> tuple[PerspectiveCameras, torch.Tensor]:
    W2C0 = cameras.extrinsics[..., 0:1, :, :].float()
    C2W0 = W2C0.inverse()

    intersection_point = compute_optical_axis_intersection(cameras)
    C2W0[..., :3, 3] = intersection_point.view(-1, 3)

    extrinsics = cameras.extrinsics.float() @ C2W0
    return PerspectiveCameras(
        extrinsics=extrinsics,
        intrinsics=cameras.intrinsics.float().clone(),
        height=cameras.height,
        width=cameras.width,
    ), C2W0


@torch.autocast(device_type="cuda", enabled=False)
def setup_origin_at_centroid(
    cameras: PerspectiveCameras,
) -> tuple[PerspectiveCameras, torch.Tensor]:
    W2C0 = cameras.extrinsics[..., 0:1, :, :].float()
    C2W0 = W2C0.inverse()

    centroid = cameras.get_camera_position().mean(dim=-2)
    C2W0[..., :3, 3] = centroid.view(-1, 3)

    extrinsics = cameras.extrinsics.float() @ C2W0
    return PerspectiveCameras(
        extrinsics=extrinsics,
        intrinsics=cameras.intrinsics.float().clone(),
        height=cameras.height,
        width=cameras.width,
    ), C2W0


def compute_optical_axis_intersection(cameras: PerspectiveCameras):
    rays = cameras_to_rays_batch(
        cameras.scale_to_size(1, 1), 1, 1, mode="segment"
    ).to_point_direction()
    origins = rays.get_origins()[..., 0, :]  # [N,3]
    directions = rays.get_directions()[..., 0, :]  # [N, 3]

    directions = torch.nn.functional.normalize(directions, dim=-1)
    S = torch.eye(
        origins.shape[-1], device=origins.device, dtype=origins.dtype
    ) - directions.unsqueeze(-1) @ directions.unsqueeze(-2)
    intersection = torch.linalg.lstsq(
        S.sum(-3), (S @ origins.unsqueeze(-1)).sum(-3)
    ).solution.squeeze(-1)
    return intersection


@torch.autocast(device_type="cuda", enabled=False)
def make_first_camera_identity(
    cameras: PerspectiveCameras, rotation_only=True
) -> tuple[PerspectiveCameras, torch.Tensor]:
    W2C0 = cameras.extrinsics[..., 0:1, :, :].float()
    C2W0 = W2C0.inverse()
    if rotation_only:
        C2W0[..., :3, 3] = 0.0

    extrinsics = cameras.extrinsics.float() @ C2W0
    return PerspectiveCameras(
        extrinsics=extrinsics,
        intrinsics=cameras.intrinsics.float().clone(),
        height=cameras.height,
        width=cameras.width,
    ), C2W0


@torch.autocast(device_type="cuda", enabled=False)
def cameras_to_rays_batch(
    cameras: PerspectiveCameras,
    num_patches_x=16,
    num_patches_y=16,
    depths: torch.Tensor = None,
    mode=None,
    depth_resolution=1,
) -> Rays:
    cameras = cameras.clone()

    # xyd_grid = compute_ndc_coordinates(
    #     crop_parameters=crop_parameters,
    #     use_half_pix=True,
    #     num_patches_x=num_patches_x,
    #     num_patches_y=num_patches_y,
    #     depths=depths,
    #     device=cameras.device,
    # )
    # xyd_grid = xyd_grid.reshape(cameras.shape[1], -1, 3).to(torch.float32)

    unprojected = cameras_unproject_points(
        cameras, num_patches_y, num_patches_x, depths
    )

    origins = cameras.get_camera_position()
    origins = repeat(origins, "... D -> ... P D", P=num_patches_x * num_patches_y)

    if mode == "segment":
        rays = Rays(
            origins=origins,
            segments=unprojected,
            num_patches_x=num_patches_x,
            num_patches_y=num_patches_y,
            mode=mode,
            depth_resolution=depth_resolution,
            row_form=True,
        )
    elif mode == "plucker" or mode == "ray":
        unprojected_ones = torch.stack(unprojected)
        directions = unprojected_ones - origins

        rays = Rays(
            origins=origins,
            directions=directions,
            num_patches_x=num_patches_x,
            num_patches_y=num_patches_y,
            mode="ray",
        )

        if mode == "plucker":
            rays = rays.to_plucker()
    return rays


@torch.autocast(device_type="cuda", enabled=False)
def cameras_unproject_points(
    cameras: PerspectiveCameras,
    H,
    W,
    depth=None,
):
    device = cameras.intrinsics.device

    uu, vv = torch.meshgrid(
        torch.arange(W, device=device),
        torch.arange(H, device=device),
        indexing="xy",
    )

    # [H, W, 3]
    grid = torch.stack(
        [
            uu.to(torch.float32) + 0.5,
            vv.to(torch.float32) + 0.5,
            torch.ones((W, H), device=device),
        ],
        dim=-1,
    )

    grid = rearrange(grid, "H W D -> (H W) D")
    # expand to however many batch dims we have
    grid = grid.view((*[1 for _ in cameras.shape], *grid.shape))

    K = cameras.intrinsics.float()

    new_K = torch.zeros(*K.shape[:-2], 4, 4, device=device, dtype=K.dtype)
    new_K[..., :3, :3] = K
    new_K[..., -1, -1] = 1.0
    W2C = cameras.extrinsics.float()
    P = new_K @ W2C
    P_inv = P.float().inverse()

    if depth is not None:
        depth = rearrange(depth, "... H W -> ... (H W) ()")
        grid = grid * depth

    ones = torch.ones_like(grid[..., 0:1])
    grid = torch.cat([grid, ones], dim=-1)

    grid = torch.matmul(grid, P_inv.mT)
    grid = dehomogenize(grid)

    return grid


@torch.autocast(device_type="cuda", enabled=False)
def cameras_project_points(
    cameras: PerspectiveCameras,
    world_points,
):
    ones = torch.ones_like(world_points[..., 0:1])
    world_points = torch.cat([world_points, ones], dim=-1)
    K = cameras.intrinsics.float()
    new_K = torch.zeros(*K.shape[:-2], 4, 4, device=K.device, dtype=K.dtype)
    new_K[..., :3, :3] = K
    new_K[..., -1, -1] = 1.0
    P = new_K @ cameras.extrinsics
    projections = torch.matmul(world_points, P.mT)
    projections = dehomogenize(dehomogenize(projections))
    return projections


@torch.autocast(device_type="cuda", enabled=False)
def rays_to_w2c(
    origin: Float[Tensor, "... three"], diff: Float[Tensor, "... three"]
) -> Float[Tensor, "... four foud"]:
    """This is different from rays to cam. This builds Rt for individual rays. the other one fits a camera to a bunch of rays."""
    dir = torch.nn.functional.normalize(diff, dim=-1)

    I_dir = torch.zeros_like(dir)
    I_dir[..., 2] = 1.0

    v = torch.cross(I_dir, dir, dim=-1)
    c = (I_dir * dir).sum(dim=-1)

    vx, vy, vz = v.unbind(-1)
    zz = torch.zeros_like(vx)

    K = torch.stack(
        (
            torch.stack((zz, -vz, vy), dim=-1),
            torch.stack((vz, zz, -vx), dim=-1),
            torch.stack((-vy, vx, zz), dim=-1),
        ),
        dim=-2,
    )

    K2 = K @ K

    I_3x3 = torch.eye(3, device=dir.device, dtype=dir.dtype)
    I_3x3 = I_3x3.expand(dir.shape[:-1] + (3, 3))

    c_ = c.unsqueeze(-1).unsqueeze(-1)
    R_c2w = I_3x3 + K + K2 / (1.0 + c_)

    # when dir ~= -I_dir, c ~= -1, which causes issues
    # in that case, replace with a flip
    eps = 1e-6
    mask = (c < -1.0 + eps).to(dir.dtype)
    mask = mask.unsqueeze(-1).unsqueeze(-1)

    R_op = torch.zeros_like(R_c2w)
    R_op[..., 0, 0] = 1.0
    R_op[..., 1, 1] = -1.0
    R_op[..., 2, 2] = -1.0

    R_c2w = R_c2w * (1.0 - mask) + R_op * mask

    R_wc = R_c2w.transpose(-1, -2)

    t_wc = -(R_wc @ origin.unsqueeze(-1)).squeeze(-1)

    Rt = torch.eye(4, device=dir.device, dtype=dir.dtype)
    Rt = Rt.expand(dir.shape[:-1] + (4, 4)).clone()

    Rt[..., :3, :3] = R_wc
    Rt[..., :3, 3] = t_wc

    return Rt


@torch.autocast(device_type="cuda", enabled=False)
def rays_to_KRt_old(
    origin: Float[Tensor, "... three"],
    diff: Float[Tensor, "... three"],
    patch_size: int,
    eps: float = 1e-7,
) -> PerspectiveCameras:
    dir = torch.nn.functional.normalize(diff, dim=-1)

    f_vertical = torch.zeros_like(dir[..., 0])
    d = (dir[..., :-1, :, :] * dir[..., 1:, :, :]).sum(-1).clamp(-1 + eps, 1 - eps)
    inv_tan_vertical = d / torch.sqrt(1 - d * d)

    f_vertical[..., 1:, :] += inv_tan_vertical * patch_size
    f_vertical[..., :-1, :] += inv_tan_vertical * patch_size
    f_vertical[..., 1:-1, :] *= 0.5

    f_horizontal = torch.zeros_like(dir[..., 0])
    d = (dir[..., :, :-1, :] * dir[..., :, 1:, :]).sum(-1).clamp(-1 + eps, 1 - eps)
    inv_tan_horizontal = d / torch.sqrt(1 - d * d)
    f_horizontal[..., :, 1:] += inv_tan_horizontal * patch_size
    f_horizontal[..., :, :-1] += inv_tan_horizontal * patch_size
    f_horizontal[..., :, 1:-1] *= 0.5

    right = torch.zeros_like(dir)
    right[..., 1:, :] += dir[..., 1:, :] - dir[..., :-1, :]
    right[..., :-1, :] += dir[..., :-1, :] - dir[..., 1:, :]
    right[..., 1:-1, :] *= 0.5

    z_cam = dir
    x_cam = right - (right * z_cam).sum(-1, keepdim=True) * z_cam
    x_cam = torch.nn.functional.normalize(x_cam, dim=-1)
    y_cam = torch.cross(z_cam, x_cam, dim=-1)

    R = torch.stack([x_cam, y_cam, z_cam], dim=-2)
    t = torch.matmul(-R, origin.unsqueeze(-1)).squeeze(-1)

    Rt = torch.eye(4, device=dir.device, dtype=dir.dtype)
    Rt = Rt.expand(dir.shape[:-1] + (4, 4)).clone()

    Rt[..., :3, :3] = R
    Rt[..., :3, 3] = t

    K = torch.zeros_like(R)
    K[..., 0, 0] = f_horizontal
    K[..., 1, 1] = f_vertical
    K[..., 2, 2] = 1

    return PerspectiveCameras(
        extrinsics=Rt,
        intrinsics=K,
        width=patch_size,
        height=patch_size,
    )


@torch.autocast(device_type="cuda", enabled=False)
def tangent(v: Tensor, z: Tensor) -> Tensor:
    return v - (v * z).sum(-1, keepdim=True) * z


@torch.autocast(device_type="cuda", enabled=False)
def rays_to_patch_cameras(
    origin: Float[Tensor, "... three"],
    diff: Float[Tensor, "... three"],
    patch_size: int,
    eps: float = 1e-7,
    average_origin: bool = True,
    return_single_camera_per_view: bool = False,
) -> PerspectiveCameras:
    dir = torch.nn.functional.normalize(diff, dim=-1)
    *_, H, W, _ = dir.shape

    dDdu = torch.zeros_like(dir)
    dDdu[..., :, 1:-1, :] = 0.5 * (dir[..., :, 2:, :] - dir[..., :, :-2, :])
    dDdu[..., :, 0, :] = dir[..., :, 1, :] - dir[..., :, 0, :]  # noqa
    dDdu[..., :, -1, :] = dir[..., :, -1, :] - dir[..., :, -2, :]  # noqa

    dDdv = torch.zeros_like(dir)
    dDdv[..., 1:-1, :, :] = 0.5 * (dir[..., 2:, :, :] - dir[..., :-2, :, :])
    dDdv[..., 0, :, :] = dir[..., 1, :, :] - dir[..., 0, :, :]  # noqa
    dDdv[..., -1, :, :] = dir[..., -1, :, :] - dir[..., -2, :, :]  # noqa

    if return_single_camera_per_view:
        dDdu = dDdu.mean(dim=(-2, -3)) * H
        dDdv = dDdv.mean(dim=(-2, -3)) * W
        dir = torch.nn.functional.normalize(dir.mean(dim=(-2, -3)), dim=-1, eps=eps)

    tx = tangent(dDdu, dir)
    ty = tangent(dDdv, dir)

    fx = patch_size / (tx.norm(dim=-1) + eps)
    fy = patch_size / (ty.norm(dim=-1) + eps)

    x_cam = torch.nn.functional.normalize(tx, dim=-1, eps=eps)
    y_raw = ty - (ty * x_cam).sum(-1, keepdim=True) * x_cam
    y_cam = torch.nn.functional.normalize(y_raw, dim=-1, eps=eps)

    if average_origin or return_single_camera_per_view:
        origin = origin.mean(dim=(-2, -3), keepdim=True)
        if not return_single_camera_per_view:
            origin = repeat(origin, "... () () C -> ... H W C", H=H, W=W)
        else:
            # get rid of those H, W keepdims
            origin = origin[..., 0, 0, :]

    R = torch.stack([x_cam, y_cam, dir], dim=-2)
    t = torch.matmul(-R, origin.unsqueeze(-1)).squeeze(-1)

    Rt = torch.eye(4, device=dir.device, dtype=dir.dtype)
    Rt = Rt.expand(dir.shape[:-1] + (4, 4)).clone()

    Rt[..., :3, :3] = R
    Rt[..., :3, 3] = t

    cx = (patch_size - 1) * 0.5
    cy = (patch_size - 1) * 0.5

    K = torch.zeros_like(R)
    K[..., 0, 0] = fx
    K[..., 1, 1] = fy
    K[..., 0, 2] = cx
    K[..., 1, 2] = cy
    K[..., 2, 2] = 1

    return PerspectiveCameras(
        extrinsics=Rt,
        intrinsics=K,
        width=patch_size,
        height=patch_size,
    )


@torch.autocast(device_type="cuda", enabled=False)
def rays_to_patch_cameras_2(
    origin: Float[Tensor, "... three"],
    directions: Float[Tensor, "... three"],
    patch_size: int,
    eps: float = 1e-7,
) -> PerspectiveCameras:

    origin = origin.mean(dim=(-2, -3), keepdim=True)
    dir = directions - origin
    origin = origin[..., 0, 0, :]

    # dir = torch.nn.functional.normalize(dir, dim=-1)
    *_, H, W, _ = dir.shape

    dDdu = torch.zeros_like(dir)
    dDdu[..., :, 1:-1, :] = 0.5 * (dir[..., :, 2:, :] - dir[..., :, :-2, :])
    dDdu[..., :, 0, :] = dir[..., :, 1, :] - dir[..., :, 0, :]  # noqa
    dDdu[..., :, -1, :] = dir[..., :, -1, :] - dir[..., :, -2, :]  # noqa

    dDdv = torch.zeros_like(dir)
    dDdv[..., 1:-1, :, :] = 0.5 * (dir[..., 2:, :, :] - dir[..., :-2, :, :])
    dDdv[..., 0, :, :] = dir[..., 1, :, :] - dir[..., 0, :, :]  # noqa
    dDdv[..., -1, :, :] = dir[..., -1, :, :] - dir[..., -2, :, :]  # noqa

    dDdu = dDdu.mean(dim=(-2, -3)) * W
    dDdv = dDdv.mean(dim=(-2, -3)) * H

    fx = patch_size / (dDdu.norm(dim=-1) + eps)
    fy = patch_size / (dDdv.norm(dim=-1) + eps)

    x_cam = torch.nn.functional.normalize(dDdu, dim=-1, eps=eps)
    y_raw = dDdv - (dDdv * x_cam).sum(-1, keepdim=True) * x_cam
    y_cam = torch.nn.functional.normalize(y_raw, dim=-1, eps=eps)
    z_cam = torch.cross(x_cam, y_cam, dim=-1)

    R = torch.stack([x_cam, y_cam, z_cam], dim=-2)
    t = torch.matmul(-R, origin.unsqueeze(-1)).squeeze(-1)

    Rt = torch.eye(4, device=dir.device, dtype=dir.dtype)
    Rt = Rt.expand(dir.shape[:-3] + (4, 4)).clone()

    Rt[..., :3, :3] = R
    Rt[..., :3, 3] = t

    cx = (patch_size - 1) * 0.5
    cy = (patch_size - 1) * 0.5

    K = torch.zeros_like(R)
    K[..., 0, 0] = fx
    K[..., 1, 1] = fy
    K[..., 0, 2] = cx
    K[..., 1, 2] = cy
    K[..., 2, 2] = 1

    return PerspectiveCameras(
        extrinsics=Rt,
        intrinsics=K,
        width=patch_size,
        height=patch_size,
    )


def rays_to_camera_3(
    origin: Tensor,
    directions: Tensor,
    image_size: int,
    eps: float = 1e-7,
):
    origin = origin.mean(dim=(-2, -3), keepdim=True)
    dir = directions - origin
    dir = torch.nn.functional.normalize(dir, dim=-1)
    origin = origin[..., 0, 0, :]

    *_, H, W, _ = dir.shape

    ## 1. Find the true optical axis (Z) by averaging the dead-center pixels
    ## For a 256x256 grid, the center is between indices 127 and 128
    Z_true = torch.nn.functional.normalize(dir.mean(dim=(-2, -3)), dim=-1)

    ## 2. Un-project the spherical rays back onto the flat Z=1 plane
    ## This mathematically reverses the normalization
    dir = dir / (dir * Z_true.unsqueeze(-2).unsqueeze(-2)).sum(-1, keepdim=True)

    # slope of the least squares line passing through the origin
    # is m = \frac{x.y}{x.x}, x is uniformly spaced grid of pixel
    # coords here.
    u = torch.arange(W, device=dir.device, dtype=dir.dtype)
    u_centered = u - (W - 1) / 2.0
    weight_u = u_centered / (u_centered**2).sum()

    v = torch.arange(H, device=dir.device, dtype=dir.dtype)
    v_centered = v - (H - 1) / 2.0
    weight_v = v_centered / (v_centered**2).sum()

    step_x = einsum(dir, weight_u, "... h w c, w -> ... h c").mean(dim=-2)
    step_y = einsum(dir, weight_v, "... h w c, h -> ... w c").mean(dim=-2)

    # spans are the least squares x and y vectors for this camera
    span_x = step_x * W
    span_y = step_y * H

    norm_x = torch.sqrt((span_x**2).sum(dim=-1) + eps)
    norm_y = torch.sqrt((span_y**2).sum(dim=-1) + eps)

    fx = image_size / norm_x
    fy = image_size / norm_y

    x_cam = span_x / norm_x.unsqueeze(-1)

    y_raw = span_y - (span_y * x_cam).sum(-1, keepdim=True) * x_cam
    norm_y_raw = torch.sqrt((y_raw**2).sum(dim=-1) + eps)
    y_cam = y_raw / norm_y_raw.unsqueeze(-1)

    z_cam = torch.cross(x_cam, y_cam, dim=-1)

    R = torch.stack([x_cam, y_cam, z_cam], dim=-2)
    t = torch.matmul(-R, origin.unsqueeze(-1)).squeeze(-1)

    Rt = torch.eye(4, device=dir.device, dtype=dir.dtype)
    Rt = Rt.expand(dir.shape[:-3] + (4, 4)).clone()

    Rt[..., :3, :3] = R
    Rt[..., :3, 3] = t

    cx = (image_size - 1) * 0.5
    cy = (image_size - 1) * 0.5

    K = torch.zeros_like(R)
    K[..., 0, 0] = fx
    K[..., 1, 1] = fy
    K[..., 0, 2] = cx
    K[..., 1, 2] = cy
    K[..., 2, 2] = 1.0

    return PerspectiveCameras(
        extrinsics=Rt,
        intrinsics=K,
        width=image_size,
        height=image_size,
    )


def rays_to_camera_4(
    origin: Tensor,
    directions: Tensor,
    image_size: int,
    eps: float = 1e-7,
):
    origin = origin.mean(dim=(-2, -3), keepdim=True)
    dir = directions - origin
    dir = torch.nn.functional.normalize(dir, dim=-1)
    origin = origin[..., 0, 0, :]

    *_, H, W, _ = dir.shape

    u = torch.arange(W, device=dir.device, dtype=dir.dtype)
    u_centered = u - (W - 1) / 2.0
    weight_u = u_centered / (u_centered**2).sum()

    v = torch.arange(H, device=dir.device, dtype=dir.dtype)
    v_centered = v - (H - 1) / 2.0
    weight_v = v_centered / (v_centered**2).sum()

    step_x = torch.einsum("...hwc, w -> ...hc", dir, weight_u).mean(dim=-2)
    step_y = torch.einsum("...hwc, h -> ...wc", dir, weight_v).mean(dim=-2)

    x_cam = torch.nn.functional.normalize(step_x, dim=-1, eps=eps)

    y_raw = step_y - (step_y * x_cam).sum(-1, keepdim=True) * x_cam
    y_cam = torch.nn.functional.normalize(y_raw, dim=-1, eps=eps)

    z_cam = torch.cross(x_cam, y_cam, dim=-1)

    R = torch.stack([x_cam, y_cam, z_cam], dim=-2)
    t = torch.matmul(-R, origin.unsqueeze(-1)).squeeze(-1)

    u_proj = (dir * x_cam.unsqueeze(-2).unsqueeze(-2)).sum(dim=-1)  # ... H, W
    v_proj = (dir * y_cam.unsqueeze(-2).unsqueeze(-2)).sum(dim=-1)
    w_proj = (dir * z_cam.unsqueeze(-2).unsqueeze(-2)).sum(dim=-1).clamp(min=eps)

    u_grid = u_centered.unsqueeze(0).expand(H, W)
    v_grid = v_centered.unsqueeze(1).expand(H, W)

    X_u = u_grid * w_proj
    X_v = v_grid * w_proj

    # Solve for focal length using flipped least squares to eliminate attenuation bias
    f_x = (X_u**2).sum(dim=(-2, -1)) / ((X_u * u_proj).sum(dim=(-2, -1)) + eps)
    f_y = (X_v**2).sum(dim=(-2, -1)) / ((X_v * v_proj).sum(dim=(-2, -1)) + eps)

    Rt = torch.eye(4, device=dir.device, dtype=dir.dtype)
    Rt = Rt.expand(dir.shape[:-3] + (4, 4)).clone()
    Rt[..., :3, :3] = R
    Rt[..., :3, 3] = t

    cx = (image_size - 1) * 0.5
    cy = (image_size - 1) * 0.5

    K = torch.zeros_like(R)
    K[..., 0, 0] = f_x
    K[..., 1, 1] = f_y
    K[..., 0, 2] = cx
    K[..., 1, 2] = cy
    K[..., 2, 2] = 1.0

    return PerspectiveCameras(
        extrinsics=Rt,
        intrinsics=K,
        width=image_size,
        height=image_size,
    )


def rays_to_camera(
    origin: Tensor,
    directions: Tensor,
    image_size: int,
    eps: float = 1e-7,
):
    origin = origin.mean(dim=(-2, -3), keepdim=True)
    dir = directions
    dir = torch.nn.functional.normalize(dir, dim=-1)
    origin = origin[..., 0, 0, :]

    *_, H, W, _ = dir.shape

    ## 1. Find the true optical axis (Z) by averaging the dead-center pixels
    ## For a 256x256 grid, the center is between indices 127 and 128
    Z_true = torch.nn.functional.normalize(dir.mean(dim=(-2, -3)), dim=-1)

    ## 2. Un-project the spherical rays back onto the flat Z=1 plane
    ## This mathematically reverses the normalization
    dir = dir / (dir * Z_true.unsqueeze(-2).unsqueeze(-2)).sum(-1, keepdim=True)

    # slope of the least squares line passing through the origin
    # is m = \frac{x.y}{x.x}, x is uniformly spaced grid of pixel
    # coords here.
    u = torch.arange(W, device=dir.device, dtype=dir.dtype)
    u_centered = u - (W - 1) / 2.0
    weight_u = u_centered / (u_centered**2).sum()

    v = torch.arange(H, device=dir.device, dtype=dir.dtype)
    v_centered = v - (H - 1) / 2.0
    weight_v = v_centered / (v_centered**2).sum()

    step_x = einsum(dir, weight_u, "... h w c, w -> ... h c").mean(dim=-2)
    step_y = einsum(dir, weight_v, "... h w c, h -> ... w c").mean(dim=-2)

    # spans are the least squares x and y vectors for this camera
    span_x = step_x * W
    span_y = step_y * H

    norm_x = torch.sqrt((span_x**2).sum(dim=-1) + eps)
    norm_y = torch.sqrt((span_y**2).sum(dim=-1) + eps)

    fx = image_size / norm_x
    fy = image_size / norm_y

    z_cam = Z_true
    x_raw = span_x - (span_x * z_cam).sum(-1, keepdim=True) * z_cam
    x_cam = torch.nn.functional.normalize(x_raw, dim=-1)
    y_cam = torch.cross(z_cam, x_cam, dim=-1)

    R = torch.stack([x_cam, y_cam, z_cam], dim=-2)
    t = torch.matmul(-R, origin.unsqueeze(-1)).squeeze(-1)

    Rt = torch.eye(4, device=dir.device, dtype=dir.dtype)
    Rt = Rt.expand(dir.shape[:-3] + (4, 4)).clone()

    Rt[..., :3, :3] = R
    Rt[..., :3, 3] = t

    cx = (image_size - 1) * 0.5
    cy = (image_size - 1) * 0.5

    K = torch.zeros_like(R)
    K[..., 0, 0] = fx
    K[..., 1, 1] = fy
    K[..., 0, 2] = cx
    K[..., 1, 2] = cy
    K[..., 2, 2] = 1.0

    return PerspectiveCameras(
        extrinsics=Rt,
        intrinsics=K,
        width=image_size,
        height=image_size,
    )


def intersect_skew_lines_plucker(directions, moments, mask=None):
    spatial_dimension = directions.shape[-1]

    if mask is None:
        mask = torch.ones_like(directions[..., 0])

    vector_norms = torch.linalg.norm(directions, dim=-1, keepdim=True)
    directions = directions / vector_norms
    moments = moments / vector_norms

    identity_matrix = torch.eye(
        spatial_dimension, device=directions.device, dtype=directions.dtype
    )

    direction_column = directions.unsqueeze(-1)
    direction_row = directions.unsqueeze(-2)
    outer_products = direction_column * direction_row

    projection_matrices = identity_matrix - outer_products
    projection_matrices = projection_matrices * mask.unsqueeze(-1).unsqueeze(-1)

    left_hand_side = projection_matrices.sum(dim=-3)

    cross_products = torch.cross(directions, moments, dim=-1)
    cross_products = cross_products * mask.unsqueeze(-1)

    right_hand_side = cross_products.sum(dim=-2).unsqueeze(-1)

    intersection_points = torch.linalg.lstsq(
        left_hand_side, right_hand_side
    ).solution.squeeze(-1)

    if torch.any(torch.isnan(intersection_points)):
        print("NaN encountered in least squares intersection.")
        return None, None

    return intersection_points, directions
