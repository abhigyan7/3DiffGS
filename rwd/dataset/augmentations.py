import math
from dataclasses import dataclass
from typing import Self

import matplotlib.patches as patches
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F


@dataclass
class AugmentationCfg:
    angle_deg: float
    swell: float
    crop_scale: float

    start_from_step: int
    end_at_step: int

    def __call__(self, timestep: int):
        time_ratio = (timestep - self.start_from_step) / (
            self.end_at_step - self.start_from_step
        )
        time_ratio = max(min(time_ratio, 1.0), 0.0)

        angle_deg = time_ratio * self.angle_deg
        swell = 1.0 + self.swell * time_ratio
        crop_scale = 1.0 - self.crop_scale * time_ratio

        return angle_deg, swell, crop_scale

    @staticmethod
    def null() -> Self:
        return AugmentationCfg(
            angle_deg=0,
            swell=0,
            crop_scale=0,
            start_from_step=0,
            end_at_step=1,
        )


def is_monotonic(ab):
    return ab[0] <= ab[1]


def augment_camera_crops(
    images,
    intrinsics,
    extrinsics,
    bboxes,
    spatial_maps_for_nn: list,
    out_size=224,
    max_angle_deg=45.0,
    swell_range=(1.0, 1.2),
    crop_scale_range=(0.5, 1.0),
    return_debug=False,
):

    # Augment (a batch of) a number of of camera and images.
    # First, we take the bounding box and swell it (clamped to image bounds).
    # Then, we pick a random square, size defined by crop_scale_range and
    # angle by max_angle_deg, and crop the image and camera to that square.
    # - `swell_range` is the scale of the swollen bbox's side wrt the original's
    # - `crop_scale_range` is the scale of the cropped bbox's side wrt the original's
    # - `max_angle_deg` is how much we rotate (+-) relative to the image horizontal
    # To see this in action, run this file and look at the crop visualization

    ndim = images.ndim
    if ndim == 5:
        B, N, C, H_in, W_in = images.shape
        M = B * N
    else:
        N, C, H_in, W_in = images.shape
        M = N

    # if the augmentation is null, and images are already cropped to out_size
    # exit early, since grid sampling will just add artifacts
    if all(
        (
            max_angle_deg == 0.0,
            swell_range == (1.0, 1.0),
            crop_scale_range == (1.0, 1.0),
            H_in == out_size,
            W_in == out_size,
        )
    ):
        return (
            images,
            spatial_maps_for_nn,
            intrinsics,
            extrinsics,
        )

    device = images.device
    dtype = images.dtype

    images_flat = images.view(M, C, H_in, W_in)
    intrinsics_flat = intrinsics.view(M, 3, 3)
    extrinsics_flat = extrinsics.view(M, 4, 4)
    bboxes_flat = bboxes.view(M, 4)

    w = bboxes_flat[:, 2] - bboxes_flat[:, 0]
    h = bboxes_flat[:, 3] - bboxes_flat[:, 1]
    c_x = (bboxes_flat[:, 0] + bboxes_flat[:, 2]) / 2.0
    c_y = (bboxes_flat[:, 1] + bboxes_flat[:, 3]) / 2.0

    if not all(map(is_monotonic, (swell_range, crop_scale_range))):
        print("This should not happen")
        print(f"{max_angle_deg=} {swell_range=} {crop_scale_range=}")

    s_w = torch.empty(M, device=device, dtype=dtype).uniform_(
        swell_range[0], swell_range[1]
    )
    s_h = torch.empty(M, device=device, dtype=dtype).uniform_(
        swell_range[0], swell_range[1]
    )

    x1_s = torch.clamp(c_x - (w * s_w) / 2.0, min=0.0, max=W_in)
    y1_s = torch.clamp(c_y - (h * s_h) / 2.0, min=0.0, max=H_in)
    x2_s = torch.clamp(c_x + (w * s_w) / 2.0, min=0.0, max=W_in)
    y2_s = torch.clamp(c_y + (h * s_h) / 2.0, min=0.0, max=H_in)

    w_s = x2_s - x1_s
    h_s = y2_s - y1_s
    c_x_s = (x1_s + x2_s) / 2.0
    c_y_s = (y1_s + y2_s) / 2.0

    max_rad = math.radians(max_angle_deg)
    theta = torch.empty(M, device=device, dtype=dtype).uniform_(-max_rad, max_rad)
    theta_c = torch.cos(theta)
    theta_s = torch.sin(theta)

    S_bound_max = torch.min(w_s, h_s)
    scale_factor = torch.empty(M, device=device, dtype=dtype).uniform_(
        crop_scale_range[0], crop_scale_range[1]
    )
    S_bound = S_bound_max * scale_factor
    S = S_bound / (torch.abs(theta_c) + torch.abs(theta_s) + 1e-6)

    min_x = c_x_s - w_s / 2 + S_bound / 2
    max_x = torch.max(min_x, c_x_s + w_s / 2 - S_bound / 2)
    min_y = c_y_s - h_s / 2 + S_bound / 2
    max_y = torch.max(min_y, c_y_s + h_s / 2 - S_bound / 2)

    u_x = torch.empty(M, device=device, dtype=dtype).uniform_(0.0, 1.0)
    u_y = torch.empty(M, device=device, dtype=dtype).uniform_(0.0, 1.0)
    sq_x = min_x + u_x * (max_x - min_x)
    sq_y = min_y + u_y * (max_y - min_y)

    # if the crop is very aggressive, blur before sampling (nyquist-shannon)
    downsample_factor = S / out_size
    sigma = torch.clamp(0.3 * downsample_factor, min=0.01)
    max_sigma = sigma.max().item()

    if max_sigma > 0.5:
        K = int(math.ceil(3.0 * max_sigma)) * 2 + 1
        x = torch.arange(-(K // 2), K // 2 + 1, device=device, dtype=dtype).view(1, -1)

        g_x = torch.exp(-(x**2) / (2 * sigma.view(-1, 1) ** 2))
        g_x = g_x / g_x.sum(dim=-1, keepdim=True)

        g_2d = torch.bmm(g_x.unsqueeze(2), g_x.unsqueeze(1))
        g_2d = g_2d.unsqueeze(1).repeat(1, C, 1, 1).view(M * C, 1, K, K)

        pad = K // 2
        images_padded = F.pad(images_flat, (pad, pad, pad, pad), mode="reflect")

        H_padded, W_padded = images_padded.shape[2], images_padded.shape[3]
        images_blurred = F.conv2d(
            images_padded.view(1, M * C, H_padded, W_padded),
            g_2d,
            groups=M * C,
        )
        images_blurred = images_blurred.view(M, C, H_in, W_in)
    else:
        images_blurred = images_flat

    # Generate affine grid
    A = torch.zeros((M, 2, 3), device=device, dtype=dtype)
    A[:, 0, 0] = S * theta_c / W_in
    A[:, 0, 1] = -S * theta_s / W_in
    A[:, 0, 2] = (2 * sq_x + 1) / W_in - 1.0

    A[:, 1, 0] = S * theta_s / H_in
    A[:, 1, 1] = S * theta_c / H_in
    A[:, 1, 2] = (2 * sq_y + 1) / H_in - 1.0

    grid = F.affine_grid(A, [M, C, out_size, out_size], align_corners=False)

    cropped_images = F.grid_sample(
        images_blurred, grid, mode="bicubic", padding_mode="zeros", align_corners=False
    )
    # bicubic can result in overshoots
    cropped_images = torch.clamp(cropped_images, min=0.0, max=1.0)

    # spatial maps are things like depths and masks that don't play well
    # with linear interpolation so we downsample using nearest neighbors
    cropped_spatial_maps_for_nn = None
    cropped_spatial_maps_for_nn = []
    for spatial_map_for_nn in spatial_maps_for_nn:
        cropped_spatial_map = None
        if spatial_map_for_nn is not None:
            spatial_map_flat = spatial_map_for_nn.view(M, 1, H_in, W_in)
            original_data_type = spatial_map_flat.dtype
            cropped_spatial_map = F.grid_sample(
                spatial_map_flat.float(),
                grid,
                mode="nearest",
                padding_mode="zeros",
                align_corners=False,
            )[..., 0, :, :].to(original_data_type)
        cropped_spatial_maps_for_nn.append(cropped_spatial_map)

    sigma_cam = out_size / S

    fx = intrinsics_flat[:, 0, 0]
    fy = intrinsics_flat[:, 1, 1]
    cx = intrinsics_flat[:, 0, 2]
    cy = intrinsics_flat[:, 1, 2]

    fx_new = sigma_cam * (fx * theta_c**2 + fy * theta_s**2)
    fy_new = sigma_cam * (fx * theta_s**2 + fy * theta_c**2)

    # TODO(abhigyan): Verify if this is correct. I think this is correct
    # for align_corners=False, but I need to check downstream grid_samples
    # (feature grid in DiT refinenet etc)
    center_offset = (out_size) / 2.0
    # center_offset = (out_size + 1) / 2.0 # this would be correct for align_corners=True
    cx_new = sigma_cam * ((cx - sq_x) * theta_c + (cy - sq_y) * theta_s) + center_offset
    cy_new = (
        sigma_cam * (-(cx - sq_x) * theta_s + (cy - sq_y) * theta_c) + center_offset
    )

    new_intrinsics = torch.zeros_like(intrinsics_flat)
    new_intrinsics[:, 0, 0] = fx_new
    new_intrinsics[:, 1, 1] = fy_new
    new_intrinsics[:, 0, 2] = cx_new
    new_intrinsics[:, 1, 2] = cy_new
    new_intrinsics[:, 2, 2] = 1.0

    R_z = torch.zeros((M, 4, 4), device=device, dtype=dtype)
    R_z[:, 0, 0] = theta_c
    R_z[:, 0, 1] = theta_s
    R_z[:, 1, 0] = -theta_s
    R_z[:, 1, 1] = theta_c
    R_z[:, 2, 2] = 1.0
    R_z[:, 3, 3] = 1.0

    new_extrinsics = torch.bmm(R_z, extrinsics_flat)

    if ndim == 5:
        # our inputs were batched
        cropped_images = cropped_images.view(B, N, C, out_size, out_size)
        if cropped_spatial_maps_for_nn is not None:
            cropped_spatial_maps_for_nn = [
                c.view(B, N, c.shape[-3], out_size, out_size)
                for c in cropped_spatial_maps_for_nn
            ]
        new_intrinsics = new_intrinsics.view(B, N, 3, 3)
        new_extrinsics = new_extrinsics.view(B, N, 4, 4)

    if return_debug:
        debug_info = {
            "x1_s": x1_s,
            "y1_s": y1_s,
            "x2_s": x2_s,
            "y2_s": y2_s,
            "sq_x": sq_x,
            "sq_y": sq_y,
            "S": S,
            "theta": theta,
        }
        return (
            cropped_images,
            cropped_spatial_maps_for_nn,
            new_intrinsics,
            new_extrinsics,
            debug_info,
        )

    return (
        cropped_images,
        cropped_spatial_maps_for_nn,
        new_intrinsics,
        new_extrinsics,
    )


def visualize_crop():
    # create a dummy image with a gradient and a crosshair
    H, W = 800, 1200
    y, x = torch.meshgrid(
        torch.linspace(-1, 1, H), torch.linspace(-1, 1, W), indexing="ij"
    )
    img = torch.zeros((1, 3, H, W))
    img[0, 0] = (x + 1) / 2.0
    img[0, 1] = (y + 1) / 2.0

    # crosshair
    img[0, :, H // 2 - 10 : H // 2 + 10, :] = 1.0
    img[0, :, :, W // 2 - 10 : W // 2 + 10] = 1.0

    bbox = torch.tensor([[400.0, 200.0, 900.0, 700.0]])
    intrinsics = torch.eye(3).unsqueeze(0)
    intrinsics[0, 0, 0] = 1000.0
    intrinsics[0, 1, 1] = 1000.0
    intrinsics[0, 0, 2] = W / 2.0
    intrinsics[0, 1, 2] = H / 2.0
    exts = torch.eye(4).unsqueeze(0)

    with torch.no_grad():
        crop, _, new_intrinsics, new_exts, debug = augment_camera_crops(
            img,
            intrinsics,
            exts,
            bbox,
            spatial_maps_for_nn=[],
            out_size=224,
            return_debug=True,
        )

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 6))

    img_np = img[0].permute(1, 2, 0).numpy()
    ax1.imshow(img_np)
    ax1.set_title("Original Image with BBoxes")

    orig_w = bbox[0, 2] - bbox[0, 0]
    orig_h = bbox[0, 3] - bbox[0, 1]
    rect_orig = patches.Rectangle(
        (bbox[0, 0].item(), bbox[0, 1].item()),
        orig_w.item(),
        orig_h.item(),
        linewidth=2,
        edgecolor="red",
        facecolor="none",
        label="Original BBox",
    )
    ax1.add_patch(rect_orig)

    sw_w = debug["x2_s"][0] - debug["x1_s"][0]
    sw_h = debug["y2_s"][0] - debug["y1_s"][0]
    rect_sw = patches.Rectangle(
        (debug["x1_s"][0].item(), debug["y1_s"][0].item()),
        sw_w.item(),
        sw_h.item(),
        linewidth=2,
        edgecolor="green",
        facecolor="none",
        linestyle="--",
        label="Swollen BBox",
    )
    ax1.add_patch(rect_sw)

    sq_x, sq_y = debug["sq_x"][0].item(), debug["sq_y"][0].item()
    S, theta = debug["S"][0].item(), debug["theta"][0].item()

    corners = np.array(
        [[-S / 2, -S / 2], [S / 2, -S / 2], [S / 2, S / 2], [-S / 2, S / 2]]
    )
    rot_matrix = np.array(
        [[math.cos(theta), -math.sin(theta)], [math.sin(theta), math.cos(theta)]]
    )
    rotated_corners = (rot_matrix @ corners.T).T
    rotated_corners[:, 0] += sq_x
    rotated_corners[:, 1] += sq_y

    poly = patches.Polygon(
        rotated_corners,
        closed=True,
        linewidth=2,
        edgecolor="blue",
        facecolor="none",
        label="Rotated Crop Area",
    )
    ax1.add_patch(poly)
    ax1.legend()

    crop_np = crop[0].permute(1, 2, 0).numpy()
    ax2.imshow(crop_np)
    ax2.set_title(f"224x224 Cropped Result\nRotated by {math.degrees(theta):.1f}°")

    plt.tight_layout()
    plt.savefig("test_augmentations.png")
    print(debug)


def project_3d_to_2d(pt_3d, extrinsics, intrinsics):
    pt_3d_h = torch.cat([pt_3d, torch.tensor([1.0])])
    pt_cam = extrinsics @ pt_3d_h
    x_p = pt_cam[0] / pt_cam[2]
    y_p = pt_cam[1] / pt_cam[2]
    u = intrinsics[0, 0] * x_p + intrinsics[0, 2]
    v = intrinsics[1, 1] * y_p + intrinsics[1, 2]
    return u.item(), v.item()


def run_projection_test():
    H, W = 384, 500
    out_size = 224

    extrinsics = torch.eye(4).unsqueeze(0)
    intrinsics = torch.eye(3).unsqueeze(0)

    intrinsics[:, 0, 0] = 1000.0
    intrinsics[:, 1, 1] = 1000.0
    intrinsics[:, 0, 2] = W / 2.0
    intrinsics[:, 1, 2] = H / 2.0

    pt_3d = torch.tensor([1.0, 0.5, 5.0])

    u_orig, v_orig = project_3d_to_2d(pt_3d, extrinsics[0], intrinsics[0])

    img = torch.zeros((1, 3, H, W))
    img[0, 0] = 0.2

    u_int, v_int = int(u_orig), int(v_orig)
    img[0, :, v_int - 15 : v_int + 15, u_int - 2 : u_int + 2] = 1.0
    img[0, :, v_int - 2 : v_int + 2, u_int - 15 : u_int + 15] = 1.0

    bbox = torch.tensor([[u_orig - 200, v_orig - 200, u_orig + 200, v_orig + 200]])

    with torch.no_grad():
        crop, _, new_intrinsics, new_exts = augment_camera_crops(
            img,
            intrinsics,
            extrinsics,
            bbox,
            spatial_maps_for_nn=[],
            out_size=out_size,
            max_angle_deg=45.0,
            swell_range=(1.0, 1.2),
            crop_scale_range=(0.5, 1.0),
        )

    u_new, v_new = project_3d_to_2d(pt_3d, new_exts[0], new_intrinsics[0])

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 6))

    ax1.imshow(img[0].permute(1, 2, 0).numpy())
    ax1.plot(u_orig, v_orig, "ro", markersize=8, label="3D Pt Projection")
    ax1.set_title(f"Original Projection\nu={u_orig:.1f}, v={v_orig:.1f}")
    ax1.legend()

    ax2.plot(u_new, v_new, "ro", markersize=8, label="New 3D Pt Projection")
    ax2.set_title(f"Cropped Projection\nu={u_new:.1f}, v={v_new:.1f}")
    ax2.legend()

    plt.tight_layout()
    plt.savefig("test_projection.png")


if __name__ == "__main__":
    visualize_crop()
    run_projection_test()
