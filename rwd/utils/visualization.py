import math
import io
from functools import partial
from typing import Optional

import matplotlib.axes
import matplotlib.figure
import matplotlib.pyplot as plt
import numpy as np
import torch
import torchvision
import trimesh
from einops import rearrange
from PIL import Image
from pytorch3d.loss import chamfer_distance
from scipy.spatial.transform import Rotation
from torch import Tensor

from rwd.dataset.data_types import BatchedExample
from rwd.model.rgb_decoder.common import RGBDecoderOutput
from rwd.model.scheduler import NoiseScheduler
from rwd.model.types import Gaussians, PerspectiveCameras
from rwd.utils.geometry import (
    compute_optimal_alignment,
    dehomogenize_chw,
    minmax_normalize,
)
from rwd.utils.misc import clean_figure
from rwd.utils.rays_opencv import cameras_to_rays_batch

cmap = plt.get_cmap("hsv")
np.set_printoptions(suppress=True, precision=3)


def denormalize_for_vis(img: Tensor):
    return img.detach().cpu().numpy()


def plot_to_image(figure: matplotlib.figure.Figure, dpi=100, compress=False):
    """Converts matplotlib fig to a png for logging with tf.summary.image."""
    figure.canvas.draw()
    image = np.frombuffer(figure.canvas.tostring_argb(), dtype="uint8")
    image = image.reshape(*reversed(figure.canvas.get_width_height()), 4)[..., 1:]

    if compress:
        buffer = io.BytesIO()
        Image.fromarray(image).convert("RGB").save(buffer, format="jpeg", quality=80)
        image = np.array(Image.open(buffer))
        buffer.seek(0)

    return image[..., :3]


def view_color_coded_images_from_tensor(
    images: torch.Tensor,
    depth=False,
    title: Optional[str] = None,
    ncols: int = 3,
    nrows: int = -1,
    compress=False,
    color: bool = True,
    borders: bool = False,
    img_cmap = None,
) -> np.ndarray:
    num_frames = images.shape[0]
    cmap = plt.get_cmap("hsv")
    if nrows == -1:
        nrows = math.ceil(num_frames / ncols)
    figsize = (ncols * 2, nrows * 2 + 0.5)
    fig, axs = plt.subplots(
        nrows, ncols, figsize=figsize, layout="constrained", squeeze=False
    )
    axs = axs.flatten()
    for i in range(nrows * ncols):
        if i < num_frames:
            if images[i].shape[0] == 3:
                image = images[i].permute(1, 2, 0)
            else:
                image = images[i].unsqueeze(-1)

            if depth:
                # image = image.repeat((1, 1, 3)) / torch.max(image)
                image = image.clamp(0) / torch.max(image)

            image = image.detach().cpu()

            axs[i].imshow(image.clip(0.0, 1.0), cmap=img_cmap)
            if color:
                for s in ["bottom", "top", "left", "right"]:
                    axs[i].spines[s].set_color(cmap(i / (num_frames)))
                    axs[i].spines[s].set_linewidth(5)
            else:
                for s in ["bottom", "top", "left", "right"]:
                    axs[i].spines[s].set_color(cmap(i / (num_frames)))
                    axs[i].spines[s].set_linewidth(0)
            axs[i].set_xticks([])
            axs[i].set_yticks([])
        else:
            axs[i].axis("off")
    if borders:
        fig.patch.set_linewidth(3)
        fig.patch.set_edgecolor("k")
    if title is not None:
        fig.suptitle(title)
    plot = plot_to_image(fig, compress=compress)
    clean_figure(fig)
    del fig
    return plot


def color_and_filter_points(points, images, mask, num_show, resolution):
    # Resize images
    resize = torchvision.transforms.Resize(resolution, antialias=True)
    images = resize(images) * 0.5 + 0.5

    # Reshape points and calculate mask
    points = points.reshape(num_show * resolution * resolution, 3)
    mask = mask.reshape(num_show * resolution * resolution)
    depth_mask = torch.argwhere(mask > 0.5)[:, 0]
    points = points[depth_mask]

    # Mask and reshape colors
    colors = images.permute(0, 2, 3, 1).reshape(num_show * resolution * resolution, 3)
    colors = colors[depth_mask]

    return points, colors


def filter_and_align_point_clouds(
    num_frames,
    gt_points,
    pred_points,
    gt_masks,
    pred_masks,
    images,
    metrics=False,
    num_patches_x=16,
):
    # Filter and color points
    gt_points, gt_colors = color_and_filter_points(
        gt_points, images, gt_masks, num_show=num_frames, resolution=num_patches_x
    )
    pred_points, pred_colors = color_and_filter_points(
        pred_points, images, pred_masks, num_show=num_frames, resolution=num_patches_x
    )

    pred_points, _, _, _ = compute_optimal_alignment(
        gt_points.float(), pred_points.float()
    )

    # Scale PCL so that furthest point from centroid is distance 1
    centroid = torch.mean(gt_points, dim=0)
    dists = torch.norm(gt_points - centroid.unsqueeze(0), dim=-1)
    scale = torch.mean(dists)
    gt_points_scaled = (gt_points - centroid) / scale
    pred_points_scaled = (pred_points - centroid) / scale

    if metrics:
        cd, _ = chamfer_distance(
            pred_points_scaled.unsqueeze(0), gt_points_scaled.unsqueeze(0)
        )
        cd = cd.item()
        mse = torch.mean(
            torch.norm(pred_points_scaled - gt_points_scaled, dim=-1), dim=-1
        ).item()
    else:
        mse, cd = None, None

    return (
        gt_points,
        pred_points,
        gt_colors,
        pred_colors,
        [mse, cd, None],
    )


def add_scene_cam(
    scene, c2w, edge_color, image=None, focal=None, imsize=None, screen_width=0.03
):
    OPENGL = np.array([[1, 0, 0, 0], [0, -1, 0, 0], [0, 0, -1, 0], [0, 0, 0, 1]])

    if image is not None:
        H, W, THREE = image.shape
        assert THREE == 3
        if image.dtype != np.uint8:
            image = np.uint8(255 * image)
    elif imsize is not None:
        W, H = imsize
    elif focal is not None:
        H = W = focal / 1.1
    else:
        H = W = 1

    if focal is None:
        focal = min(H, W) * 1.1  # default value
    elif isinstance(focal, np.ndarray):
        focal = focal[0]

    # create fake camera
    height = focal * screen_width / H
    width = screen_width * 0.5**0.5
    rot45 = np.eye(4)
    rot45[:3, :3] = Rotation.from_euler("z", np.deg2rad(45)).as_matrix()
    rot45[2, 3] = -height  # set the tip of the cone = optical center
    aspect_ratio = np.eye(4)
    aspect_ratio[0, 0] = W / H
    transform = c2w @ OPENGL @ aspect_ratio @ rot45
    cam = trimesh.creation.cone(width, height, sections=4)

    # this is the camera mesh
    rot2 = np.eye(4)
    rot2[:3, :3] = Rotation.from_euler("z", np.deg2rad(4)).as_matrix()
    vertices = cam.vertices
    vertices_offset = 0.9 * cam.vertices
    vertices = np.r_[vertices, vertices_offset, geotrf(rot2, cam.vertices)]
    vertices = geotrf(transform, vertices)
    faces = []
    for face in cam.faces:
        if 0 in face:
            continue
        a, b, c = face
        a2, b2, c2 = face + len(cam.vertices)

        # add 3 pseudo-edges
        faces.append((a, b, b2))
        faces.append((a, a2, c))
        faces.append((c2, b, c))

        faces.append((a, b2, a2))
        faces.append((a2, c, c2))
        faces.append((c2, b2, b))

    # no culling
    faces += [(c, b, a) for a, b, c in faces]

    for i, face in enumerate(cam.faces):
        if 0 in face:
            continue

        if i == 1 or i == 5:
            a, b, c = face
            faces.append((a, b, c))

    cam = trimesh.Trimesh(vertices=vertices, faces=faces)
    cam.visual.face_colors[:, :3] = edge_color

    scene.add_geometry(cam)


def geotrf(Trf, pts, ncol=None, norm=False):
    """Apply a geometric transformation to a list of 3-D points.

    H: 3x3 or 4x4 projection matrix (typically a Homography)
    p: numpy/torch/tuple of coordinates. Shape must be (...,2) or (...,3)

    ncol: int. number of columns of the result (2 or 3)
    norm: float. if != 0, the resut is projected on the z=norm plane.

    Returns an array of projected 2d points.
    """
    assert Trf.ndim >= 2
    if isinstance(Trf, np.ndarray):
        pts = np.asarray(pts)
    elif isinstance(Trf, torch.Tensor):
        pts = torch.as_tensor(pts, dtype=Trf.dtype)

    # adapt shape if necessary
    output_reshape = pts.shape[:-1]
    ncol = ncol or pts.shape[-1]

    # optimized code
    if (
        isinstance(Trf, torch.Tensor)
        and isinstance(pts, torch.Tensor)
        and Trf.ndim == 3
        and pts.ndim == 4
    ):
        d = pts.shape[3]
        if Trf.shape[-1] == d:
            pts = torch.einsum("bij, bhwj -> bhwi", Trf, pts)
        elif Trf.shape[-1] == d + 1:
            pts = (
                torch.einsum("bij, bhwj -> bhwi", Trf[:, :d, :d], pts)
                + Trf[:, None, None, :d, d]
            )
        else:
            raise ValueError(f"bad shape, not ending with 3 or 4, for {pts.shape=}")
    else:
        if Trf.ndim >= 3:
            n = Trf.ndim - 2
            assert Trf.shape[:n] == pts.shape[:n], "batch size does not match"
            Trf = Trf.reshape(-1, Trf.shape[-2], Trf.shape[-1])

            if pts.ndim > Trf.ndim:
                # Trf == (B,d,d) & pts == (B,H,W,d) --> (B, H*W, d)
                pts = pts.reshape(Trf.shape[0], -1, pts.shape[-1])
            elif pts.ndim == 2:
                # Trf == (B,d,d) & pts == (B,d) --> (B, 1, d)
                pts = pts[:, None, :]

        if pts.shape[-1] + 1 == Trf.shape[-1]:
            Trf = Trf.swapaxes(-1, -2)  # transpose Trf
            pts = pts @ Trf[..., :-1, :] + Trf[..., -1:, :]
        elif pts.shape[-1] == Trf.shape[-1]:
            Trf = Trf.swapaxes(-1, -2)  # transpose Trf
            pts = pts @ Trf
        else:
            pts = Trf @ pts.T
            if pts.ndim >= 2:
                pts = pts.swapaxes(-1, -2)

    if norm:
        pts = pts / pts[..., -1:]  # DONT DO /= BECAUSE OF WEIRD PYTORCH BUG
        if norm != 1:
            pts *= norm

    res = pts[..., :ncol].reshape(*output_reshape, ncol)
    return res


def plot_schedule(scheduler: NoiseScheduler, return_image=False):
    fig = plt.figure(figsize=(6, 4), dpi=100)
    alpha_bars = scheduler.alphas_cumprod.cpu().numpy()
    plt.plot(np.sqrt(alpha_bars))
    plt.grid()
    if scheduler.schedule_type == "linear":
        plt.title(
            f"Linear (T={scheduler.max_timesteps}, S={scheduler.beta_start}, E={scheduler.beta_end})"
        )
    elif scheduler.schedule_type == "cosine":
        plt.title(f"Cosine (T={scheduler.max_timesteps}, P={scheduler.cos_power})")
    else:
        raise NotImplementedError(f"Havent impled vis for {scheduler.schedule_type=}")
    if return_image:
        image = plot_to_image(fig)
        clean_figure(fig)
        return image


def plot_snr(scheduler: NoiseScheduler, return_image=False):
    fig = plt.figure(figsize=(6, 4), dpi=100)
    alpha_bars = scheduler.snr.cpu().numpy()
    plt.plot(np.sqrt(alpha_bars))
    plt.grid()
    if scheduler.schedule_type == "linear":
        plt.title(
            f"Linear (T={scheduler.max_timesteps}, S={scheduler.beta_start}, E={scheduler.beta_end})"
        )
    elif scheduler.schedule_type == "cosine":
        scheduler.type == "cosine"
        plt.title(f"Cosine (T={scheduler.max_timesteps}, P={scheduler.cos_power})")
    else:
        raise NotImplementedError(f"Havent impled vis for {scheduler.schedule_type=}")
    if return_image:
        image = plot_to_image(fig)
        clean_figure(fig)
        return image


@torch.no_grad()
def visualize_batch_io(
    batch: BatchedExample,
    predicted_rays: torch.Tensor,
    rgb_decoder_output: RGBDecoderOutput,
    t: torch.Tensor,
    noisy_rays: torch.Tensor,
    novel_view_renders: torch.Tensor,
    gaussians: Optional[Gaussians] = None,
    use_homogeneous: bool = True,
    idx: int = 0,
    rgb_ray_renders: Optional[torch.Tensor] = None,
    sc_ray_renders: Optional[torch.Tensor] = None,
    warped_colors: Optional[torch.Tensor] = None,
):
    images_gt = batch["context"]["image"][idx]
    V, *_ = images_gt.shape

    create_figure = partial(view_color_coded_images_from_tensor, ncols=V, nrows=1)

    images_gt = create_figure(
        images_gt,
        title="GT images",
    )

    images_rendered = create_figure(
        rgb_decoder_output.color[idx],
        title="Renders",
    )

    t = t[idx].item()

    def dehomo_and_split(x: torch.Tensor):
        if use_homogeneous:
            return dehomogenize_chw(x[:, :4]), dehomogenize_chw(x[:, 4:])
        return x[:, :3], x[:, 3:]

    def pm1_to_01(x: torch.Tensor):
        return minmax_normalize(x, min=-1.0, max=1.0)

    normalize = torch.nn.functional.normalize

    r1_gt, endpoints_gt = dehomo_and_split(batch["context"]["structure_rays"][idx])
    V, _, H, W = r1_gt.shape
    r1_gt, r2_gt = dehomo_and_split(batch["context"]["camera_rays"][idx])
    r1_gt = create_figure(
        pm1_to_01(r1_gt),
        title="GT r1",
    )
    endpoints_gt = create_figure(pm1_to_01(endpoints_gt), title="GT ray endpoints")
    r2_gt = create_figure(pm1_to_01(normalize(r2_gt, dim=-3)), title="GT ray r2")

    origins_noisy, r2_noisy = dehomo_and_split(noisy_rays[idx])
    origins_noisy = create_figure(
        pm1_to_01(origins_noisy),
        title=f"1 at {t=}",
    )
    r2_noisy = create_figure(
        pm1_to_01(normalize(r2_noisy, dim=-3)), title=f"noisy r2 at {t=}"
    )

    origins_denoised, r2_denoised = dehomo_and_split(predicted_rays[idx])
    origins_denoised = create_figure(
        pm1_to_01(origins_denoised),
        title="predicted r1",
    )
    r2_denoised = create_figure(
        pm1_to_01(normalize(r2_denoised, dim=-3)), title="predicted r2"
    )

    novel_images_gt = create_figure(
        batch["novel"]["image"][idx],
        title="Novel images",
    )

    novel_images_rendered = create_figure(
        novel_view_renders[idx],
        title="Novel renders",
    )

    rgb_images = [
        images_gt,
        images_rendered,
        novel_images_gt,
        novel_images_rendered,
    ]

    if rgb_decoder_output.depth is not None:
        rgb_images.append(
            create_figure(
                rgb_decoder_output.depth[idx],
                title="Depths",
                depth=True,
            )
        )

    ray_images = [
        r1_gt,
        origins_noisy,
        origins_denoised,
        r2_gt,
        r2_noisy,
        r2_denoised,
        endpoints_gt,
    ]

    if gaussians is not None:
        VHW, D = gaussians.means.shape[1:]
        H = W = int((VHW / V) ** 0.5)
        means = rearrange(gaussians.means[idx], "(V H W) D -> V D H W", V=V, H=H, W=W)
        ray_images.append(create_figure(pm1_to_01(means), title="Gaussians means"))

        scales = rearrange(gaussians.scales[idx], "(V H W) D -> V D H W", H=H, W=W)
        ray_images.append(
            create_figure(
                pm1_to_01(scales.add(1.0).log2() * 0.5),
                title="scales",
            )
        )

        opacities = rearrange(
            gaussians.opacities[idx], "(V H W) D -> V D H W", V=V, H=H, W=W
        )
        ray_images.append(
            create_figure(
                opacities[:, 0],
                title="opacities",
                depth=True,
            )
        )

    if sc_ray_renders is not None:
        rgb_images.append(
            create_figure(
                sc_ray_renders[idx],
                title="SG renders",
            )
        )

    if rgb_ray_renders is not None:
        rgb_images.append(
            create_figure(
                rgb_ray_renders[idx],
                title="ray renders",
            )
        )

    if warped_colors is not None:
        rgb_images.append(
            create_figure(
                warped_colors[idx],
                title="warped renders",
            )
        )

    return np.vstack([*rgb_images, *ray_images])


@torch.no_grad()
def plot_histogram(x: torch.Tensor, bins=64, min=None, max=None):
    x_np = x.flatten().detach().cpu().numpy()
    fig, ax = plt.subplots()
    range = None
    if not (min is None and max is None):
        range = (min, max)
    ax.hist(x_np, bins=bins, range=range)
    plot = plot_to_image(fig)
    clean_figure(fig)
    return plot


@torch.no_grad()
def plot_scene_2d(
    cameras: PerspectiveCameras,
    ax: Optional[matplotlib.axes.Axes] = None,
    cmap_name: str = "tab10",
    pred_cameras: Optional[PerspectiveCameras] = None,
    aligned_points: Optional[np.ndarray] = None,
    ray_length: float = 0.3,
):

    fig = None
    if ax is None:
        fig, ax = plt.subplots()
    cmap = plt.get_cmap(cmap_name)

    rays = (
        cameras_to_rays_batch(cameras.scale_to_size(1, 1), 1, 1, None, "segment")
        .to_point_direction()
        .to_spatial()
    )
    rays = rays.detach().cpu().numpy()
    rays = rays[..., 0, 0]
    for i, (x1, _, z1, x2, _, z2) in enumerate(rays):
        c = cmap(i % cmap.N)
        # camera centers
        ax.scatter(x1, z1, color=c)
        # camera arrow
        ax.plot([x1, x1 + ray_length * x2], [z1, z1 + ray_length * z2], color=c)
        # camera index
        ax.text(
            x1 + x2 * ray_length / 2,
            z1 + z2 * ray_length / 2,
            str(i),
            color=c,
            ha="center",
            va="center",
        )

    if pred_cameras is not None:
        rays = (
            cameras_to_rays_batch(
                pred_cameras.scale_to_size(1, 1), 1, 1, None, "segment"
            )
            .to_point_direction()
            .to_spatial()
        )
        rays = rays.detach().cpu().numpy()
        rays = rays[..., 0, 0]
        for i, (x1, _, z1, x2, _, z2) in enumerate(rays):
            c = cmap(i % cmap.N)
            # camera centers
            ax.scatter(x1, z1, color=c)
            # camera arrow
            ax.plot(
                [x1, x1 + ray_length * x2],
                [z1, z1 + ray_length * z2],
                color=c,
                linestyle="--",
            )
            # camera index
            ax.text(
                x1 + ray_length * x2 / 2,
                z1 + ray_length * z2 / 2,
                str(i),
                color=c,
                ha="center",
                va="center",
            )

    if aligned_points is not None:
        for i, (x1, _, z1) in enumerate(aligned_points):
            c = cmap(i % cmap.N)
            # camera centers
            ax.scatter(x1, z1, color=c, marker="x")

    # mark the origin
    ax.scatter([0], [0])

    ax.set_aspect("equal", adjustable="datalim")
    ax.autoscale()

    plot = plot_to_image(fig)
    clean_figure(fig)
    return plot
