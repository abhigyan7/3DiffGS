import os
import numpy as np


import sys

sys.path.append(".")

from functools import partial
from pathlib import Path
from typing import Optional
from PIL import Image
from rwd.model.rgb_decoder.rgb_decoder_pose import (
    RGBDecoderPose, RGBDecoderPoseCfg
)
from rwd.model.rgb_decoder.common import RGBDecoderOutput

import rerun as rr
import rerun.blueprint as rrb
import torch
import tyro
from einops import rearrange
from lightning.pytorch import seed_everything

from rwd.dataset.augmentations import AugmentationCfg
from rwd.dataset.data_types import BatchedExample, collate_examples
from rwd.dataset.dataset_co3d import (
    TRAINING_CATEGORIES,
    DatasetCO3D,
    DatasetCO3DCfg,
)
from rwd.dataset.shims import augment_example_crop, inflate_image
from rwd.dataset.view_sampler.view_sampler_co3d_eval import (
    ViewSamplerCO3DEval,
    ViewSamplerCO3DEvalCfg,
)
from rwd.eval.pose_metrics import compute_optimal_alignment
from rwd.model.baselines import (
    BaselineDiffusionSfM,
    BaselineOutput,
    BaselineRayDiffusion,
    BaselineRWD,
    BaselineVGGT,
    BaselineAnySplat,
)
from rwd.model.types import PerspectiveCameras, calculate_pose_errors
from rwd.utils.metrics import calculate_chamfer_distance
from rwd.utils.misc import chain, recursive_to
from rwd.utils.rays_opencv import (
    cameras_unproject_points,
)
from rwd.utils.rerun_visualization import log_cameras
from rwd.utils.visualization import view_color_coded_images_from_tensor

from gsplat.rendering import rasterization
from nerfview import CameraState, RenderTabState, apply_float_colormap
from gsplat_viewer import GsplatViewer, GsplatRenderTabState
import viser
import time
from math import sqrt

seed_everything(7)

device = "cuda"
torch.set_printoptions(sci_mode=False)

eval_on_seen = True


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
    # 1. Extract the R submatrix
    R = Rt[..., :3, :3]
    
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
    
    return Rt_out


def align_predicted_to_gt(
    pred_cams: PerspectiveCameras,
    gt_cams: PerspectiveCameras,
    points_pred: Optional[torch.Tensor],
):
    # --- 1. Flatten inputs to (N, 3) to fix batch dimension issues ---
    C_pred = pred_cams.get_camera_position().view(-1, 3)
    C_gt = gt_cams.get_camera_position().view(-1, 3)

    N =  C_gt.shape[0]

    Z_pred = pred_cams.get_camera_rotation()[..., :, 2].view(-1, 3)
    Z_gt = gt_cams.get_camera_rotation()[..., :, 2].view(-1, 3)

    # --- 2. Calculate approximate scale from centers ONLY ---
    # This prevents the Z-vectors from corrupting the scale estimation
    var_pred = torch.sum((C_pred - C_pred.mean(0)) ** 2)
    var_gt = torch.sum((C_gt - C_gt.mean(0)) ** 2)
    # clamp to avoid division by zero just in case
    approx_scale = torch.sqrt(var_gt / torch.clamp(var_pred, min=1e-8))

    # --- 3. Create Look-at points with relative scaling ---
    # Divide Z_pred by approx_scale so that when Umeyama applies the final
    # scale, the Z vector restores to exactly length 1.
    L_pred = C_pred + (Z_pred / approx_scale)
    L_gt = C_gt + Z_gt

    if N == 2:
        # --- 4. Build A and B (strictly 2N x 3) ---
        A = torch.cat([C_gt, L_gt], dim=0)
        B = torch.cat([C_pred, L_pred], dim=0)
    else:
        A = C_gt
        B = C_pred

    _, scale, R_um, t_um = compute_optimal_alignment(A, B)

    # --- 5. Apply Transform to Point Cloud ---
    points_aligned = None
    if points_pred is not None:
        points_aligned = scale * (points_pred @ R_um) + t_um

    # --- 6. Update Camera Extrinsics mathematically ---
    # We flatten R_pred so torch.matmul works cleanly with the 3x3 R_um
    original_R_shape = pred_cams.extrinsics[..., :3, :3].shape
    R_pred_flat = pred_cams.extrinsics[..., :3, :3].reshape(-1, 3, 3)

    R_new_flat = torch.matmul(R_pred_flat, R_um)
    C_new_flat = scale * (C_pred @ R_um) + t_um

    T_new_flat = -torch.bmm(R_new_flat, C_new_flat.unsqueeze(-1)).squeeze(-1)

    # --- 7. Reconstruct into original shape ---
    extrinsics_new = pred_cams.extrinsics.clone()
    extrinsics_new[..., :3, :3] = R_new_flat.view(original_R_shape)
    # T needs to map back to whatever shape the translation vector was
    T_shape = extrinsics_new[..., :3, 3].shape
    extrinsics_new[..., :3, 3] = T_new_flat.view(T_shape)

    new_cams = pred_cams.clone()
    new_cams.extrinsics = extrinsics_new

    return new_cams, points_aligned, (scale, R_um, t_um)


@tyro.cli
@torch.no_grad()
def main(
    views: int,
    scene: str,
    order: int = 0,
    load_depth: bool = False,
    vggt: bool = False,
    rd: bool = False,
    dsfm: bool = False,
    rwd: bool = False,
    rwd_dir: Path | None = None,
    rwd_ckpt_path: Path | None = None,
    raydiffusion_dir: Path | None = None,
    diffusionsfm_dir: Path | None = None,
    anysplat: bool = False,
    amp: str = "bf16",
    raw: bool = False,
    img_plane_dist: float = 1.5,
    line_width: float = -2,
    color_img_grid: bool = False,
    ncols: int = 3,
    run_viser: bool = False,
):
    category, _ = scene.split("/")
    eval_on_seen = category in TRAINING_CATEGORIES

    amp_dtype = torch.bfloat16 if amp == "bf16" else torch.float16

    root = os.environ["CO3D_DIR"]
    annotation_root = os.environ["CO3D_ANNOTATION_DIR"]

    baseline_constructors = {}
    colors = {}
    if vggt:
        baseline_constructors["vggt"] = partial(BaselineVGGT, None, device)
        colors["vggt"] = [255, 0, 0]
        colors["vggt"] = [255, 127, 13]
    if rd:
        baseline_constructors["raydiffusion"] = partial(
            BaselineRayDiffusion, raydiffusion_dir, device
        )
        colors["raydiffusion"] = [0, 255, 0]
        colors["raydiffusion"] = [44, 160, 44]
    if dsfm:
        baseline_constructors["diffusionsfm"] = partial(
            BaselineDiffusionSfM, diffusionsfm_dir, device
        )
        colors["diffusionsfm"] = [0, 0, 255]
        colors["diffusionsfm"] = [214, 38, 39]
    if rwd:
        baseline_constructors["rwd"] = partial(
            BaselineRWD,
            rwd_dir,
            device,
            rwd_ckpt_path,
        )
        colors["rwd"] = [255, 0, 255]
    if anysplat:
        baseline_constructors["anysplat"] = partial(
            BaselineAnySplat,
            None,
            device,
        )
        colors["anysplat"] = [32, 00, 200]
        colors["anysplat"] = [148, 103, 189]

    dataset_cfg = DatasetCO3DCfg(
        name="co3d",
        root=root,
        annotation_root=annotation_root,
        category=[category],
        load_object_masks=load_depth,
        load_depths=load_depth,
        mask_holes=False,
        center_crop=True,
        image_size=(
            224,
            224,
        ),
        depth_size=(
            224,
            224,
        ),
        background_color=[0, 0, 0],
        overfit_to_scene=scene,
        verbose=True,
        view_sampler=None,
        eval_view_sampler=None,
        test_root=None,
        test_annotation_root=None,
        use_lmdb_cache=False,
        use_annotation_cache=False,
    )

    view_sampler = ViewSamplerCO3DEval(
        ViewSamplerCO3DEvalCfg(
            "co3d_eval", [order], [views], Path("data/co3d_order_paths")
        ),
        "test",
        False,
        None,
    )

    trainset = DatasetCO3D(dataset_cfg, "test", view_sampler)

    dataloader = torch.utils.data.DataLoader(
        trainset,
        1,
        num_workers=1,
        collate_fn=lambda x: x,
    )

    augment_shim_test = partial(
        augment_example_crop,
        out_size=224,
        augmentation_cfg=AugmentationCfg.null(),
        step_tracker=None,
    )

    shim = chain(
        inflate_image,
        augment_shim_test,
        collate_examples,
    )

    batch = next(iter(dataloader))
    batch: BatchedExample = shim(batch)
    batch = recursive_to(batch, device)
    scene_scale = batch["scene_scale"][0]

    extent = batch["scene_extent"][0]

    images = batch["context"]["image"]#[:, [0, 2,3]]
    gt_cams = batch["context"]["cameras"]#[:, [0, 2,3]]
    batch["context"]["image"] = batch["context"]["image"]#[:, [0, 2,3]]
    batch["context"]["cameras"] = batch["context"]["cameras"]#[:, [0, 2,3]]
    _, V, _, H, W = images.shape

    print("---------------------------")

    rr.init(f"{scene.replace('/', '-')}_v{views}_o{order}")
    rr.log("/", rr.ViewCoordinates.RIGHT_HAND_Y_DOWN, static=True)

    # Create a Spatial3D view to display the points.
    blueprint = rrb.Blueprint(
        rrb.Spatial3DView(
            origin="/",
            name="3D Scene",

            background=[255, 255, 255],
            # Configure the eye controls.
            # eye_controls=rrb.EyeControls3D(
            #     position=(0.0, 0.0, 2.0),
            #     look_target=(0.0, 2.0, 0.0),
            #     eye_up=(-1.0, 0.0, 0.0),
            #     spin_speed=0.2,
            #     kind=rrb.Eye3DKind.FirstPerson,
            #     speed=20.0,
            # ),
            # Configure the line grid.
            line_grid=rrb.LineGrid3D(
                visible=False,  # The grid is enabled by default, but you can hide it with this property.
                spacing=0.1,  # Makes the grid more fine-grained.
                # By default, the plane is inferred from view coordinates setup, but you can set arbitrary planes.
                plane=rr.components.Plane3D.XY.with_distance(-5.0),
                stroke_width=2.0,  # Makes the grid lines twice as thick as usual.
                color=[255, 255, 255, 128],  # Colors the grid a half-transparent white.
            ),
        ),
        collapse_panels=True,
    )

    rr.send_blueprint(blueprint)

    file_name =  f"{scene.replace('/', '-')}_v{views}_o{order}_{'__'.join(sorted(baseline_constructors.keys()))}"
    gt_img_grid = view_color_coded_images_from_tensor(
        images[0],
        color=color_img_grid,
        ncols=ncols,
    )
    Image.fromarray(gt_img_grid).convert("RGB").save(f"grid_{file_name}.png")
    Image.fromarray(gt_img_grid).convert("RGB").save(f"grid.png")

    if load_depth:
        gt_depth = batch["context"]["depth"].to(device)
        gt_depth_grid = view_color_coded_images_from_tensor(
            gt_depth[0].clamp_min(10),
            color=color_img_grid,
            ncols=ncols,
            depth=True,
        )
        Image.fromarray(gt_depth_grid).convert("RGB").save(f"grid_depth_{file_name}.png")

    for baseline_name, baseline_constructor in baseline_constructors.items():
        baseline = baseline_constructor()
        with torch.autocast("cuda", dtype=amp_dtype, enabled=False):
            baseline_output: BaselineOutput = baseline.forward(batch)

        rotation_error, translation_error, *_ = calculate_pose_errors(
            gt_cams, baseline_output.cameras, scene_scale, extent
        )
        print("---------------------------")
        print(baseline_name)
        total_params = sum(p.numel() for p in baseline.model.parameters() if p.requires_grad)
        print(f'{total_params=}')

        print(f"R:{np.mean(rotation_error).item()}, t:{np.mean(translation_error).item()}")
        print(f"R:{rotation_error}")

        cd = None
        cd_obj = None
        gt_points = None
        if load_depth and (baseline_output.points is not None):
            gt_depth = batch["context"]["depth"].to(device)
            gt_points = cameras_unproject_points(gt_cams, H, W, gt_depth)
            pred_points = baseline_output.points.reshape((-1, 3))
            gt_points_flat = gt_points.reshape((-1, 3))
            gt_depth_mask = gt_depth = batch["context"]["depth_masks"]
            gt_depth_mask_flat = gt_depth_mask.reshape((-1, 1)).to(device)
            cd = calculate_chamfer_distance(
                V,
                gt_points_flat,
                pred_points,
                gt_depth_mask_flat,
                gt_depth_mask_flat,
                H,
            )

            object_masks = batch["context"]["object_masks"].to(device).reshape((-1, 1))
            cd_obj = calculate_chamfer_distance(
                V,
                gt_points_flat,
                pred_points,
                gt_depth_mask_flat * object_masks,
                gt_depth_mask_flat * object_masks,
                H,
            )
            print(f"cd:{cd}, cd_obj:{cd_obj}")

        aligned_cams, aligned_points, (scale, R_um, t_um) = align_predicted_to_gt(
            baseline_output.cameras, gt_cams, baseline_output.points
        )
        aligned_cams.intrinsics = gt_cams.intrinsics.clone()
        # aligned_cams.extrinsics[..., :3, :3] = gt_cams.extrinsics[..., :3, :3]

        means_aligned = None
        if baseline_output.gaussians is not None:
            def c_to_sh(c: int):
                return int(sqrt(c)) - 1
            pose_renderer = RGBDecoderPose(RGBDecoderPoseCfg(background_color=[0, 0, 0], sh_degree=c_to_sh(baseline_output.gaussians.harmonics.shape[-2])))
            means_aligned = scale * (baseline_output.gaussians.means @ R_um) + t_um
            rendered: RGBDecoderOutput = pose_renderer(
                baseline_output.gaussians,
                baseline_output.cameras,
                depth_mode="depth",
            )
            rendered_grid = view_color_coded_images_from_tensor(
                rendered.color[0],
                color=color_img_grid,
                ncols=ncols,
            )
            Image.fromarray(rendered_grid).convert("RGB").save(f"render_{baseline_name}_{file_name}.png")
            Image.fromarray(rendered_grid).convert("RGB").save(f"render_{baseline_name}.png")

            # rendered_grid_staggered = view_color_coded_images_from_tensor(
            #     rendered.color[0, ..., 10:, :-20],
            #     color=color_img_grid,
            #     ncols=ncols,
            # )
            # Image.fromarray(rendered_grid_staggered).convert("RGB").save(f"render_staggered_{baseline_name}.png")

            depth_grid = view_color_coded_images_from_tensor(
                rendered.depth[0],
                color=color_img_grid,
                depth=True,
                ncols=ncols,
                img_cmap='turbo'
            )
            Image.fromarray(depth_grid).convert("RGB").save(f"depth_{baseline_name}_{file_name}.png")
            Image.fromarray(depth_grid).convert("RGB").save(f"depth_{baseline_name}.png")

            error = (rendered.color[0] - images[0]).norm(dim=-3)
            psnr = error.mean().log10() * -20.0
            error_grid = view_color_coded_images_from_tensor(
                error,
                color=color_img_grid,
                depth=False,
                ncols=ncols,
                img_cmap='turbo',
            )
            Image.fromarray(error_grid).convert("RGB").save(f"error_{baseline_name}_{file_name}.png")
            Image.fromarray(error_grid).convert("RGB").save(f"error_{baseline_name}.png")
            print(f"{psnr=}")

        img_hwc = rearrange(images, "... C H W -> ... H W C")
        log_cameras(
            aligned_cams[0],
            f"/cams/{baseline_name}",
            # images=img_hwc[0].cpu(),
            images=None,
            color=colors[baseline_name],
            img_plane_dist=img_plane_dist,
            line_width=line_width,
        )
        if raw:
            log_cameras(
                baseline_output.cameras[0],
                f"/raw_pred_cams/{baseline_name}",
                # images=img_hwc[0].cpu(),
                images=None,
                color=colors[baseline_name],
                img_plane_dist=img_plane_dist,
                line_width=line_width,
            )
        for v in range(len(aligned_cams[0])):
            if aligned_points is not None:
                rr.log(
                    f"/points/{baseline_name}/{v}",
                    rr.Points3D(
                        aligned_points[0, v].cpu().reshape(-1, 3),
                        colors=img_hwc[0, v].cpu().reshape(-1, 3),
                    ),
                )
                if raw:
                    rr.log(
                        f"/raw_points/{baseline_name}/{v}",
                        rr.Points3D(
                            baseline_output.points[0, v].cpu().reshape(-1, 3),
                            colors=img_hwc[0, v].cpu().reshape(-1, 3),
                        ),
                    )

        # if baseline_output.gaussians is not None:
        #     rr.log(
        #         f"/means/{baseline_name}/{v}",
        #         rr.Points3D(
        #             means_aligned[0].cpu().reshape(-1, 3),
        #             # colors=img_hwc[0, v].cpu().reshape(-1, 3),
        #         ),
        #     )
        print("---------------------------")

    log_cameras(
        gt_cams[0],
        "/cams/gt",
        # images=img_hwc[0].cpu(),
        images=None,
        color=[0, 0, 0],
        img_plane_dist=img_plane_dist,
        line_width=line_width,
    )
    if gt_points is not None:
        for v in range(len(aligned_cams[0])):
            rr.log(
                f"points/gt/{v}",
                rr.Points3D(
                    gt_points[0, v]
                    .reshape(-1, 3)[gt_depth_mask[0, v].reshape(-1) > 0]
                    .cpu(),
                    colors=img_hwc[0, v]
                    .reshape(-1, 3)[gt_depth_mask[0, v].reshape(-1) > 0]
                    .cpu(),
                ),
            )

    rr.save(
        f"{file_name}.rrd"
    )

    @torch.no_grad()
    def viewer_render_fn(camera_state: CameraState, render_tab_state: RenderTabState):
        assert isinstance(render_tab_state, GsplatRenderTabState)
        if render_tab_state.preview_render:
            width = render_tab_state.render_width
            height = render_tab_state.render_height
        else:
            width = render_tab_state.viewer_width
            height = render_tab_state.viewer_height
        c2w = camera_state.c2w
        K = camera_state.get_K((width, height))
        c2w = torch.from_numpy(c2w).float().to(device)
        K = torch.from_numpy(K).float().to(device)
        viewmat = c2w.inverse()

        RENDER_MODE_MAP = {
            "rgb": "RGB",
            "depth(accumulated)": "D",
            "depth(expected)": "ED",
            "alpha": "RGB",
        }

        render_colors, render_alphas, info = rasterization(
            baseline_output.gaussians[0].means,  # [N, 3]
            baseline_output.gaussians[0].quaternions,  # [N, 4]
            baseline_output.gaussians[0].scales,  # [N, 3]
            baseline_output.gaussians[0].opacities.squeeze(-1),  # [N]
            baseline_output.gaussians[0].harmonics,  # [N, S, 3]
            viewmat[None],  # [1, 4, 4]
            K[None],  # [1, 3, 3]
            width,
            height,
            sh_degree=(
                min(render_tab_state.max_sh_degree, c_to_sh(baseline_output.gaussians.harmonics.shape[-2]))
            ),
            near_plane=render_tab_state.near_plane,
            far_plane=render_tab_state.far_plane,
            radius_clip=render_tab_state.radius_clip,
            eps2d=render_tab_state.eps2d,
            backgrounds=torch.tensor([render_tab_state.backgrounds], device=device)
            / 255.0,
            render_mode=RENDER_MODE_MAP[render_tab_state.render_mode],
            rasterize_mode=render_tab_state.rasterize_mode,
            camera_model=render_tab_state.camera_model,
            packed=False,
            with_ut=False,
            with_eval3d=False,
        )
        render_tab_state.total_gs_count = len(baseline_output.gaussians.means[0])
        render_tab_state.rendered_gs_count = (info["radii"] > 0).all(-1).sum().item()

        if render_tab_state.render_mode == "rgb":
            # colors represented with sh are not guranteed to be in [0, 1]
            render_colors = render_colors[0, ..., 0:3].clamp(0, 1)
            renders = render_colors.cpu().numpy()
        elif render_tab_state.render_mode in ["depth(accumulated)", "depth(expected)"]:
            # normalize depth to [0, 1]
            depth = render_colors[0, ..., 0:1]
            if render_tab_state.normalize_nearfar:
                near_plane = render_tab_state.near_plane
                far_plane = render_tab_state.far_plane
            else:
                near_plane = depth.min()
                far_plane = depth.max()
            depth_norm = (depth - near_plane) / (far_plane - near_plane + 1e-10)
            depth_norm = torch.clip(depth_norm, 0, 1)
            if render_tab_state.inverse:
                depth_norm = 1 - depth_norm
            renders = (
                apply_float_colormap(depth_norm, render_tab_state.colormap)
                .cpu()
                .numpy()
            )
        elif render_tab_state.render_mode == "alpha":
            alpha = render_alphas[0, ..., 0:1]
            renders = (
                apply_float_colormap(alpha, render_tab_state.colormap).cpu().numpy()
            )
        return renders


    if run_viser:
        server = viser.ViserServer(verbose=False)
        _ = GsplatViewer(
            server=server,
            render_fn=viewer_render_fn,
            output_dir=Path('output/viser'),
            mode="rendering",
        )
        print("Viewer running... Ctrl+C to exit.")
        time.sleep(100000)
