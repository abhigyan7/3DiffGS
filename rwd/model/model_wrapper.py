from copy import deepcopy
import gc
import math
import os
import random
import time
from collections import deque
from contextlib import ExitStack
from dataclasses import dataclass
from functools import partial
from typing import Iterable, Optional, Protocol, runtime_checkable

import matplotlib.pyplot as plt
import matplotlib.text
import numpy as np
import objgraph
import pandas as pd
import rerun as rr
import torch
import torch.nn.functional as F
from einops import pack, rearrange, reduce, repeat
from jaxtyping import Float
from lightning.pytorch import LightningModule
from lightning.pytorch.loggers.wandb import WandbLogger
from lightning.pytorch.utilities import grad_norm, rank_zero_only
from lpips import LPIPS
from moviepy import ImageSequenceClip
from PIL import Image
from torch import Tensor, nn
from torchmetrics.functional import structural_similarity_index_measure as ssim
from torchvision.transforms.functional import gaussian_blur

import wandb
from rwd.dataset.augmentations import AugmentationCfg
from rwd.dataset.data_types import (
    BatchedExample,
    collate_examples,
    scale_examples,
    index_views,
    align_predicted_to_gt,
)
from rwd.dataset.shims import (
    RandomImageSubsampler,
    augment_example_crop,
    get_random_num_images,
    inflate_image,
    normalize_cameras_examples,
)
from rwd.eval.rgb_metrics import compute_lpips, compute_psnr, compute_ssim
from rwd.inference.inference_visualization import ReverseDiffusionVisualization
from rwd.loss import LossCfg, edge_aware_smoothness
from rwd.model.encoder import EncoderDiffusion, InferenceStepOutput
from rwd.model.encoder.encoder import EncoderOutput
from rwd.model.rgb_decoder.rgb_decoder_pose import (
    RGBDecoderPose,
    RGBDecoderPoseCfg,
)
from rwd.model.types import Gaussians, PerspectiveCameras, calculate_pose_errors
from rwd.utils.benchmarker import Benchmarker
from rwd.utils.colormaps import vis_depth_map
from rwd.utils.eval_table import TestResult, process_results
from rwd.utils.geometry import dehomogenize_chw  # noqa
from rwd.utils.local_logger import LocalLogger
from rwd.utils.metrics import calculate_chamfer_distance
from rwd.utils.misc import chain, format_duration, resize_images, should_calculate
from rwd.utils.nn_module_tools import convert_to_buffer
from rwd.utils.rays_opencv import (
    CoordinateSystem,
    Rays,
    ScaleFixMethod,
    cameras_project_points,
    cameras_unproject_points,
    rays_to_cameras,
)
from rwd.utils.rerun_visualization import insert_inference_data_into_rerun
from rwd.utils.step_tracker import StepTracker
from rwd.utils.trajectory import (
    generate_wobble,
    interpolate_extrinsics,
    interpolate_intrinsics,
)
from rwd.utils.visualization import (
    plot_histogram,
    plot_scene_2d,
    plot_schedule,
    plot_snr,
    view_color_coded_images_from_tensor,
    visualize_batch_io,
)


def map_t_ratio_to_blur_sigma(x, threshold=0.15, max_val=41):
    # for t < 15% of T, map to 1
    # for higher t, map linearly upto 51, rounded to nearest odd integer
    slope = (max_val - 1) / (1 - threshold)
    y = torch.where(
        x <= threshold,
        torch.ones_like(x),
        torch.round((torch.clamp(1 + (x - threshold) * slope, 1, max_val) - 1) / 2) * 2
        + 1,
    )
    return y


def blur_batch(batch: BatchedExample, sigmas: list[float]) -> BatchedExample:
    def blur_images(images: Float[Tensor, "B V ..."]) -> Float[Tensor, "B V ..."]:
        ret = []
        for b in range(images.shape[0]):
            views = images[b]
            if sigmas[b] > 0.3:
                kernel_size = int(math.ceil(sigmas[b] * 4.0)) | 1
                kernel_size = min(kernel_size, 223)
                ret.append(
                    gaussian_blur(views, kernel_size=kernel_size, sigma=sigmas[b])
                )
            else:
                ret.append(views)
        return torch.stack(ret)

    batch["context"]["image"] = blur_images(batch["context"]["image"])
    batch["novel"]["image"] = blur_images(batch["novel"]["image"])
    return batch


def reconstruct_matrix(flat, N):
    mat = np.zeros((N, N), dtype=flat.dtype)
    mask = ~np.eye(N, dtype=bool)
    mat[mask] = flat
    return mat


def print_matrix(mat):
    for row in mat:
        for elem in row:
            print(f"{elem:5.1f}", end=" ")
        print()


@dataclass
class OptimizerCfg:
    lr: float
    warm_up_steps: int
    backbone_lr_multiplier: float
    dit_lr_multiplier: float
    freeze_backbone: bool


@dataclass
class TestCfg:
    compute_scores: bool
    save_image: bool
    save_video: bool

    num_inference_steps: int
    stop_iteration: Optional[int]
    eta_0: float
    eta_1: float

    num_visualization_timesteps: int

    rerun_visualization_index: int

    self_conditioning: bool

    fit_camera_using_homography: bool

    compute_chamfer_distance: bool
    spacing_type: str
    use_cfg: bool
    cfg_weight: float
    ddpm: bool

    seed: int

    verbose_outputs: bool

    normalize_directions: bool
    normalize_moments: bool


@dataclass
class TrainCfg:
    print_log_every_n_steps: int
    first_view_dropout_prob: float

    low_res_loss: bool
    low_res_loss_until: int
    low_res_factor: float
    visualize_batch_io_every_n_steps: int
    num_visualize: int

    video_wobble_radius: float
    random_num_images: bool

    self_conditioning: bool
    self_conditioning_downsampling_ratio: int

    self_conditioning_recalc_fwd: bool

    ablate_gt_images: bool
    blur_with_snr: bool

    scale_fix_method: ScaleFixMethod
    coordinate_system: CoordinateSystem

    augment: bool
    augmentation_cfg: AugmentationCfg
    normalize_cameras: bool
    validation_random_num_images: bool


@runtime_checkable
class TrajectoryFn(Protocol):
    def __call__(
        self,
        t: Float[Tensor, " t"],
    ) -> PerspectiveCameras:
        pass


class ModelWrapper(LightningModule):
    logger: Optional[WandbLogger]
    encoder: EncoderDiffusion
    losses: nn.ModuleList
    optimizer_cfg: OptimizerCfg
    test_cfg: TestCfg
    train_cfg: TrainCfg
    loss_cfg: LossCfg
    step_tracker: Optional[StepTracker]
    pose_renderer_cfg: RGBDecoderPoseCfg

    def __init__(
        self,
        optimizer_cfg: OptimizerCfg,
        test_cfg: TestCfg,
        train_cfg: TrainCfg,
        encoder: EncoderDiffusion,
        loss_cfg: LossCfg,
        pose_renderer_cfg: RGBDecoderPoseCfg,
        step_tracker: StepTracker | None,
    ) -> None:
        super().__init__()
        self.optimizer_cfg = optimizer_cfg
        self.test_cfg = test_cfg
        self.train_cfg = train_cfg
        self.step_tracker = step_tracker

        self.encoder = encoder

        self.loss_cfg = loss_cfg
        self.strict_loading = False

        self.benchmarker = Benchmarker()

        augment_shim_train = partial(
            augment_example_crop,
            out_size=224,
            augmentation_cfg=self.train_cfg.augmentation_cfg
            if self.train_cfg.augment
            else AugmentationCfg.null(),
            step_tracker=self.step_tracker,
        )

        # this deterministically crops images to square
        augment_shim_non_train = partial(
            augment_example_crop,
            out_size=224,
            augmentation_cfg=AugmentationCfg.null(),
            step_tracker=self.step_tracker,
        )

        normalize_shim = partial(
            normalize_cameras_examples,
            scale_fix_method=self.train_cfg.scale_fix_method,
            coordinate_system=self.train_cfg.coordinate_system,
        )

        build_rays = self.encoder.data_shim
        collate_examples_no_autocast = torch.autocast(
            device_type="cuda", enabled=False
        )(collate_examples)

        self.training_data_shim = chain(
            get_random_num_images,
            inflate_image,
            augment_shim_train,
            normalize_shim,
            collate_examples_no_autocast,
            build_rays,
        )

        self.validation_data_shim = chain(
            inflate_image,
            augment_shim_non_train,
            normalize_shim,
            collate_examples_no_autocast,
            build_rays,
        )
        if self.train_cfg.validation_random_num_images:
            self.validation_random_subsample_prng = RandomImageSubsampler()
            self.validation_data_shim = chain(
                self.validation_random_subsample_prng.get_random_num_images,
                self.validation_data_shim,
            )

        # for pure eval, you don't need normalize or build rays
        # i use these for testing and visualizing stuff so they're on for now
        self.testing_data_shim = chain(
            inflate_image,
            augment_shim_non_train,
            normalize_shim,
            collate_examples_no_autocast,
            # build_rays,
        )

        # we'll use these to collect inference results throughout an eval epoch
        self.validation_step_metrics: list[TestResult] = []
        self.test_results: list[TestResult] = []

        self.pose_renderer = RGBDecoderPose(pose_renderer_cfg)

        # timekeeping, also to estimate how long we have until completion
        self.stopwatch = deque(maxlen=2000)
        self.start_time = None

        if self.loss_cfg.lpips.enable or self.loss_cfg.warp.enable:
            self.lpips = LPIPS(net="vgg")
            convert_to_buffer(self.lpips, persistent=False)

        # this is a hacky way to make predict_step emit rerun visualization
        # set this to true before calling trainer.predict() and that emits
        # a rerun visualization of the inference step
        self.rerun_visualization = False

        self.inference_generator: torch.Generator

    def setup(self, stage: str):
        # self.device is cpu at init, so we construct our generator here
        self.inference_generator = torch.Generator(device=self.device).manual_seed(0)

    def on_train_start(self):
        noise_schedule_image = plot_schedule(
            self.encoder.noise_scheduler, return_image=True
        )
        snr_image = plot_snr(self.encoder.noise_scheduler, return_image=True)

        self.logger.log_image(
            "scheduler/schedule",
            [noise_schedule_image],
            step=self.global_step,
            caption=["scheduler/schedule"],
        )

        self.logger.log_image(
            "scheduler/snr",
            [snr_image],
            step=self.global_step,
            caption=["scheduler/snr"],
        )

    def training_step(self, batch: BatchedExample, batch_idx: int):
        self.stopwatch.append(time.time())
        if batch is None:
            return None
        if self.start_time is None:
            self.start_time = time.time()
        try:
            batch: BatchedExample = self.training_data_shim(batch)
        except torch.linalg.LinAlgError:
            print(f"Found NaN: {batch['scene']=} {batch['category']=}")
            # ignore this batch
            return None

        images = batch["context"]["image"]

        B, V, *_ = images.shape

        t_cpu: Tensor = torch.randint(
            low=0,
            high=self.encoder.noise_scheduler.max_timesteps,
            size=(B,),
            device="cpu",
        )
        t = t_cpu.to(self.device)
        t_T_ratio = t_cpu / self.encoder.noise_scheduler.max_timesteps
        blur_sigmas = (
            map_t_ratio_to_blur_sigma(t_T_ratio, 0.15, 35).detach().cpu().tolist()
        )

        noisy_rays, _ = self.encoder.noise_scheduler.forward_noise(
            batch["context"]["camera_rays"], t
        )

        if self.encoder.cfg.regression:
            t = t * 0
            noisy_rays = noisy_rays * 0

        sc_ray_renders = None
        self_condition = False
        ablate_gt_images = False
        if self.train_cfg.self_conditioning and random.random() < 0.5:
            self_condition = True
            ablate_gt_images = self.train_cfg.ablate_gt_images and random.random() < 0.1
            with torch.no_grad():
                t_prime = (t + 1).clamp(
                    max=self.encoder.noise_scheduler.max_timesteps - 1
                )
                noisy_rays_prime, _ = self.encoder.noise_scheduler.forward_noise(
                    batch["context"]["camera_rays"], t_prime
                )
                encoder_outputs_prime: EncoderOutput = self.encoder(
                    images=images,
                    rays=noisy_rays_prime,
                    t=t_prime,
                )
                encoder_outputs_prime.gaussians = (
                    encoder_outputs_prime.gaussians.apply_inplace(lambda x: x.float())
                )
                encoder_outputs_prime.spatial_rays = (
                    encoder_outputs_prime.spatial_rays.float()
                )
                predicted_cameras_prime = self.encoder.rays_to_cameras(
                    encoder_outputs_prime.spatial_rays,
                    img_size=batch["context"]["image"].shape[-1],
                )
                try:
                    sc_ray_renders = self.pose_renderer.forward(
                        encoder_outputs_prime.gaussians,
                        predicted_cameras_prime,
                        "none",
                    ).color
                except Exception as e:
                    print(e)
                    print("Probably a viewmat singularity, skipping batch")
                    return None
                *_, H, W = batch["context"]["image"].shape
                sc_ray_renders = resize_images(sc_ray_renders, height=H, width=W)
                if self.train_cfg.self_conditioning_recalc_fwd:
                    noisy_rays, _ = self.encoder.noise_scheduler.forward_noise(
                        encoder_outputs_prime.spatial_rays, t
                    )
                del encoder_outputs_prime

        encoder_outputs: EncoderOutput = self.encoder(
            images=images,
            rays=noisy_rays,
            t=t,
            self_conditioning_images=sc_ray_renders,
            ablate_images=ablate_gt_images,
        )
        encoder_outputs.gaussians = encoder_outputs.gaussians.apply_inplace(
            lambda x: x.float()
        )
        encoder_outputs.spatial_rays = encoder_outputs.spatial_rays.float()

        # encoder_outputs.gaussians.means = (
        #     rearrange(
        #         # dehomogenize_chw(batch["context"]["structure_rays"][..., 3:, :, :]),
        #         batch["context"]["structure_rays"][..., 3:, :, :],
        #         "b v c h w -> b (v h w) c",
        #     )
        #     .detach()
        #     .clone()
        # )
        # encoder_outputs.gaussians.scales.mul_(0.0).add_(0.01)
        # encoder_outputs.spatial_rays = batch["context"]["camera_rays"]

        if (
            self.train_cfg.low_res_loss
            and self.global_step < self.train_cfg.low_res_loss_until
        ):
            s = self.train_cfg.low_res_factor
            batch = scale_examples(batch, s)
        if self.train_cfg.blur_with_snr:
            batch = blur_batch(batch, blur_sigmas)

        dropout_first_view = (
            random.random() < self.train_cfg.first_view_dropout_prob > 0.0
        )
        fvdo_slice = slice(None, None)
        fvdo_slice_gs = slice(None, None)
        if dropout_first_view:
            fvdo_slice = (slice(None, None), slice(1, None))
            n_gs_per_view = encoder_outputs.gaussians.means.shape[1] // V
            fvdo_slice_gs = (slice(None, None), slice(n_gs_per_view, None))

        if (
            (should_calculate(self.loss_cfg.rgb, self.global_step))
            or (should_calculate(self.loss_cfg.lpips, self.global_step))
            or (should_calculate(self.loss_cfg.ssim, self.global_step))
            or (should_calculate(self.loss_cfg.depth_smoothness, self.global_step))
            or (should_calculate(self.loss_cfg.warp, self.global_step))
            or (
                self.global_rank == 0
                and self.global_step % self.train_cfg.visualize_batch_io_every_n_steps
                == 0
                and (batch_idx % self.trainer.accumulate_grad_batches) == 0
            )
        ):
            rgb_decoder_output = self.pose_renderer.forward(
                encoder_outputs.gaussians[fvdo_slice_gs],
                batch["context"]["cameras"],
                "depth",
            )

        if (should_calculate(self.loss_cfg.novel, self.global_step)) or (
            self.global_rank == 0
            and self.global_step % self.train_cfg.visualize_batch_io_every_n_steps == 0
            and (batch_idx % self.trainer.accumulate_grad_batches) == 0
        ):
            novel_view_renders = self.pose_renderer.forward(
                encoder_outputs.gaussians[fvdo_slice_gs],
                batch["novel"]["cameras"],
                "depth",
            )

        try:
            predicted_cameras = self.encoder.rays_to_cameras(
                encoder_outputs.spatial_rays,
                img_size=batch["context"]["image"].shape[-1],
            )
        except Exception as e:
            print(e)
            return None

        total_loss = 0

        loss_weights = 1
        if self.loss_cfg.min_snr:
            loss_weights = torch.clamp(
                self.encoder.noise_scheduler.snr[t], max=self.loss_cfg.snr_gamma
            )

        if should_calculate(self.loss_cfg.ray, self.global_step):
            pred_rays = encoder_outputs.spatial_rays
            gt_rays = batch["context"]["camera_rays"]
            ray_error = pred_rays - gt_rays
            ray_loss = reduce(ray_error.pow(self.loss_cfg.ray.p), "B ... -> B", "mean")
            # loss_weights = ray_loss < 0.003
            ray_loss = torch.mean(ray_loss)
            # ray_loss = ray_loss.clamp(0.001)
            total_loss += self.loss_cfg.ray.weight * ray_loss
            self.log("loss/ray", ray_loss)
            self.log("loss-weight/ray-weight", self.loss_cfg.ray.weight)

        if should_calculate(self.loss_cfg.coupling, self.global_step):
            pred_rays = encoder_outputs.spatial_rays
            pred_O = pred_rays[..., :3, :, :]
            pred_D = pred_rays[..., 3:, :, :]
            pred_moments = torch.cross(pred_O, pred_D, dim=-3)

            gt_rays = batch["context"]["camera_rays"]
            gt_O = gt_rays[..., :3, :, :]
            gt_D = gt_rays[..., 3:, :, :]
            gt_moments = torch.cross(gt_O, gt_D, dim=-3)

            moment_error = pred_moments - gt_moments
            moment_loss = reduce(moment_error.square(), "B ... -> B", "mean")
            coupling_loss = torch.mean(moment_loss)
            total_loss += self.loss_cfg.coupling.weight * coupling_loss
            self.log("loss/coupling", coupling_loss)
            self.log("loss-weight/coupling-weight", self.loss_cfg.coupling.weight)

        if should_calculate(self.loss_cfg.rgb, self.global_step):
            rgb_error = batch["context"]["image"] - rgb_decoder_output.color
            rgb_loss = reduce(
                rgb_error[fvdo_slice].pow(self.loss_cfg.rgb.p), "B ... -> B", "mean"
            )
            rgb_loss = torch.mean(loss_weights * rgb_loss)
            total_loss += self.loss_cfg.rgb.weight * rgb_loss
            self.log("loss/rgb", rgb_loss)
            self.log("loss-weight/rgb-weight", self.loss_cfg.rgb.weight)

        if should_calculate(self.loss_cfg.novel, self.global_step):
            novel_error = batch["novel"]["image"] - novel_view_renders.color
            alpha = novel_view_renders.alpha
            mask = (alpha > 0.01).float().detach().expand(-1, -1, 3, -1, -1)
            novel_error = novel_error.pow(self.loss_cfg.novel.p) * mask
            novel_loss = (
                novel_error[fvdo_slice].sum(dim=(1, 2, 3, 4))
                / mask[fvdo_slice][0].numel()
            )

            novel_loss = torch.mean(loss_weights * novel_loss)
            total_loss += self.loss_cfg.novel.weight * novel_loss
            self.log("loss/novel", novel_loss)
            self.log("loss-weight/novel-weight", self.loss_cfg.novel.weight)

        if should_calculate(self.loss_cfg.lpips, self.global_step):
            lpips_loss = self.lpips(
                rearrange(rgb_decoder_output.color[fvdo_slice], "b v ... -> (b v) ..."),
                rearrange(
                    batch["context"]["image"][fvdo_slice], "b v ... -> (b v) ..."
                ),
                normalize=True,
            )
            lpips_loss = rearrange(lpips_loss, "(B V) () () () -> B V", B=B)
            lpips_loss = reduce(lpips_loss, "B ... -> B", "mean")
            mask = t < self.loss_cfg.lpips.apply_at_timesteps_lower_than
            lpips_loss = torch.mean(loss_weights * lpips_loss * mask)
            total_loss += self.loss_cfg.lpips.weight * lpips_loss
            self.log("loss/lpips", lpips_loss)
            self.log("loss-weight/lpips-weight", self.loss_cfg.lpips.weight)

        if should_calculate(self.loss_cfg.ssim, self.global_step):
            ssim_loss = 1.0 - ssim(
                rearrange(rgb_decoder_output.color[fvdo_slice], "b v ... -> (b v) ..."),
                rearrange(
                    batch["context"]["image"][fvdo_slice], "b v ... -> (b v) ..."
                ),
                data_range=(0.0, 1.0),
                reduction=None,
            )
            ssim_loss = rearrange(ssim_loss, "(B V) -> B V", B=B)
            ssim_loss = reduce(ssim_loss, "B ... -> B", "mean")
            mask = t < self.loss_cfg.ssim.apply_at_timesteps_lower_than
            ssim_loss = torch.mean(loss_weights * ssim_loss * mask)
            total_loss += self.loss_cfg.ssim.weight * ssim_loss
            self.log("loss/ssim", ssim_loss)
            self.log("loss-weight/ssim-weight", self.loss_cfg.ssim.weight)

        if should_calculate(self.loss_cfg.gmeanreg, self.global_step):
            camera_ray_vector = rearrange(
                batch["context"]["gs_rays"][..., 3:, :, :],
                "B V D H W -> B (V H W) D",
            ) - rearrange(
                batch["context"]["gs_rays"][..., :3, :, :],
                "B V D H W -> B (V H W) D",
            )
            gaussian_mean_ray_vector = encoder_outputs.gaussians.means - rearrange(
                batch["context"]["gs_rays"][..., :3, :, :],
                "B V D H W -> B (V H W) D",
            )
            _eps = 1e-8
            camera_ray_vector = camera_ray_vector / (
                camera_ray_vector.norm(dim=-1, keepdim=True) + _eps
            )
            gaussian_mean_ray_vector = gaussian_mean_ray_vector / (
                gaussian_mean_ray_vector.norm(dim=-1, keepdim=True) + _eps
            )
            gaussian_mean_regularization_error = torch.sum(
                camera_ray_vector * gaussian_mean_ray_vector,
                dim=-1,
            )
            gaussian_mean_regularization_error = (
                reduce(gaussian_mean_regularization_error, "B ... -> B", "mean")
                .mul(-0.5)
                .add(0.5)
            )  # [-1, 1] to [1, 0]
            gaussian_mean_regularization_loss = torch.mean(
                loss_weights * gaussian_mean_regularization_error
            )
            total_loss += (
                self.loss_cfg.gmeanreg.weight * gaussian_mean_regularization_loss
            )
            self.log("loss/gmeanreg", gaussian_mean_regularization_loss)
            self.log("loss-weight/gmeanreg-weight", self.loss_cfg.gmeanreg.weight)

        if should_calculate(self.loss_cfg.scale_reg, self.global_step):
            scales = encoder_outputs.gaussians.scales
            scales_regularization_error = torch.pow(
                torch.relu(scales - self.loss_cfg.scale_reg.clamp_min), 2
            )
            scales_regularization_loss = torch.mean(
                loss_weights * reduce(scales_regularization_error, "B ... -> B", "mean")
            )
            total_loss += self.loss_cfg.scale_reg.weight * scales_regularization_loss
            self.log("loss/scalesreg", scales_regularization_loss)
            self.log("loss-weight/scalesreg-weight", self.loss_cfg.scale_reg.weight)

        rgb_ray_renders = None
        if should_calculate(self.loss_cfg.ray_rgb, self.global_step):
            # predicted_cameras.intrinsics = batch['context']['cameras'].intrinsics
            gaussians = encoder_outputs.gaussians[fvdo_slice_gs]
            if self.loss_cfg.ray_rgb.detach_gaussians:
                gaussians = gaussians.detach()
            rgb_ray_renders = self.pose_renderer.forward(
                gaussians,
                predicted_cameras,
                "none",
            ).color
            ray_rgb_error = batch["context"]["image"] - rgb_ray_renders
            ray_rgb_loss = reduce(
                ray_rgb_error[fvdo_slice].pow(self.loss_cfg.ray_rgb.p),
                "B ... -> B",
                "mean",
            )
            # mask = t < self.loss_cfg.ray_rgb.apply_at_timesteps_lower_than
            ray_rgb_loss = torch.mean(ray_rgb_loss)
            total_loss += self.loss_cfg.ray_rgb.weight * ray_rgb_loss
            self.log("loss/ray_rgb", ray_rgb_loss)
            self.log("loss-weight/ray-rgb-weight", self.loss_cfg.ray_rgb.weight)

        if should_calculate(self.loss_cfg.depth_smoothness, self.global_step):
            depth_smoothness_loss = edge_aware_smoothness(
                batch["context"]["image"][fvdo_slice],
                rgb_decoder_output.depth[fvdo_slice],
                reduce=False,
            )
            depth_smoothness_loss = reduce(depth_smoothness_loss, "B ... -> B", "mean")
            depth_smoothness_loss = torch.mean(loss_weights * depth_smoothness_loss)
            total_loss += self.loss_cfg.depth_smoothness.weight * depth_smoothness_loss
            self.log("loss/depth-smoothness-loss", depth_smoothness_loss)
            self.log(
                "loss-weight/depth-smoothness-weight",
                self.loss_cfg.depth_smoothness.weight,
            )

        warped_colors = None
        if should_calculate(self.loss_cfg.warp, self.global_step):
            with torch.no_grad():
                novel_depths = novel_view_renders.depth
                *_, H, W = batch["novel"]["image"].shape
                world_points = cameras_unproject_points(
                    batch["novel"]["cameras"],
                    H=H,
                    W=W,
                    depth=novel_depths,
                )
                projections_px_coords = cameras_project_points(
                    batch["context"]["cameras"],
                    world_points,
                )
                projections_x = (2.0 * projections_px_coords[..., 0] / (W - 1)) - 1.0
                projections_y = (2.0 * projections_px_coords[..., 1] / (H - 1)) - 1.0
                projections_pm1 = torch.stack([projections_x, projections_y], dim=-1)

                projections_pm1 = projections_pm1.reshape(-1, H, W, 2)
                colors = rearrange(rgb_decoder_output.color, "B V C H W -> (B V) C H W")
                warped_colors = F.grid_sample(
                    colors,
                    projections_pm1,
                    mode="bilinear",
                    padding_mode="zeros",
                    align_corners=True,
                )
                warped_colors = rearrange(
                    warped_colors, "(B V) C H W -> B V C H W", B=B
                )

            warp_loss = self.lpips(
                rearrange(warped_colors[fvdo_slice], "B V C H W -> (B V) C H W"),
                rearrange(
                    novel_view_renders.color[fvdo_slice], "B V C H W -> (B V) C H W"
                ),
                normalize=True,
            )

            warp_loss = rearrange(warp_loss, "(B V) () () () -> B V", B=B)
            warp_loss = reduce(warp_loss, "B ... -> B", "mean")
            warp_loss = torch.mean(loss_weights * warp_loss)
            total_loss += self.loss_cfg.warp.weight * warp_loss

            self.log("loss/warp-loss", warp_loss)
            self.log(
                "loss-weight/warp-weight",
                self.loss_cfg.warp.weight,
            )

        self.log("loss/total_loss", total_loss)

        if total_loss.isnan().any():
            total_loss = torch.nan_to_num(total_loss, nan=1.0)

        if (
            self.global_rank == 0
            and self.global_step % self.train_cfg.print_log_every_n_steps == 0
            and (batch_idx % self.trainer.accumulate_grad_batches) == 0
        ):
            est_time_left = -1
            if len(self.stopwatch) > 1:
                num_steps_left = self.trainer.max_steps - self.global_step
                est_speed = len(self.stopwatch) / (
                    self.stopwatch[-1] - self.stopwatch[0]
                )
                est_time_left = num_steps_left / est_speed

                self.log("info/time-remaining", est_time_left)
                self.log("info/iters_per_second", est_speed)

            median_scale = encoder_outputs.gaussians.scales.median()
            self.log("dynamics/median-scales", median_scale)
            print(
                f"train step {self.global_step}; "
                f"scene[{B}] = {batch['scene'][0]}; "
                f"context[{B}] = {batch['context']['index'][0].tolist()}; "
                f"novel[{B}] = {batch['novel']['index'][0].tolist()}; "
                f"loss = {total_loss.item():.6f}; "
                f"medsc= {median_scale.item():.6f}; "
                f"t = {t.tolist()}; "
                f"{'fvdo; ' if dropout_first_view else ''}"
                f"{'sc; ' if self_condition else ''}"
                f"{'ssc; ' if ablate_gt_images else ''}"
                f"elapsed: {format_duration(time.time() - self.start_time)}; "
                f"remaining: {format_duration(est_time_left)}; "
            )

            if self_condition and not ablate_gt_images:
                with ExitStack() as cm_stack:
                    _ = [
                        cm_stack.enter_context(torch.no_grad()),
                        cm_stack.enter_context(
                            torch.autocast(device_type="cuda", enabled=False)
                        ),
                    ]

                    gt_cams = batch["context"]["cameras"]
                    rot_ads, trans_ads = [], []
                    for b in range(B):
                        scene_scale = batch["scene_scale"][b]
                        scene_extent = batch["scene_extent"][b]

                        pre_rot_error, pre_trans_error, _ = calculate_pose_errors(
                            gt_cams[b : b + 1],
                            predicted_cameras_prime[b : b + 1],
                            scene_scale,
                            scene_extent,
                        )
                        post_rot_error, post_trans_error, _ = calculate_pose_errors(
                            gt_cams[b : b + 1],
                            predicted_cameras[b : b + 1],
                            scene_scale,
                            scene_extent,
                        )

                        trans_ad = (
                            np.mean(pre_trans_error) - np.mean(post_trans_error)
                        ).item()
                        rot_ad = (
                            np.mean(pre_rot_error) - np.mean(post_rot_error)
                        ).item()

                        trans_ads.append(trans_ad)
                        rot_ads.append(rot_ad)
                        self.log("dynamics/rot-ad", rot_ad)
                        self.log("dynamics/trans-ad", trans_ad)

                        print(
                            f"Pre: R={np.mean(pre_rot_error).item():4.1f} T:{np.mean(pre_trans_error).item():4.3f}"
                        )
                        print_matrix(reconstruct_matrix(pre_rot_error, V))

                        print(
                            f"Post: R={np.mean(post_rot_error).item():4.1f} T:{np.mean(post_trans_error).item():4.3f}"
                        )
                        print_matrix(reconstruct_matrix(post_rot_error, V))

                        print(f"{rot_ad=}")
                        print(f"{trans_ad=}")

            weights = self.encoder.ray_predictor.x_embedder.proj.weight

            if self.encoder.cfg.self_condition_rgb:
                sgdino_slice = weights[:, 1152 : 1152 + 384]
                self.log("weights/sgdino_L2_norm", torch.norm(sgdino_slice, p=2))
                self.log("weights/sgdino_variance", torch.var(sgdino_slice))

                sgshortcut_slice = weights[:, 1152 + 384 :]
                self.log(
                    "weights/sgshortcut_L2_norm", torch.norm(sgshortcut_slice, p=2)
                )
                self.log("weights/sgshortcut_variance", torch.var(sgshortcut_slice))

            dino_slice = weights[:, :384]
            self.log("weights/dino_L2_norm", torch.norm(dino_slice, p=2))
            self.log("weights/dino_variance", torch.var(dino_slice))

            rgb_shortcut_slice = weights[:, 384 : 384 * 2]
            self.log(
                "weights/rgb_shortcut_L2_norm", torch.norm(rgb_shortcut_slice, p=2)
            )
            self.log("weights/rgb_shortcut_variance", torch.var(rgb_shortcut_slice))

        self.log("info/global_step", self.global_step)  # hack for ckpt monitor
        self.log("info/actual-batch-size", B)

        if (
            self.global_rank == 0
            and self.global_step % self.train_cfg.visualize_batch_io_every_n_steps == 0
            and (batch_idx % self.trainer.accumulate_grad_batches) == 0
        ):
            for b in range(min(B, self.train_cfg.num_visualize)):
                if rgb_ray_renders is None:
                    with torch.no_grad():
                        predicted_cameras = self.encoder.rays_to_cameras(
                            encoder_outputs.spatial_rays,
                            img_size=batch["context"]["image"].shape[-1],
                        )
                        rgb_ray_renders = self.pose_renderer.forward(
                            encoder_outputs.gaussians,
                            predicted_cameras,
                            "none",
                        ).color
                        *_, H, W = batch["context"]["image"].shape
                        rgb_ray_renders = resize_images(
                            rgb_ray_renders, height=H, width=W
                        )

                vis = visualize_batch_io(
                    batch,
                    encoder_outputs.spatial_rays,
                    rgb_decoder_output,
                    t,
                    noisy_rays,
                    novel_view_renders.color,
                    gaussians=encoder_outputs.gaussians,
                    use_homogeneous=self.encoder.cfg.use_homogeneous,
                    idx=b,
                    sc_ray_renders=sc_ray_renders,
                    rgb_ray_renders=rgb_ray_renders,
                    warped_colors=warped_colors,
                )
                self.logger.log_image(
                    f"batch-io/{b}",
                    [vis],
                    step=self.global_step,
                    caption=batch["scene"][b : b + 1],
                )

                scene_plot = plot_scene_2d(batch["context"]["cameras"][b])
                self.logger.log_image(
                    f"scene-2d/{b}",
                    [scene_plot],
                    step=self.global_step,
                    caption=batch["scene"][b : b + 1],
                )

            hist_plot = plot_histogram(
                encoder_outputs.gaussians.scales,
                min=self.encoder.gaussian_adapter.cfg.gaussian_scale_min,
                max=self.encoder.gaussian_adapter.cfg.gaussian_scale_max,
            )
            self.logger.log_image(
                "dynamics/histogram",
                [hist_plot],
                step=self.global_step,
            )

        # Tell the data loader processes about the current step.
        if self.step_tracker is not None:
            self.step_tracker.set_step(self.global_step)

        return total_loss

    def on_before_optimizer_step(self, optimizer):
        if (
            self.global_rank == 0
            and self.global_step % self.train_cfg.print_log_every_n_steps == 0
        ):
            norms = grad_norm(self.encoder, norm_type=2)
            self.log_dict(norms)

    def on_validation_epoch_start(self):
        self.inference_generator.manual_seed(self.test_cfg.seed)
        if self.train_cfg.validation_random_num_images:
            self.validation_random_subsample_prng.set_seed(self.test_cfg.seed)

    @rank_zero_only
    @torch.autocast(device_type="cuda", enabled=False)
    def validation_step(self, batch, batch_idx, dataloader_idx=0):
        try:
            batch: BatchedExample = self.validation_data_shim(batch)
        except Exception:
            print(f"Validation: Found NaN: {batch['scene']=} {batch['category']=}")
            # ignore this batch
            return None

        # Render Gaussians.
        b, V, *_ = batch["context"]["image"].shape
        assert b == 1

        inference_ts = self.encoder.noise_scheduler.compute_inference_timesteps(
            self.test_cfg.num_inference_steps
        )
        if self.encoder.cfg.regression:
            vis_ts = [0]
        else:
            vis_ts = [
                inference_ts[i].item()
                for i in np.round(
                    np.linspace(
                        0,
                        len(inference_ts) - 1,
                        min(
                            self.test_cfg.num_inference_steps,
                            self.test_cfg.num_visualization_timesteps,
                        ),
                    )
                )
                .astype(int)
                .tolist()
            ]

        if batch_idx < self.train_cfg.num_visualize:
            vis = ReverseDiffusionVisualization(
                V,
                True,
                True,
                vis_ts,
                ["context"] * V,
                self.encoder.cfg.input_spatial_dim,
                "plucker" if self.encoder.cfg.parameterization == "plucker" else "ray",
            )
            vis.insert_gt_data(batch["context"])

            for output in self.inference_ddim(batch, render=True):
                vis.insert_data(output)

            reverse_diffusion_vis = vis.close()
            # we don't want to log all the validation batches
            self.logger.log_image(
                f"rev-proc/intermediates/{batch_idx}",
                [reverse_diffusion_vis],
                step=self.global_step,
                caption=batch["scene"][:1],
            )
        else:
            for output in self.inference_ddim(batch, render=True):
                pass

        if batch_idx == 0:
            # Run video validation step.

            output.gaussians = output.gaussians.apply_inplace(lambda x: x.float())
            self.render_video_interpolation(batch, gaussians=output.gaussians)
            self.render_video_wobble(batch, gaussians=output.gaussians)

        # Compute validation metrics.
        rgb_gt = rearrange(batch["context"]["image"], "b v ... -> (b v) ...")
        rgb_pred = rearrange(output.renders.color, "b v ... -> (b v) ...")
        psnrs = compute_psnr(rgb_gt, rgb_pred)
        lpipses = compute_lpips(rgb_gt, rgb_pred)
        ssims = compute_ssim(rgb_gt, rgb_pred)
        self.log("val/ssim", ssims.mean())
        self.log("val/psnr", psnrs.mean())
        self.log("val/lpips", lpipses.mean())

        gt_rays = batch["context"]["camera_rays"]
        pred_rays = output.rays_x0
        pose_mse = (gt_rays - pred_rays).square().mean()
        self.log("val/pose_rays_mse", pose_mse, on_step=True)

        gt_cams = batch["context"]["cameras"]
        scene_scale = batch["scene_scale"]
        scene_extent = batch["scene_extent"]

        rotation_error, translation_error, _ = calculate_pose_errors(
            gt_cams,
            output.cameras,
            scene_scale,
            scene_extent,
        )

        psnrs = psnrs.cpu().numpy().reshape((-1))
        lpipses = lpipses.cpu().numpy().reshape((-1))
        ssims = ssims.cpu().numpy().reshape((-1))

        test_results = TestResult(
            cc_errors=np.array(translation_error),
            r_errors=np.array(rotation_error),
            scene=batch["scene"][0],
            category=batch["category"][0],
            indices=batch["context"]["index"].cpu().numpy()[0],
            num_images=batch["context"]["image"].shape[1],
            psnrs=psnrs,
            lpipses=lpipses,
            ssims=ssims,
            timestep=output.t,
            sample_num=0,
        )
        self.validation_step_metrics.append(test_results)

        plt.close("all")

        # TODO return validation loss

    @rank_zero_only
    def on_validation_epoch_end(self):
        # this is where i'd calculate auc

        global_metrics, per_category_metrics, _ = process_results(
            self.validation_step_metrics,
        )

        global_metrics_30deg, _, _ = process_results(
            self.validation_step_metrics,
            rotation_threshold=30,
            translation_threshold=0.3,
        )
        global_metrics_10deg, _, _ = process_results(
            self.validation_step_metrics,
            rotation_threshold=10,
            translation_threshold=0.08,
        )
        global_metrics_5deg, _, _ = process_results(
            self.validation_step_metrics,
            rotation_threshold=5,
            translation_threshold=0.05,
        )

        print("Validation results:")
        with pd.option_context(
            "display.float_format",
            lambda x: f"{x:.3f}",
            "display.max_rows",
            None,
            "display.max_columns",
            None,
        ):
            print("PER CATEGORY -------------")
            print(per_category_metrics)
            print()
            print("GLOBAL -------------")
            print(global_metrics)

        self.log("val/cc-accuracy", global_metrics["Seen"]["cc_accuracy"].mean().item())
        self.log("val/r-accuracy", global_metrics["Seen"]["r_accuracy"].mean().item())

        for num_views in range(2, self.encoder.cfg.max_num_images):
            if num_views not in global_metrics_5deg["Seen"]["r_accuracy"]:
                continue
            self.log(
                f"val-05deg/r-accuracy_{num_views}",
                global_metrics_5deg["Seen"]["r_accuracy"][num_views],
            )
            self.log(
                f"val-05deg/cc-accuracy_{num_views}",
                global_metrics_5deg["Seen"]["cc_accuracy"][num_views],
            )
            self.log(
                f"val-10deg/r-accuracy_{num_views}",
                global_metrics_10deg["Seen"]["r_accuracy"][num_views],
            )
            self.log(
                f"val-10deg/cc-accuracy_{num_views}",
                global_metrics_10deg["Seen"]["cc_accuracy"][num_views],
            )
            self.log(
                f"val-15deg/r-accuracy_{num_views}",
                global_metrics["Seen"]["r_accuracy"][num_views],
            )
            self.log(
                f"val-15deg/cc-accuracy_{num_views}",
                global_metrics["Seen"]["cc_accuracy"][num_views],
            )
            self.log(
                f"val-30deg/r-accuracy_{num_views}",
                global_metrics_30deg["Seen"]["r_accuracy"][num_views],
            )
            self.log(
                f"val-30deg/cc-accuracy_{num_views}",
                global_metrics_30deg["Seen"]["cc_accuracy"][num_views],
            )

        self.validation_step_metrics.clear()

        # doing this to see how memory consumption changes over time
        torch.cuda.empty_cache()
        matplotlib.text._get_text_metrics_with_cache_impl.cache_clear()
        gc.collect()
        print(f"\n[DEBUG] Memory Snapshot at Step {self.global_step}")
        objgraph.show_growth(limit=10)
        return

    def on_test_epoch_start(self):
        self.inference_generator.manual_seed(self.test_cfg.seed)

    def test_step(self, batch: BatchedExample, batch_idx: int):
        batch = self.testing_data_shim(batch)
        gt_cam = batch["context"]["cameras"]
        scene_scale = batch["scene_scale"]
        scene_extent = batch["scene_extent"]
        V = gt_cam.shape[1]

        inference_ts = self.encoder.noise_scheduler.compute_inference_timesteps(
            self.test_cfg.num_inference_steps
        )
        if self.encoder.cfg.regression:
            vis_ts = [0]
        else:
            vis_ts = [
                inference_ts[i].item()
                for i in np.round(
                    np.linspace(
                        0,
                        len(inference_ts) - 1,
                        min(
                            self.test_cfg.num_inference_steps,
                            self.test_cfg.num_visualization_timesteps,
                        ),
                    )
                )
                .astype(int)
                .tolist()
            ]

        if self.test_cfg.verbose_outputs:
            vis = ReverseDiffusionVisualization(
                V,
                True,
                True,
                vis_ts,
                ["context"] * V,
                self.encoder.cfg.input_spatial_dim,
                "plucker" if self.encoder.cfg.parameterization == "plucker" else "ray",
            )
            vis.insert_gt_data(batch["context"])
            for inference_outputs in self.inference_ddim(batch):
                vis.insert_data(inference_outputs)
            reverse_diffusion_vis = vis.close()
        else:
            inference_outputs = self.predict_single_camera(batch)

        eval_nvs = False
        if eval_nvs:
            new_batch = deepcopy(batch)
            new_batch['context'] = index_views(['context'], [slice(None, None), slice(None, -2)])
            ctxt_inference_outputs = self.predict_single_camera(new_batch)

        rotation_error, translation_error, aligned_points = calculate_pose_errors(
            gt_cam,
            inference_outputs.cameras,
            scene_scale,
            scene_extent,
        )

        rgb_gt = rearrange(batch["context"]["image"], "b v ... -> (b v) ...")
        renders_from_gt = self.pose_renderer.forward(
            inference_outputs.gaussians,
            cameras=batch["context"]["cameras"],
            depth_mode="depth",
        )
        gt_rgb_pred = rearrange(renders_from_gt.color, "b v ... -> (b v) ...")
        gt_psnrs = compute_psnr(rgb_gt, gt_rgb_pred).cpu().numpy().reshape((-1))
        gt_lpipses = compute_lpips(rgb_gt, gt_rgb_pred).cpu().numpy().reshape((-1))
        gt_ssims = compute_ssim(rgb_gt, gt_rgb_pred).cpu().numpy().reshape((-1))

        renders_from_pred = self.pose_renderer.forward(
            inference_outputs.gaussians,
            cameras=inference_outputs.cameras,
            depth_mode="depth",
        )
        rgb_gt = rearrange(batch["context"]["image"], "b v ... -> (b v) ...")
        pred_rgb_pred = rearrange(renders_from_pred.color, "b v ... -> (b v) ...")
        psnrs = compute_psnr(rgb_gt, pred_rgb_pred).cpu().numpy().reshape((-1))
        lpipses = compute_lpips(rgb_gt, pred_rgb_pred).cpu().numpy().reshape((-1))
        ssims = compute_ssim(rgb_gt, pred_rgb_pred).cpu().numpy().reshape((-1))

        if self.test_cfg.verbose_outputs:
            os.makedirs(self.logger.log_path / "eval_scene_2ds", exist_ok=True)
            print(f"{batch_idx: 3}: {translation_error=}")
            print_matrix(reconstruct_matrix(rotation_error, V))
            print()
            scene_plot = plot_scene_2d(
                batch["context"]["cameras"][0],
                pred_cameras=inference_outputs.cameras[0],
                aligned_points=aligned_points.cpu().numpy(),
            )
            Image.fromarray(scene_plot).save(
                self.logger.log_path / "eval_scene_2ds" / f"{batch_idx:02}.png"
            )

            os.makedirs(self.logger.log_path / "eval-revproc", exist_ok=True)
            Image.fromarray(reverse_diffusion_vis).save(
                self.logger.log_path / "eval-revproc" / f"{batch_idx:02}.png"
            )

            gt_renders = view_color_coded_images_from_tensor(
                gt_rgb_pred, title="GT renders", ncols=V
            )
            os.makedirs(self.logger.log_path / "eval-gtrends", exist_ok=True)
            Image.fromarray(gt_renders).save(
                self.logger.log_path / "eval-gtrends" / f"{batch_idx:02}.png"
            )

            os.makedirs(self.logger.log_path / "eval-predrends", exist_ok=True)
            pred_renders = view_color_coded_images_from_tensor(
                pred_rgb_pred, title="Pred renders", ncols=V
            )
            Image.fromarray(pred_renders).save(
                self.logger.log_path / "eval-predrends" / f"{batch_idx:02}.png"
            )

        cd = None
        cd_obj = None
        if self.test_cfg.compute_chamfer_distance:
            _, V, H, W = batch["context"]["depth"].shape
            gt_depth = batch["context"]["depth"]
            pred_depth = renders_from_pred.depth

            gt_points = cameras_unproject_points(
                batch["context"]["cameras"], H, W, gt_depth
            ).reshape((-1, 3))
            pred_points = cameras_unproject_points(
                inference_outputs.cameras, H, W, pred_depth
            ).reshape((-1, 3))

            gt_depth_mask = batch["context"]["depth_masks"].reshape((-1, 1))
            object_masks = batch["context"]["object_masks"].reshape((-1, 1))

            cd = calculate_chamfer_distance(
                V,
                gt_points.reshape(-1, 3),
                pred_points.reshape(-1, 3),
                gt_depth_mask,
                gt_depth_mask,
                H,
            )
            cd_obj = calculate_chamfer_distance(
                V,
                gt_points,
                pred_points,
                gt_depth_mask * object_masks,
                gt_depth_mask * object_masks,
                H,
            )

        test_result = TestResult(
            cc_errors=np.array(translation_error),
            r_errors=np.array(rotation_error),
            scene=batch["scene"][0],
            category=batch["category"][0],
            indices=batch["context"]["index"].cpu().numpy()[0],
            num_images=batch["context"]["image"].shape[1],
            psnrs=psnrs,
            lpipses=lpipses,
            ssims=ssims,
            gt_psnrs=gt_psnrs,
            gt_lpipses=gt_lpipses,
            gt_ssims=gt_ssims,
            timestep=inference_outputs.t,
            sample_num=batch["order_file_id"][0],
            chamfer_dist=cd,
            chamfer_dist_no_bg=cd_obj,
        )
        self.test_results.append(test_result)

    def on_test_epoch_end(self):

        global_metrics_30deg, _, _ = process_results(
            self.test_results,
            rotation_threshold=30,
            translation_threshold=0.2,
        )
        global_metrics, per_category_metrics, full_df = process_results(
            self.test_results,
        )
        global_metrics_10deg, _, _ = process_results(
            self.test_results,
            rotation_threshold=10,
            translation_threshold=0.05,
        )
        global_metrics_5deg, _, _ = process_results(
            self.test_results,
            rotation_threshold=5,
            translation_threshold=0.05,
        )

        output_dir = self.logger.log_path

        print("Test results:")
        with pd.option_context(
            "display.float_format",
            lambda x: f"{x:.3f}",
            "display.max_rows",
            None,
            "display.max_columns",
            None,
        ):
            print("PER CATEGORY -------------")
            print(per_category_metrics)
            print()
            print("GLOBAL (30deg) -------------")
            print(global_metrics_30deg)
            print()
            print("GLOBAL (10deg) -------------")
            print(global_metrics_10deg)
            print()
            print("GLOBAL (5deg)  -------------")
            print(global_metrics_5deg)
            print()
            print("GLOBAL -------------")
            print(global_metrics)
            print()
            # print("full -------------")
            # print(full_df)

        with open(output_dir / "global_metrics_30deg.csv", "w") as f:
            global_metrics_30deg.to_csv(f)
        with open(output_dir / "global_metrics.csv", "w") as f:
            global_metrics.to_csv(f)
        with open(output_dir / "global_metrics_10deg.csv", "w") as f:
            global_metrics_10deg.to_csv(f)
        with open(output_dir / "global_metrics_5deg.csv", "w") as f:
            global_metrics_5deg.to_csv(f)
        with open(output_dir / "per_cat_metrics.csv", "w") as f:
            per_category_metrics.to_csv(f)
        with open(output_dir / "full.csv", "w") as f:
            full_df.to_csv(f)

    def predict_single_camera(self, batch: BatchedExample, render=False):
        output = deque(self.inference_ddim(batch, render=render), maxlen=1).pop()
        return output

    @torch.no_grad()
    def inference_ddim(
        self, batch: BatchedExample, render: bool = True
    ) -> Iterable[InferenceStepOutput]:
        # batch: BatchedExample = self.data_shim(batch)
        B, V, _, H, W = batch["context"]["image"].shape

        timesteps = self.encoder.noise_scheduler.compute_inference_timesteps(
            self.test_cfg.num_inference_steps,
            spacing_type=self.test_cfg.spacing_type,
        )

        eta_0 = self.test_cfg.eta_0
        eta_1 = self.test_cfg.eta_1

        x_tau = torch.randn(
            B,
            V,
            self.encoder.ray_dim,
            self.encoder.cfg.input_spatial_dim,
            self.encoder.cfg.input_spatial_dim,
            device=self.device,
            generator=self.inference_generator,
        )
        images = batch["context"]["image"]

        if not self.encoder.cfg.regression:
            yield InferenceStepOutput(
                x_tau,
                None,
                None,
                timesteps[0],
                None,
                structure=None,
                cameras=None,
                rays=None,
                self_conditioning_renders=None,
            )

        sc_ray_renders = None

        loop = range(len(timesteps))

        for t in loop:
            tau = timesteps[t]
            z = torch.randn(
                B,
                V,
                self.encoder.ray_dim,
                self.encoder.cfg.input_spatial_dim,
                self.encoder.cfg.input_spatial_dim,
                device=self.device,
                generator=self.inference_generator,
            )
            alpha = self.encoder.noise_scheduler.alphas_cumprod[tau]
            if tau > 0:
                tau_prev = timesteps[t + 1]
                alpha_prev = self.encoder.noise_scheduler.alphas_cumprod[tau_prev]
            else:
                alpha_prev = torch.tensor(1.0, device=self.device).float()

            tau_tensor = torch.ones((B,), device=self.device, dtype=torch.long) * tau

            if self.encoder.cfg.regression:
                x_tau *= 0
                tau_tensor *= 0

            if self.test_cfg.use_cfg:
                encoder_outputs: EncoderOutput = self.encoder(
                    images=images,
                    rays=x_tau,
                    t=tau_tensor,
                    self_conditioning_images=None,
                )
                x0_pred_noguide = encoder_outputs.spatial_rays

                encoder_outputs: EncoderOutput = self.encoder(
                    images=images,
                    rays=x_tau,
                    t=tau_tensor,
                    self_conditioning_images=sc_ray_renders,
                )
                x0_pred_guide = encoder_outputs.spatial_rays

                x0_pred = x0_pred_noguide + self.test_cfg.cfg_weight * (
                    x0_pred_guide - x0_pred_noguide
                )

            else:
                encoder_outputs: EncoderOutput = self.encoder(
                    images=images,
                    rays=x_tau,
                    t=tau_tensor,
                    self_conditioning_images=sc_ray_renders,
                )
                x0_pred = encoder_outputs.spatial_rays

            if self.encoder.cfg.parameterization == "plucker":
                c = torch.linalg.norm(x0_pred[..., :3, :, :], dim=-3, keepdim=True)
                d = x0_pred[..., :3, :, :]
                m = x0_pred[..., 3:, :, :]
                if self.test_cfg.normalize_directions:
                    x0_pred[..., :3, :, :] = d / c
                if self.test_cfg.normalize_moments:
                    x0_pred[..., 3:, :, :] = (
                        m - (d * m).sum(dim=-3, keepdim=True) * d / c
                    )

            # if 2 < tau < 40:
            #     x0_pred[..., :3, :, :] = batch ['context']['camera_rays'][..., :3, :, :]
            #     x0_pred[..., 3:, :, :] = batch ['context']['camera_rays'][..., 3:, :, :]
            #     pass

            sigma_t = torch.sqrt((1 - alpha_prev) / (1 - alpha)) * torch.sqrt(
                1 - alpha / alpha_prev
            )

            eps_pred = (x_tau - torch.sqrt(alpha) * x0_pred) / torch.sqrt(1 - alpha)

            if self.test_cfg.ddpm:
                alpha_step = alpha / alpha_prev
                coeff = (
                    torch.sqrt(alpha_step) * (1 - alpha_prev) / torch.sqrt(1 - alpha)
                )
                # if coeff.item() < 1e-5:
                #     coeff = torch.sqrt(1 - alpha_prev - eta_0 * sigma_t**2)
                dir_x_tau = coeff * eps_pred
            else:
                coeff = torch.sqrt(1 - alpha_prev - eta_0 * sigma_t**2)
                dir_x_tau = coeff * eps_pred

            noise = eta_1 * sigma_t * z

            x_tau = torch.sqrt(alpha_prev) * x0_pred + dir_x_tau + noise

            structure = x0_pred
            if self.encoder.cfg.use_homogeneous:
                structure = torch.cat(
                    (
                        dehomogenize_chw(structure[..., :4, :, :]),
                        dehomogenize_chw(structure[..., 4:, :, :]),
                    ),
                    dim=-3,
                )
            structure_rays = Rays.from_spatial(
                structure,
                mode="ray"
                if self.encoder.cfg.parameterization == "origin_direction"
                else "plucker",
                num_patches_x=self.encoder.cfg.input_spatial_dim,
                num_patches_y=self.encoder.cfg.input_spatial_dim,
                use_homogeneous=False,
            )
            if self.test_cfg.fit_camera_using_homography:
                pred_cams = rays_to_cameras(
                    structure_rays,
                    num_patches_x=self.encoder.cfg.input_spatial_dim,
                    num_patches_y=self.encoder.cfg.input_spatial_dim,
                    average_centers=False,
                    directions_from_averaged_center=False,
                    intrinsics=batch["context"]["cameras"]
                    .scale_to_size(
                        self.encoder.cfg.input_spatial_dim,
                        self.encoder.cfg.input_spatial_dim,
                    )
                    .intrinsics,
                ).scale_to_size(height=H, width=W)
            else:
                pred_cams = self.encoder.rays_to_cameras(
                    structure,
                    img_size=batch["context"]["image"].shape[-1],
                )

            rgb_decoder_output = None
            if render:
                rgb_decoder_output = self.pose_renderer.forward(
                    encoder_outputs.gaussians,
                    pred_cams,
                    "depth",
                )

            if self.test_cfg.self_conditioning:
                predicted_cameras = self.encoder.rays_to_cameras(
                    encoder_outputs.spatial_rays,
                    img_size=batch["context"]["image"].shape[-1],
                )
                sc_ray_renders = self.pose_renderer.forward(
                    encoder_outputs.gaussians,
                    predicted_cameras,
                    "none",
                ).color

                *_, H, W = rgb_decoder_output.color.shape
                sc_ray_renders = resize_images(sc_ray_renders, height=H, width=W)

            yield InferenceStepOutput(
                x0_pred,
                x_tau,
                encoder_outputs.gaussians,
                tau,
                rgb_decoder_output,
                structure=structure,
                cameras=pred_cams,
                rays=structure_rays,
                self_conditioning_renders=sc_ray_renders,
            )
            if self.encoder.cfg.regression or (
                self.test_cfg.stop_iteration is not None
                and tau <= self.test_cfg.stop_iteration
            ):
                return

    @rank_zero_only
    def predict_step(self, batch: BatchedExample, batch_idx: int, dataloader_idx=0):
        if not self.rerun_visualization:
            return self.predict_single_camera(batch)

        batch = self.testing_data_shim(batch)
        data_key = batch["scene"][0]

        rr.init(f"inference_vis_{data_key}")
        rr.log("/", rr.ViewCoordinates.RIGHT_HAND_Y_DOWN, static=True)

        for i, output in enumerate(self.inference_ddim(batch, render=True)):
            insert_inference_data_into_rerun(batch, output, i)

        rerun_path = self.logger.log_path / f"rerun_{data_key}.rrd"
        rr.save(rerun_path)
        print(f"saved to {rerun_path=}")
        os.system(f"realpath {rerun_path}")
        os.system(f"du -m {rerun_path}")

        return output

    def inspect_grads(self, output1, output2=None):
        active_params = [
            p for p in self.encoder.ray_predictor.parameters() if p.requires_grad
        ]
        grads1 = torch.autograd.grad(
            outputs=output1,
            inputs=active_params,
            retain_graph=True,
            allow_unused=True,
        )
        norm1 = torch.norm(
            torch.stack([g.norm(2) for g in grads1 if g is not None]), p=2
        )

        if output2 is None:
            return norm1

        grads2 = torch.autograd.grad(
            outputs=output2,
            inputs=active_params,
            retain_graph=True,
            allow_unused=True,
        )
        norm2 = torch.norm(
            torch.stack([g.norm(2) for g in grads2 if g is not None]), p=2
        )

        vec1 = []
        vec2 = []

        for g0, g1, p in zip(grads1, grads2, active_params):
            # Skip if both are None (parameter isn't used by either loss)
            if g0 is None and g1 is None:
                continue

            # Flatten tensors. If one is None, substitute with zeros of the same shape
            t0 = g0.flatten() if g0 is not None else torch.zeros_like(p).flatten()
            t1 = g1.flatten() if g1 is not None else torch.zeros_like(p).flatten()

            vec1.append(t0)
            vec2.append(t1)

        if vec1 and vec2:
            # Concatenate into two massive 0D vectors
            flat_grad1 = torch.cat(vec1)
            flat_grad2 = torch.cat(vec2)

            # Calculate cosine similarity along the 0D vector (dim=0)
            cos_sim = F.cosine_similarity(flat_grad1, flat_grad2, dim=-1)

        return norm1, norm2, cos_sim

    def configure_optimizers(self):

        dit_module_names = [
            "ray_predictor",
            "input_conv",
            "rgb_shortcut_conv",
            "self_conditioning_error_shortcut_conv",
        ]
        new_params, new_param_names = [], []
        pretrained_params, pretrained_param_names = [], []
        dit_params = []
        for name, param in self.named_parameters():
            if not param.requires_grad:
                continue
            if "feature_extractor" in name:
                pretrained_params.append(param)
                pretrained_param_names.append(name)
            elif any([dit_module_name in name for dit_module_name in dit_module_names]):
                if self.encoder.cfg.freeze_transformer:
                    continue
                dit_params.append(param)
            else:
                new_params.append(param)
                new_param_names.append(name)

        param_dicts = [
            {
                "params": new_params,
                "lr": self.optimizer_cfg.lr,
            },
        ]
        if not self.optimizer_cfg.freeze_backbone:
            param_dicts.append(
                {
                    "params": pretrained_params,
                    "lr": self.optimizer_cfg.lr
                    * self.optimizer_cfg.backbone_lr_multiplier,
                },
            )
        if len(dit_params) > 0:
            param_dicts.append(
                {
                    "params": dit_params,
                    "lr": self.optimizer_cfg.lr * self.optimizer_cfg.dit_lr_multiplier,
                },
            )
        optimizer = torch.optim.AdamW(
            param_dicts,
            lr=self.optimizer_cfg.lr,
        )
        warm_up_steps = self.optimizer_cfg.warm_up_steps
        warm_up = torch.optim.lr_scheduler.LinearLR(
            optimizer,
            1 / warm_up_steps,
            1,
            total_iters=warm_up_steps,
        )

        lr_scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer,
            T_max=self.trainer.estimated_stepping_batches,
            eta_min=self.optimizer_cfg.lr * 0.1,
        )
        lr_scheduler = torch.optim.lr_scheduler.SequentialLR(
            optimizer, schedulers=[warm_up, lr_scheduler], milestones=[warm_up_steps]
        )

        return {
            "optimizer": optimizer,
            "lr_scheduler": {
                "scheduler": lr_scheduler,
                "interval": "step",
                "frequency": 1,
            },
        }

    @rank_zero_only
    @torch.autocast(device_type="cuda", enabled=False)
    def render_video_interpolation(
        self, batch: BatchedExample, gaussians: Gaussians
    ) -> None:
        """interpolates between the first two views of the first example"""
        cameras = batch["context"]["cameras"]

        def trajectory_fn(t):
            extrinsics = interpolate_extrinsics(
                cameras.extrinsics[:1, 0],
                cameras.extrinsics[:1, 1],
                t,
            )
            intrinsics = interpolate_intrinsics(
                cameras.intrinsics[:1, 0],
                cameras.intrinsics[:1, 1],
                t,
            )
            return PerspectiveCameras(
                extrinsics, intrinsics, width=cameras.width, height=cameras.height
            )

        return self.render_video_generic(trajectory_fn, gaussians, "interp")

    @rank_zero_only
    @torch.autocast(device_type="cuda", enabled=False)
    def render_video_wobble(self, batch: BatchedExample, gaussians: Gaussians) -> None:
        """wobbles around the first view in first example"""
        cameras = batch["context"]["cameras"]

        def trajectory_fn(t):
            extrinsics = generate_wobble(
                cameras.extrinsics[:1, 0],
                torch.tensor(self.train_cfg.video_wobble_radius, device=self.device),
                t,
            )
            intrinsics = repeat(
                cameras.intrinsics[:1, 0],
                "b i j -> b v i j",
                v=t.shape[0],
            )
            return PerspectiveCameras(
                extrinsics, intrinsics, width=cameras.width, height=cameras.height
            )

        return self.render_video_generic(
            trajectory_fn, gaussians, "wobble", num_frames=60
        )

    @rank_zero_only
    @torch.autocast(device_type="cuda", enabled=False)
    def render_video_generic(
        self,
        trajectory_fn: TrajectoryFn,
        gaussians: Gaussians,
        name: str,
        num_frames: int = 30,
        smooth: bool = True,
        loop_reverse: bool = False,
    ) -> None:
        ts = torch.linspace(0, 1, num_frames, dtype=torch.float32)
        if smooth:
            ts = (torch.cos(torch.pi * (ts + 1)) + 1) / 2

        images = []
        for t in ts:
            cameras = trajectory_fn(torch.ones((1,), device=self.device) * t)
            output = self.pose_renderer.forward(
                gaussians,
                cameras,
                "depth",
            )
            images.append(
                torch.cat(
                    (output.color[0, 0], vis_depth_map(output.depth[0, 0])), dim=-2
                )
            )

        video = torch.stack(images)
        video = (video.clip(min=0, max=1) * 255).type(torch.uint8).cpu().numpy()
        if loop_reverse:
            video = pack([video, video[::-1][1:-1]], "* c h w")[0]
        visualizations = {
            f"video/{name}": wandb.Video(video[None], fps=30, format="mp4")
        }

        try:
            wandb.log(visualizations)
        except Exception:
            # we could have a DummyLogger during dev runs for instance
            if isinstance(self.logger, LocalLogger):
                for key, value in visualizations.items():
                    tensor = value._prepare_video(value.data)
                    clip = ImageSequenceClip(list(tensor), fps=20)
                    dir = self.logger.log_path / key
                    dir.mkdir(exist_ok=True, parents=True)
                    clip.write_videofile(
                        str(dir / f"{self.global_step:0>6}.mp4"), logger=None
                    )
