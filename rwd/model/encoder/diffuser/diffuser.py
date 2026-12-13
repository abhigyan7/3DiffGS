from dataclasses import dataclass
from typing import Literal, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F
from einops import rearrange, repeat
from jaxtyping import Float
from torch import Tensor
from torchvision import transforms

from rwd.dataset.data_types import BatchedExample, BatchedViews
from rwd.model.encoder.diffuser.blocks import ResidualFusionBlock, make_fusion_block
from rwd.model.encoder.diffuser.dit import DiT
from rwd.model.encoder.diffuser.feature_extractors import PretrainedVAE, SpatialDino
from rwd.model.encoder.gaussian_adapter import GaussianAdapter, GaussianAdapterCfg
from rwd.model.scheduler import NoiseScheduler, NoiseSchedulerCfg
from rwd.utils.geometry import dehomogenize_chw
from rwd.utils.misc import resize_images
from rwd.utils.rays_opencv import (
    cameras_to_rays_batch,
    intersect_skew_lines_plucker,
    rays_to_camera,
)

from ...types import Gaussians
from ..encoder import Encoder, EncoderOutput


# functional implementation
def nearest_neighbor_upsample(x: torch.Tensor, scale_factor: int):
    """Upsample {x} (NCHW) by scale factor {scale_factor} using nearest neighbor interpolation."""
    s = scale_factor
    return (
        x.reshape(*x.shape, 1, 1)
        .expand(*x.shape, s, s)
        .transpose(-2, -3)
        .reshape(*x.shape[:2], *(s * hw for hw in x.shape[2:]))
    )


class ProjectReadout(nn.Module):
    def __init__(self, in_features, start_index=1):
        super(ProjectReadout, self).__init__()
        self.start_index = start_index
        self.project = nn.Sequential(nn.Linear(2 * in_features, in_features), nn.GELU())

    def forward(self, x):
        readout = x[:, 0].unsqueeze(1).expand_as(x[:, self.start_index :])
        features = torch.cat((x[:, self.start_index :], readout), -1)

        return self.project(features)


@dataclass
class EncoderDiffusionCfg:
    name: Literal["diffusion"]
    depth: int
    width: int
    hidden_size: int
    P: int
    max_num_images: int
    num_heads: int
    mlp_ratio: float
    refinenet_feature_depth: int

    # inputs and outputs are (input_spatial_dim x input_spatial_dim)
    input_spatial_dim: int

    gaussian_regressor_channels: int

    freeze_encoder: bool
    feature_extractor: Literal["dino", "vae"]
    use_homogeneous: bool
    freeze_transformer: bool

    gaussian_adapter: GaussianAdapterCfg
    noise_scheduler: NoiseSchedulerCfg

    ray_endpoints_are_gaussian_means: bool

    self_condition_rgb: bool

    use_dpt: bool
    dpt_rays: bool

    regression: bool

    parameterization: Literal["origin_direction", "plucker"]


class EncoderDiffusion(Encoder[EncoderDiffusionCfg]):
    def __init__(
        self,
        cfg: EncoderDiffusionCfg,
    ):
        super().__init__(cfg)

        self.use_homogeneous = cfg.use_homogeneous

        self.ray_dim = 3
        if self.use_homogeneous:
            self.ray_dim += 1
        self.ray_dim *= 2

        self.width = cfg.width

        self.max_num_images = cfg.max_num_images

        if cfg.feature_extractor == "dino":
            self.feature_extractor = SpatialDino(
                freeze_weights=cfg.freeze_encoder,
                num_patches_x=cfg.width,
                num_patches_y=cfg.width,
                activation_hooks=True,
            )
            self.feature_dim = self.feature_extractor.feature_dim
        elif cfg.feature_extractor == "vae":
            self.feature_extractor = PretrainedVAE(
                freeze_weights=cfg.freeze_encoder,
                num_patches_x=cfg.width,
                num_patches_y=cfg.width,
            )
            self.feature_dim = self.feature_extractor.feature_dim
        else:
            raise Exception(f"Unknown feature extractor {cfg.feature_extractor=}")

        # image dino, ray embed, rgb shortcut embed
        self.input_dim = self.feature_dim * 3

        self.noise_scheduler = NoiseScheduler(cfg.noise_scheduler)

        if self.cfg.self_condition_rgb:
            self.input_dim += (
                self.feature_dim * 2
            )  # self coditioning image DINO and error shortcut features

        # predict gaussian parameters: scale, q, sh, opacity, offsets
        output_dim = self.ray_dim + self.cfg.gaussian_regressor_channels
        if not self.cfg.ray_endpoints_are_gaussian_means:
            output_dim += 4 if self.cfg.use_homogeneous else 3

        self.ray_predictor = DiT(
            in_channels=self.input_dim,
            out_channels=output_dim,
            width=cfg.width,
            depth=cfg.depth,
            hidden_size=cfg.hidden_size,
            max_num_images=cfg.max_num_images,
            P=cfg.P,
            num_heads=cfg.num_heads,
            mlp_ratio=cfg.mlp_ratio,
        )
        self.gaussian_adapter = GaussianAdapter(cfg.gaussian_adapter)

        if self.cfg.use_dpt and self.cfg.dpt_rays:
            self.input_conv = nn.Conv2d(
                self.ray_dim, self.feature_dim, kernel_size=14, stride=14, padding=1
            )
        else:
            self.input_conv = nn.Linear(self.ray_dim, self.feature_dim)

        self.rgb_shortcut_conv = nn.Conv2d(
            3, self.feature_dim, kernel_size=14, stride=14, padding=1
        )
        if self.cfg.self_condition_rgb:
            self.self_conditioning_error_shortcut_conv = nn.Conv2d(
                3, self.feature_dim, kernel_size=14, stride=14, padding=1
            )

        if cfg.freeze_transformer:
            self.ray_predictor.requires_grad_(False)
            self.input_conv.requires_grad_(False)
            self.rgb_shortcut_conv.requires_grad_(False)
            self.self_conditioning_error_shortcut_conv.requires_grad_(False)

        self.IMAGENET_DEFAULT_MEAN = torch.nn.Buffer(
            torch.tensor((0.485, 0.456, 0.406))
        )
        self.IMAGENET_DEFAULT_STD = torch.nn.Buffer(torch.tensor((0.229, 0.224, 0.225)))
        self.normalize_images = transforms.Normalize(
            mean=self.IMAGENET_DEFAULT_MEAN,
            std=self.IMAGENET_DEFAULT_STD,
        )

        # concat(img, features)
        in_channels = 3 + self.cfg.gaussian_regressor_channels
        num_gaussian_parameters = self.gaussian_adapter.d_in
        self.gaussian_head = nn.Sequential(
            nn.Conv2d(in_channels, num_gaussian_parameters, 3, padding="same"),
            nn.GELU(),
            nn.Conv2d(
                num_gaussian_parameters, num_gaussian_parameters, 3, 1, padding="same"
            ),
        )

        # init scale (first dim is opacity)
        nn.init.zeros_(self.gaussian_head[-1].weight[1:4])

        if self.cfg.use_dpt:
            # Fusion blocks
            self.f = cfg.refinenet_feature_depth

            self.dino_dit_fusion_blocks = nn.ModuleList(
                [
                    ResidualFusionBlock(
                        dino_dim=self.feature_extractor.feature_dim,
                        dit_dim=self.ray_predictor.hidden_size,
                        out_dim=self.f,
                    )
                    for _ in range(4)
                ]
            )

            self.refine_layers = nn.ModuleList(
                [
                    make_fusion_block(
                        self.f, use_bn=False, use_ln=False, dpt_time=True, resolution=16
                    ),
                    make_fusion_block(
                        self.f, use_bn=False, use_ln=False, dpt_time=True, resolution=32
                    ),
                    make_fusion_block(
                        self.f, use_bn=False, use_ln=False, dpt_time=True, resolution=64
                    ),
                    make_fusion_block(
                        self.f,
                        use_bn=False,
                        use_ln=False,
                        dpt_time=True,
                        resolution=128,
                    ),
                ]
            )

            self.output_conv = nn.Sequential(
                nn.Conv2d(
                    self.f,
                    self.f // 2,
                    kernel_size=3,
                    stride=1,
                    padding=1,
                    padding_mode="replicate",
                ),
                nn.LeakyReLU(),
                nn.Conv2d(
                    self.f // 2,
                    32,
                    kernel_size=3,
                    stride=1,
                    padding=1,
                    padding_mode="replicate",
                ),
                nn.LeakyReLU(),
                nn.Conv2d(32, output_dim, kernel_size=1, stride=1, padding=0),
                nn.Identity(),
            )

            self.project_opers = nn.ModuleList(
                [
                    ProjectReadout(in_features=self.feature_extractor.feature_dim),
                    ProjectReadout(in_features=self.feature_extractor.feature_dim),
                    ProjectReadout(in_features=self.feature_extractor.feature_dim),
                    ProjectReadout(in_features=self.feature_extractor.feature_dim),
                ]
            )

    def call_eval_on_dit(self):
        self.ray_predictor.eval()
        self.input_conv.eval()
        self.rgb_shortcut_conv.eval()
        self.self_conditioning_error_shortcut_conv.eval()

    def forward(
        self,
        images: Float[Tensor, "B N 3 H W"],
        rays: Optional[Float[Tensor, "B N 6 H W"]],
        t: Float[Tensor, "B"],
        multiview_unconditional=False,
        self_conditioning_images: Optional[Tensor] = None,
        ablate_images: bool = False,
    ) -> tuple[Tensor, Gaussians]:

        if self.cfg.freeze_transformer:
            self.call_eval_on_dit()

        if self.cfg.freeze_encoder:
            self.feature_extractor.eval()

        if self.cfg.self_condition_rgb and (self_conditioning_images is not None):
            # do this here because feature_extractor stores intermediates from the
            # latest forward pass, which we need to be the images one
            self_conditioning_images = self.normalize_images(self_conditioning_images)
            self_conditioning_features = self.feature_extractor(
                self_conditioning_images, autoresize=True
            )

        images = self.normalize_images(images)
        features = self.feature_extractor(images)
        if ablate_images:
            assert self.cfg.self_condition_rgb
            assert self_conditioning_images is not None
            features *= 0.0

        # DOWNSAMPLE RAYS
        B, N, *_ = rays.shape

        rays = rearrange(rays, "B V C H W -> (B V) C H W")
        if self.cfg.use_dpt and self.cfg.dpt_rays:
            ray_repr = self.input_conv(rays)
        else:
            rays = rearrange(rays, "BV C H W -> BV H W C")
        ray_repr = self.input_conv(rays)
        ray_repr = rearrange(ray_repr, "(B N) H W C -> B N C H W", B=B)

        rgb_shortcut_repr = self.rgb_shortcut_conv(
            rearrange(images, "B N C H W -> (B N) C H W")
        )
        rgb_shortcut_repr = rearrange(
            rgb_shortcut_repr,
            "(B N) ... -> B N ...",
            B=B,
        )

        scene_features = [features, ray_repr, rgb_shortcut_repr]

        if self.cfg.self_condition_rgb:
            if self_conditioning_images is None:
                self_conditioning_features = torch.zeros_like(features)
                self_conditioning_images = torch.zeros_like(images)

            scene_features.append(self_conditioning_features)

            self_conditioning_error = images - self_conditioning_images
            self_conditioning_error_shortcut_features = (
                self.self_conditioning_error_shortcut_conv(
                    rearrange(self_conditioning_error, "B N ... -> (B N) ...")
                )
            )
            self_conditioning_error_shortcut_features = rearrange(
                self_conditioning_error_shortcut_features, "(B N) ... -> B N ...", B=B
            )
            scene_features.append(self_conditioning_error_shortcut_features)

        scene_features = torch.cat(scene_features, dim=2)

        # DIT FORWARD PASS
        output, activations = self.ray_predictor(
            scene_features,
            t,
            return_dpt_activations=True,
        )
        output = rearrange(output, "B V d h w -> (B V) d h w")
        if not self.cfg.dpt_rays:
            rays_pred = output[..., : self.ray_dim, :, :]

        if self.cfg.use_dpt:
            fused_features = []
            dino_feature_layers = [2, 5, 8, 11]
            for i in range(4):
                name = f"encoder{dino_feature_layers[i]}"
                dino_features = self.feature_extractor.activations[name]
                transformer_features = activations[i]
                fused = self.dino_dit_fusion_blocks[i](
                    dino_features, transformer_features
                )

                fused = F.interpolate(
                    fused,
                    size=(14, 14),
                    mode="bicubic",
                    align_corners=False,
                )
                fused_features.append(fused)

            # UPSAMPLE ACTIVATIONS
            for i, act in enumerate(fused_features):
                k = 3 - i
                fused_features[i] = F.interpolate(
                    act,
                    scale_factor=2**k,
                    mode="bilinear",
                    align_corners=False,
                )

            # RESHAPE TIMESTEPS
            if t.shape[0] == B:
                t = t.unsqueeze(-1).repeat((1, N)).reshape(B * N)
            elif t.shape[0] == 1 and B > 1:
                t = t.repeat((B * N))
            else:
                assert False

            path_4 = self.refine_layers[0](fused_features[-1], t=t)
            path_3 = self.refine_layers[1](path_4, activation=fused_features[-2], t=t)
            path_2 = self.refine_layers[2](path_3, activation=fused_features[-3], t=t)
            # path_1 = self.refine_layers[3](path_2, activation=fused_features[-4], t=t)
            output = self.output_conv(path_2)

        shortcut_images = rearrange(images, "B N C H W -> (B N) C H W")
        if shortcut_images.shape[-2:] != output.shape[-2:]:
            shortcut_images = F.interpolate(
                shortcut_images,
                output.shape[-2:],
                mode="bilinear",
                align_corners=False,
            ).detach()

        gaussian_features = output[..., self.ray_dim :, :, :]
        if self.cfg.dpt_rays:
            rays_pred = output[..., : self.ray_dim, :, :]

        if self.cfg.ray_endpoints_are_gaussian_means:
            if self.use_homogeneous:
                means = rays_pred[..., 4:8, :, :]
            else:
                means = rays_pred[..., 3:6, :, :]
        else:
            means_dim = 4 if self.cfg.use_homogeneous else 3
            means = gaussian_features[..., -means_dim:, :, :]
            gaussian_features = gaussian_features[..., :-means_dim, :, :]

        gaussian_features = torch.cat([shortcut_images, gaussian_features], dim=-3)
        gaussians = self.gaussian_head(gaussian_features)

        gaussians = rearrange(gaussians, "(B V) r h w -> B (V h w) r", B=B)
        means = rearrange(means, "(B v) ndim h w -> B (v h w) ndim", B=B)

        gaussians = self.gaussian_adapter.forward(
            means=means,
            raw_gaussians=gaussians,
            # input_images=images if self.additional_cfg['init_sh_input_img'] else None,
        )
        rays_pred = rearrange(rays_pred, "(B V) ... -> B V ...", B=B)
        return EncoderOutput(rays_pred, gaussians)

    @torch.autocast(device_type="cuda", enabled=False)
    def data_shim(self, batch: BatchedExample) -> BatchedExample:
        """These functions are impure. Don't depend on them."""

        def input_shim_view(views: BatchedViews, homogeneous: bool) -> BatchedViews:
            depth_cameras = views["cameras"].clone()
            if depth_cameras.width != self.cfg.input_spatial_dim:
                s = self.cfg.input_spatial_dim
                depth_cameras = depth_cameras.scale_to_size(s, s)
                depths = views["depth"]
                if depths is not None:
                    depths = resize_images(depths, height=s, width=s, mode="nearest")
            rays = cameras_to_rays_batch(
                cameras=depth_cameras,
                num_patches_x=depth_cameras.width,
                num_patches_y=depth_cameras.height,
                depths=depths,
                mode="segment",
            )
            views["structure_rays"] = rays.to_spatial(use_homogeneous=homogeneous)

            rays = cameras_to_rays_batch(
                cameras=depth_cameras,
                num_patches_x=depth_cameras.width,
                num_patches_y=depth_cameras.height,
                depths=None,
                mode="segment",
            )

            match self.cfg.parameterization:
                case "origin_direction":
                    rays = rays.to_point_direction()
                case "plucker":
                    rays = rays.to_plucker()
                case _parameterization:
                    raise ValueError(
                        f"Invalid ray parameterization {_parameterization}"
                    )
            views["camera_rays"] = rays.to_spatial(use_homogeneous=homogeneous)

            n_gs_sqrt = 112 if self.cfg.use_dpt else 16
            depth_cameras = depth_cameras.scale_to_size(n_gs_sqrt, n_gs_sqrt)
            rays = cameras_to_rays_batch(
                cameras=depth_cameras,
                num_patches_x=n_gs_sqrt,
                num_patches_y=n_gs_sqrt,
                depths=None,
                mode="segment",
            ).normalize_direction()
            views["gs_rays"] = rays.to_spatial(use_homogeneous=False)
            return views

        batch["context"] = input_shim_view(
            batch["context"], homogeneous=self.cfg.use_homogeneous
        )
        if batch["target"] is not None:
            batch["target"] = input_shim_view(
                batch["target"], homogeneous=self.cfg.use_homogeneous
            )
        if batch["novel"] is not None:
            batch["novel"] = input_shim_view(
                batch["novel"], homogeneous=self.cfg.use_homogeneous
            )
        return batch

    def rays_to_cameras(self, rays: torch.Tensor, img_size: int):
        if self.cfg.use_homogeneous:
            r1 = dehomogenize_chw(rays[..., :4, :, :])
            r2 = dehomogenize_chw(rays[..., 4:, :, :])
        else:
            r1 = rays[..., :3, :, :]
            r2 = rays[..., 3:, :, :]
        r1 = rearrange(r1, "... C H W -> ... H W C")
        r2 = rearrange(r2, "... C H W -> ... H W C")

        match self.cfg.parameterization:
            case "origin_direction":
                return rays_to_camera(origin=r1, directions=r2, image_size=img_size)
            case "plucker":
                *_, H, W, _ = r1.shape
                directions = rearrange(r1, "... H W C -> ... (H W) C")
                moments = rearrange(r2, "... H W C -> ... (H W) C")
                origins, normalized_directions = intersect_skew_lines_plucker(
                    directions=directions,
                    moments=moments,
                )
                normalized_directions = rearrange(
                    normalized_directions, "... (H W) C -> ... H W C", H=H
                )
                origins = repeat(origins, "... C -> ... H W C", H=H, W=W)
                return rays_to_camera(
                    origin=origins,
                    directions=normalized_directions,
                    image_size=img_size,
                )
            case _parameterization:
                raise ValueError(_parameterization)
