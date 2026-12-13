from dataclasses import dataclass

import torch
import torch.nn.functional as F


@dataclass
class BaseLossCfg:
    enable: bool
    weight: float
    apply_from: int
    apply_until: int


@dataclass
class LPIPSLossCfg(BaseLossCfg):
    apply_at_timesteps_lower_than: int


@dataclass
class SSIMLossCfg(BaseLossCfg):
    apply_at_timesteps_lower_than: int


@dataclass
class NovelLossCfg(BaseLossCfg):
    p: float = 2.0


@dataclass
class RayLossCfg(BaseLossCfg):
    p: float = 2.0


@dataclass
class CouplingLossCfg(BaseLossCfg):
    pass


@dataclass
class RGBLossCfg(BaseLossCfg):
    p: float = 2.0


@dataclass
class GaussianMeanRegularizationCfg(BaseLossCfg):
    pass


@dataclass
class RayRGBLossCfg(BaseLossCfg):
    apply_at_timesteps_lower_than: int
    p: float
    downscale: int
    detach_gaussians: bool


@dataclass
class DepthSmoothnessLossCfg(BaseLossCfg):
    pass


@dataclass
class ScalesRegularizationCfg(BaseLossCfg):
    clamp_min: float


@dataclass
class WarpLossCfg(BaseLossCfg):
    pass


@dataclass
class LossCfg:
    lpips: LPIPSLossCfg
    ssim: SSIMLossCfg
    novel: NovelLossCfg
    ray: RayLossCfg
    coupling: CouplingLossCfg
    rgb: RGBLossCfg
    gmeanreg: GaussianMeanRegularizationCfg
    ray_rgb: RayRGBLossCfg
    depth_smoothness: DepthSmoothnessLossCfg
    scale_reg: ScalesRegularizationCfg
    warp: WarpLossCfg
    min_snr: bool
    snr_gamma: int = 5


def edge_aware_smoothness(gt_img, depth, reduce: bool = True):
    depth = 1 / depth.clamp_min(0.000001)
    depth = depth / torch.mean(depth, dim=[-2, -1], keepdim=True)

    d_dx = torch.abs(depth[..., :, :, :-1] - depth[..., :, :, 1:])
    d_dy = torch.abs(depth[..., :, :-1, :] - depth[..., :, 1:, :])

    i_dx = torch.mean(
        torch.abs(gt_img[..., :, :, :-1] - gt_img[..., :, :, 1:]), -3, keepdim=True
    ).mean(-3)
    i_dy = torch.mean(
        torch.abs(gt_img[..., :, :-1, :] - gt_img[..., :, 1:, :]), -3, keepdim=True
    ).mean(-3)

    d_dx *= torch.exp(-i_dx)
    d_dy *= torch.exp(-i_dy)

    errors = F.pad(d_dx, pad=(0, 1), mode="constant", value=0) + F.pad(
        d_dy, pad=(0, 0, 0, 1), mode="constant", value=0
    )
    if reduce:
        return errors.mean()
    return errors
