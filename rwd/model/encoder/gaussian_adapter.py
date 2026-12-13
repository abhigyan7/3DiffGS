from dataclasses import dataclass
from typing import Optional

import torch
from einops import einsum, rearrange
from jaxtyping import Float
from torch import Tensor, nn

from ...utils.geometry import dehomogenize
from ..types import Gaussians


@dataclass
class GaussianAdapterCfg:
    gaussian_scale_min: float
    gaussian_scale_max: float
    sh_degree: int
    homogeneous: bool


class GaussianAdapter(nn.Module):
    cfg: GaussianAdapterCfg

    def __init__(self, cfg: GaussianAdapterCfg):
        super().__init__()
        self.cfg = cfg

        # Create a mask for the spherical harmonics coefficients. This ensures that at
        # initialization, the coefficients are biased towards having a large DC
        # component and small view-dependent components.
        self.register_buffer(
            "sh_mask",
            torch.ones((self.d_sh,), dtype=torch.float32),
            persistent=False,
        )
        for degree in range(1, self.cfg.sh_degree + 1):
            self.sh_mask[degree**2 : (degree + 1) ** 2] = 0.1 * 0.25**degree

    def forward(
        self,
        means: Float[Tensor, "b g d1"],
        raw_gaussians: Float[Tensor, "b g d2"],
        input_images: Optional[Tensor] = None,
        eps: float = 1e-8,
    ) -> Gaussians:
        with torch.autocast(enabled=False, device_type="cuda"):
            raw_gaussians = raw_gaussians.float()
            means = means.float()
            opacities, scales, rotations, sh = raw_gaussians.split(
                (1, 3, 4, 3 * self.d_sh), dim=-1
            )

            opacities = opacities.sigmoid()
            scales = (
                scales.sigmoid() * self.cfg.gaussian_scale_max
            ) + self.cfg.gaussian_scale_min

            if self.cfg.homogeneous:
                means = dehomogenize(means)

            # Normalize the quaternion features to yield a valid quaternion.
            rotations = rotations / (rotations.norm(dim=-1, keepdim=True) + eps)

            sh = rearrange(
                sh, "bv g (num_colors sh_deg) -> bv g num_colors sh_deg", num_colors=3
            )
            # [B, V, H*W, 3, 9]
            if input_images is not None:
                # [B, V, H*W, 1, 1, 3]
                imgs = rearrange(input_images, "b v c h w -> b v (h w) c")
                # init sh with input images
                sh[..., 0] = sh[..., 0] + RGB2SH(imgs)

            ret = Gaussians(
                means=means,
                harmonics=rearrange(sh, "... g n k -> ... g k n"),
                opacities=opacities,
                scales=scales,
                quaternions=rotations,
            )
            return ret

    def get_scale_multiplier(
        self,
        intrinsics: Float[Tensor, "*#batch 3 3"],
        pixel_size: Float[Tensor, "*#batch 2"],
        multiplier: float = 0.1,
    ) -> Float[Tensor, " *batch"]:
        xy_multipliers = multiplier * einsum(
            intrinsics[..., :2, :2].inverse(),
            pixel_size,
            "... i j, j -> ... i",
        )
        return xy_multipliers.sum(dim=-1)

    @property
    def d_sh(self) -> int:
        return (self.cfg.sh_degree + 1) ** 2

    @property
    def d_in(self) -> int:
        # opacity scale rotation sh
        return 1 + 3 + 4 + 3 * self.d_sh


def RGB2SH(rgb):
    C0 = 0.28209479177387814
    return (rgb - 0.5) / C0
