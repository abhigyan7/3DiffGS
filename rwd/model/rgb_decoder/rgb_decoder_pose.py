from dataclasses import dataclass

import torch
from einops import rearrange
from gsplat import rasterization
from jaxtyping import Float
from torch import Tensor

from ..types import Gaussians, PerspectiveCameras
from .common import DepthRenderingMode, RGBDecoderOutput

@dataclass
class RGBDecoderPoseCfg:
    background_color: list[float]
    sh_degree: int | None


class RGBDecoderPose(torch.nn.Module):
    """
    This decoder rasterizes from ground truth poses.
    """

    background_color: Float[Tensor, "3"]

    def __init__(
        self,
        cfg: RGBDecoderPoseCfg,
    ) -> None:
        super().__init__()
        self.register_buffer(
            "background_color",
            torch.tensor(cfg.background_color, dtype=torch.float32),
            persistent=False,
        )
        self.cfg = cfg

    @torch.autocast(device_type="cuda", enabled=False)
    def forward(
        self,
        gaussians: Gaussians,
        cameras: PerspectiveCameras,
        depth_mode: DepthRenderingMode = "none",
        detach_means: bool = False,
    ) -> RGBDecoderOutput:
        if depth_mode not in {"none", "depth"}:
            raise NotImplementedError(f"gsplat decoder does not support {depth_mode=}")

        b, _ = cameras.shape
        colors = []
        depths = []
        alphas = []
        for i in range(b):
            means = gaussians.means[i].detach() if detach_means else gaussians.means[i]
            color, alpha, _ = rasterization(
                means=means,
                covars=None,
                quats=gaussians.quaternions[i],
                scales=gaussians.scales[i],
                opacities=gaussians.opacities[i].squeeze(-1),
                colors=gaussians.harmonics[i],
                viewmats=cameras.extrinsics[i],
                Ks=cameras.intrinsics[i],
                width=cameras[i].width,
                height=cameras[i].height,
                sh_degree=self.cfg.sh_degree,
                packed=False,
                render_mode="RGB" if depth_mode == "none" else "RGB+ED",
            )
            if depth_mode == "depth":
                depths.append(color[..., -1])
                color = color[..., :-1]
            colors.append(color)
            alphas.append(alpha)
        colors = torch.stack(colors)
        alphas = torch.stack(alphas)
        if depth_mode != "none":
            depths = torch.stack(depths)
        else:
            depths = None

        return RGBDecoderOutput(
            rearrange(colors, "... H W C -> ... C H W"),
            depths,
            rearrange(alphas, "... H W C -> ... C H W"),
        )
