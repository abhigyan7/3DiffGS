from dataclasses import dataclass
from typing import Any, Optional

from jaxtyping import Float
from torch import Tensor

from rwd.model.rgb_decoder.rgb_decoder_pose import RGBDecoderOutput
from rwd.model.types import Gaussians, PerspectiveCameras

from .diffuser import EncoderDiffusion, EncoderDiffusionCfg
from .encoder import Encoder, EncoderOutput

ENCODERS = {
    "diffusion": EncoderDiffusion,
}

EncoderCfg = EncoderDiffusionCfg


def get_encoder(cfg: EncoderCfg) -> Encoder:
    return ENCODERS[cfg.name](cfg)


@dataclass
class InferenceStepOutput:
    rays_x0: Float[Tensor, "B V Ndim H W"]
    rays_xt: Float[Tensor, "B V Ndim H W"]
    gaussians: Gaussians  # x0 gaussians
    t: int  # diffusion timestep
    renders: Optional[RGBDecoderOutput]
    structure: Float[Tensor, "B V D H W"]
    cameras: Optional[PerspectiveCameras]
    rays: Any  # `Rays`
    self_conditioning_renders: Optional[Tensor]


__all__ = [Encoder, EncoderOutput, EncoderCfg, get_encoder, InferenceStepOutput]
