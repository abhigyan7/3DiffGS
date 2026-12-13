from dataclasses import dataclass
from typing import Literal, Optional

from jaxtyping import Float
from torch import Tensor

DepthRenderingMode = Literal[
    "depth",
    "none",
]


@dataclass
class RGBDecoderOutput:
    color: Float[Tensor, "batch view 3 height width"]
    depth: Optional[Float[Tensor, "batch view height width"]]
    alpha: Optional[Float[Tensor, "batch view 1 height width"]]
