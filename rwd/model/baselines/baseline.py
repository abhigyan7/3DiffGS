from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Optional

from torch import Tensor, nn

from ...dataset.data_types import BatchedExample
from ..types import Gaussians, PerspectiveCameras
from ..rgb_decoder.rgb_decoder_pose import RGBDecoderOutput


@dataclass
class BaselineOutput:
    cameras: PerspectiveCameras
    gaussians: Optional[Gaussians]
    points: Optional[Tensor]
    renders: Optional[RGBDecoderOutput] = None


class Baseline(nn.Module, ABC):
    def __init__(self) -> None:
        nn.Module.__init__(self)

    @abstractmethod
    def forward(
        self,
        context: BatchedExample,
    ) -> BaselineOutput:
        pass
