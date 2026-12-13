from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Generic, TypeVar

from jaxtyping import Float
from torch import Tensor, nn

from ...dataset.data_types import BatchedViews
from ..types import Gaussians

T = TypeVar("T")


@dataclass
class EncoderOutput:
    spatial_rays: Tensor
    gaussians: Gaussians


class Encoder(nn.Module, ABC, Generic[T]):
    cfg: T

    def __init__(self, cfg: T) -> None:
        super().__init__()
        self.cfg = cfg

    @abstractmethod
    def forward(
        self,
        context: BatchedViews,
        timestep: Float[Tensor, " batch"],
    ) -> EncoderOutput:
        pass
