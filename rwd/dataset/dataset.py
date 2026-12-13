from dataclasses import dataclass

from .view_sampler import ViewSamplerCfg


@dataclass
class DatasetCfgCommon:
    image_size: list[int]
    depth_size: list[int]
    background_color: list[float]
    # cameras_are_circular: bool
    overfit_to_scene: str | None
    view_sampler: ViewSamplerCfg
    eval_view_sampler: ViewSamplerCfg | None
