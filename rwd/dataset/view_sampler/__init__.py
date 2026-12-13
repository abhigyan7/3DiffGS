from typing import Any

from ...utils.step_tracker import StepTracker
from ..data_types import Stage
from .view_sampler import ViewSampler
from .view_sampler_co3d import ViewSamplerCO3D, ViewSamplerCO3DCfg
from .view_sampler_co3d_eval import ViewSamplerCO3DEval, ViewSamplerCO3DEvalCfg

VIEW_SAMPLERS: dict[str, ViewSampler[Any]] = {
    "co3d": ViewSamplerCO3D,
    "co3d_eval": ViewSamplerCO3DEval,
}

ViewSamplerCfg = ViewSamplerCO3DCfg | ViewSamplerCO3DEvalCfg


def get_view_sampler(
    cfg: ViewSamplerCfg,
    stage: Stage,
    overfit: bool,
    step_tracker: StepTracker | None,
) -> ViewSampler[Any]:
    return VIEW_SAMPLERS[cfg.name](
        cfg,
        stage,
        overfit,
        step_tracker,
    )
