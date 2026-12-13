from dataclasses import fields

from torch.utils.data import Dataset

from ..utils.step_tracker import StepTracker
from .data_types import Stage
from .dataset_co3d import DatasetCO3D, DatasetCO3DCfg, DatasetCO3DCfgWrapper
from .view_sampler import get_view_sampler

DATASETS: dict[str, Dataset] = {
    "co3d": DatasetCO3D,
}

DatasetCfgWrapper = DatasetCO3DCfgWrapper
DatasetCfg = DatasetCO3DCfg


def get_dataset(
    cfgs: list[DatasetCfgWrapper],
    stage: Stage,
    step_tracker: StepTracker | None,
) -> list[Dataset]:
    datasets = []
    for cfg in cfgs:
        (field,) = fields(type(cfg))
        cfg: DatasetCfg = getattr(cfg, field.name)

        if stage == "train" or cfg.eval_view_sampler is None:
            view_sampler_cfg = cfg.view_sampler
        else:
            view_sampler_cfg = cfg.eval_view_sampler

        view_sampler = get_view_sampler(
            view_sampler_cfg,
            stage,
            cfg.overfit_to_scene is not None,
            step_tracker,
        )
        dataset = DATASETS[cfg.name](cfg, stage, view_sampler)
        datasets.append(dataset)

    return datasets
