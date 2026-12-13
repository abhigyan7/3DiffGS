import random
from dataclasses import dataclass
from typing import Callable

import numpy as np
import torch
from lightning.pytorch import LightningDataModule
from torch import Generator
from torch.utils.data import DataLoader, Dataset, IterableDataset

from ..utils.step_tracker import StepTracker
from . import DatasetCfgWrapper, get_dataset
from .data_types import Stage


def identity(x):
    return x


@dataclass
class DataLoaderCfg:
    batch_size: int
    num_workers: int
    persistent_workers: bool
    seed: int | None


@dataclass
class DataModuleCfg:
    train: DataLoaderCfg
    test: DataLoaderCfg
    val: DataLoaderCfg
    #  this ratio of the train set is used as val
    val_train_ratio: float


DatasetShim = Callable[[Dataset, Stage], Dataset]


def worker_init_fn(worker_id: int) -> None:
    random.seed(int(torch.utils.data.get_worker_info().seed) % (2**32 - 1))
    np.random.seed(int(torch.utils.data.get_worker_info().seed) % (2**32 - 1))


class DataModule(LightningDataModule):
    dataset_cfgs: list[DatasetCfgWrapper]
    data_module_cfg: DataModuleCfg
    step_tracker: StepTracker | None
    dataset_shim: DatasetShim
    global_rank: int

    def __init__(
        self,
        dataset_cfgs: list[DatasetCfgWrapper],
        data_module_cfg: DataModuleCfg,
        step_tracker: StepTracker | None = None,
        dataset_shim: DatasetShim = lambda dataset, _: dataset,
        global_rank: int = 0,
    ) -> None:
        super().__init__()
        self.dataset_cfgs = dataset_cfgs
        self.data_module_cfg = data_module_cfg
        self.step_tracker = step_tracker
        self.dataset_shim = dataset_shim
        self.global_rank = global_rank

    def get_persistent(self, loader_cfg: DataLoaderCfg) -> bool | None:
        return None if loader_cfg.num_workers == 0 else loader_cfg.persistent_workers

    def get_generator(self, loader_cfg: DataLoaderCfg) -> torch.Generator | None:
        if loader_cfg.seed is None:
            return None
        generator = Generator()
        generator.manual_seed(loader_cfg.seed + self.global_rank)
        return generator

    def train_dataloader(self):
        datasets = get_dataset(self.dataset_cfgs, "train", self.step_tracker)
        data_loaders = []
        for dataset in datasets:
            dataset = self.dataset_shim(dataset, "train")
            if self.data_module_cfg.val_train_ratio > 0:
                indices = list(range(len(dataset)))
                gen = np.random.default_rng(7777)
                gen.shuffle(indices)
                indices = indices[
                    int(self.data_module_cfg.val_train_ratio * len(dataset)) :
                ]
                dataset = torch.utils.data.Subset(dataset, indices)
            data_loaders.append(
                DataLoader(
                    dataset,
                    self.data_module_cfg.train.batch_size,
                    shuffle=not isinstance(dataset, IterableDataset),
                    num_workers=self.data_module_cfg.train.num_workers,
                    generator=self.get_generator(self.data_module_cfg.train),
                    worker_init_fn=worker_init_fn,
                    persistent_workers=self.get_persistent(self.data_module_cfg.train),
                    collate_fn=identity,
                )
            )
        return data_loaders if len(data_loaders) > 1 else data_loaders[0]

    def val_dataloader(self):
        datasets = get_dataset(self.dataset_cfgs, "val", self.step_tracker)
        data_loaders = []
        for dataset in datasets:
            dataset = self.dataset_shim(dataset, "val")
            if self.data_module_cfg.val_train_ratio > 0:
                indices = list(range(len(dataset)))
                gen = np.random.default_rng(7777)
                gen.shuffle(indices)
                indices = indices[
                    : int(self.data_module_cfg.val_train_ratio * len(dataset))
                ]
                dataset = torch.utils.data.Subset(dataset, indices)
            data_loaders.append(
                DataLoader(
                    dataset,
                    self.data_module_cfg.val.batch_size,
                    num_workers=self.data_module_cfg.val.num_workers,
                    generator=self.get_generator(self.data_module_cfg.val),
                    worker_init_fn=worker_init_fn,
                    persistent_workers=self.get_persistent(self.data_module_cfg.val),
                    collate_fn=identity,
                )
            )
        return data_loaders if len(data_loaders) > 1 else data_loaders[0]

    def test_dataloader(self):
        datasets = get_dataset(self.dataset_cfgs, "test", self.step_tracker)
        data_loaders = []
        for dataset in datasets:
            dataset = self.dataset_shim(dataset, "test")
            data_loaders.append(
                DataLoader(
                    dataset,
                    self.data_module_cfg.test.batch_size,
                    num_workers=self.data_module_cfg.test.num_workers,
                    generator=self.get_generator(self.data_module_cfg.test),
                    worker_init_fn=worker_init_fn,
                    persistent_workers=self.get_persistent(self.data_module_cfg.test),
                    collate_fn=identity,
                )
            )
        return data_loaders if len(data_loaders) > 1 else data_loaders[0]
