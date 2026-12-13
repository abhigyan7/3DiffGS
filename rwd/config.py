from dataclasses import dataclass
from pathlib import Path
from typing import Literal, Type, TypeVar

from dacite import Config, UnexpectedDataError, from_dict
from omegaconf import DictConfig, OmegaConf

from .dataset import DatasetCfgWrapper
from .dataset.data_module import DataModuleCfg
from .loss import LossCfg
from .model.encoder import EncoderCfg
from .model.model_wrapper import OptimizerCfg, TestCfg, TrainCfg
from .model.rgb_decoder.rgb_decoder_pose import RGBDecoderPoseCfg

LAST_CKPT = Literal["last"]


@dataclass
class CheckpointingCfg:
    load: None | LAST_CKPT | Path
    every_n_train_steps: int
    save_top_k: int
    save_weights_only: bool
    load_weights_only: bool
    load_dense_from_sparse: bool


@dataclass
class ModelCfg:
    encoder: EncoderCfg
    pose_renderer: RGBDecoderPoseCfg


PRECISION_INPUT_STR = Literal[
    "bf16-mixed",
    "16-mixed",
]


@dataclass
class TrainerCfg:
    max_steps: int
    val_check_interval: int | float | None
    gradient_clip_val: int | float | None
    num_nodes: int
    num_val_batches: int | None
    accumulate_grad_batches: int
    precision: PRECISION_INPUT_STR | None


@dataclass
class WandbConfig:
    project: str
    mode: Literal["online", "offline", "disabled"] | None
    name: str
    id: str | None
    tags: list[str] | None


@dataclass
class RootCfg:
    wandb: WandbConfig
    mode: Literal["train", "test", "dev", "predict"]
    dataset: list[DatasetCfgWrapper]
    data_loader: DataModuleCfg
    model: ModelCfg
    optimizer: OptimizerCfg
    checkpointing: CheckpointingCfg
    trainer: TrainerCfg
    loss: LossCfg
    test: TestCfg
    train: TrainCfg
    seed: int


TYPE_HOOKS = {
    Path: Path,
}


T = TypeVar("T")


def load_typed_config(
    cfg: DictConfig,
    data_class: Type[T],
    extra_type_hooks: dict = {},
) -> T:
    try:
        return from_dict(
            data_class,
            OmegaConf.to_container(cfg, resolve=True),
            config=Config(type_hooks={**TYPE_HOOKS, **extra_type_hooks}, strict=True),
        )
    except UnexpectedDataError as e:
        print(OmegaConf.to_yaml(cfg))
        raise e


def separate_dataset_cfg_wrappers(joined: dict) -> list[DatasetCfgWrapper]:
    # The dummy allows the union to be converted.
    @dataclass
    class Dummy:
        dummy: DatasetCfgWrapper

    return [
        load_typed_config(DictConfig({"dummy": {k: v}}), Dummy).dummy
        for k, v in joined.items()
    ]


def load_typed_root_config(cfg: DictConfig) -> RootCfg:
    return load_typed_config(
        cfg,
        RootCfg,
        {
            list[DatasetCfgWrapper]: separate_dataset_cfg_wrappers,
        },
    )
