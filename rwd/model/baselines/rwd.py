from pathlib import Path

import omegaconf
import torch

from rwd.config import load_typed_root_config
from rwd.dataset.data_types import BatchedExample
from rwd.model.encoder import get_encoder
from rwd.model.model_wrapper import ModelWrapper
from rwd.utils.rays_opencv import (
    cameras_unproject_points,
)

from .baseline import Baseline, BaselineOutput


class BaselineRWD(Baseline):
    def __init__(self, path: Path, device: str, ckpt_path: Path):
        super().__init__()

        config_path = path / ".hydra/config.yaml"
        cfg = omegaconf.OmegaConf.load(config_path)
        self.cfg = load_typed_root_config(cfg)
        self.device = device
        self.encoder = get_encoder(self.cfg.model.encoder).to(self.device)

        ckpt: dict[str, torch.tensor] = torch.load(ckpt_path, map_location=self.device)[
            "state_dict"
        ]
        ckpt = {k.partition("encoder.")[2]: v for k, v in ckpt.items()}
        self.encoder.load_state_dict(ckpt, strict=True)
        self.encoder.eval()
        self.model_wrapper = ModelWrapper(
            self.cfg.optimizer,
            self.cfg.test,
            self.cfg.train,
            self.encoder,
            self.cfg.loss,
            self.cfg.model.pose_renderer,
            None,
        ).to(self.device)
        self.model_wrapper.setup("test")
        self.model = self.model_wrapper.encoder

    @torch.no_grad()
    def forward(self, batch: BatchedExample) -> BaselineOutput:
        preds = self.model_wrapper.predict_single_camera(batch, render=True)

        H, W = preds.cameras.height, preds.cameras.width
        pred_depths = preds.renders.depth
        pred_points = cameras_unproject_points(
            preds.cameras,
            H,
            W,
            pred_depths,
        )

        return BaselineOutput(
            preds.cameras, gaussians=preds.gaussians, points=pred_points
        )
