import matplotlib

matplotlib.use("Agg")

import os
from pathlib import Path

import hydra
import torch
from colorama import Fore
from einops import repeat
from lightning.pytorch import Trainer
from lightning.pytorch.callbacks import (
    LearningRateMonitor,
    ModelCheckpoint,
    ModelSummary,
)
from lightning.pytorch.loggers.wandb import WandbLogger
from omegaconf import DictConfig, OmegaConf
from torch.utils.data import DataLoader, Subset

import wandb
from rwd.config import load_typed_root_config

# with install_import_hook(
#     ("src",),
#     ("beartype", "beartype"),
# ):
from rwd.dataset.data_module import DataModule
from rwd.model.encoder import get_encoder
from rwd.model.model_wrapper import ModelWrapper
from rwd.utils.local_logger import LocalLogger
from rwd.utils.step_tracker import StepTracker


def cyan(text: str) -> str:
    return f"{Fore.CYAN}{text}{Fore.RESET}"


props = torch.cuda.get_device_properties(0)
# for GPUs with less than 9GB VRAM, we limit
# the fraction of the VRAM that torch can allocate
if props.total_memory <= 9 * 1024**3:
    frac = 0.85
else:
    frac = 0.95

torch.cuda.set_per_process_memory_fraction(frac)
print("Using memory fraction:", frac)


@hydra.main(
    config_path="../conf",
    config_name="main",
    version_base=None,
)
def train(cfg_dict: DictConfig):
    print(OmegaConf.to_yaml(cfg_dict))
    cfg = load_typed_root_config(cfg_dict)

    # Set up the output directory.
    output_dir = Path(
        hydra.core.hydra_config.HydraConfig.get()["runtime"]["output_dir"]
    )
    print(cyan(f"Saving outputs to {output_dir}."))

    # Set up logging with wandb.
    callbacks = []

    # Get the Slurm job ID from enviroment variable
    slurm_job_id = os.environ.get("SLURM_JOB_ID", "unknown")
    tags = [] if cfg.wandb.tags is None else cfg.wandb.tags
    tags += [f"job_id={slurm_job_id}"] if slurm_job_id != "unknown" else []
    if cfg.wandb.mode != "disabled":
        logger = WandbLogger(
            project=cfg.wandb.project,
            mode=cfg.wandb.mode,
            name=f"{cfg.wandb.name} ({output_dir.name})",
            tags=tags,
            log_model=False,
            save_dir=output_dir,
            notes=str(output_dir),
            config=OmegaConf.to_container(cfg_dict),
            id=cfg.wandb.id,
            resume="must" if cfg.wandb.id is not None else None,
        )
        callbacks.append(LearningRateMonitor("step", True))

        # On rank != 0, wandb.run is None.
        if wandb.run is not None:
            wandb.run.log_code("rwd")
    else:
        logger = LocalLogger(output_dir)

    # Set up checkpointing.
    callbacks.append(
        ModelCheckpoint(
            output_dir / "checkpoints",
            every_n_train_steps=cfg.checkpointing.every_n_train_steps,
            save_top_k=cfg.checkpointing.save_top_k,
            save_weights_only=cfg.checkpointing.save_weights_only,
            monitor="info/global_step",
            mode="max",
            save_last="link",
            save_on_exception=cfg.wandb.mode == "online",
            save_on_train_epoch_end=False,
        )
    )
    callbacks[-1].CHECKPOINT_EQUALS_CHAR = "_"

    callbacks.append(
        ModelSummary(
            max_depth=2,
        )
    )

    # This allows the current step to be shared with the data loader processes.
    step_tracker = StepTracker()

    trainer = Trainer(
        max_epochs=None,
        precision=cfg.trainer.precision,
        num_nodes=cfg.trainer.num_nodes,
        accelerator="gpu",
        logger=logger,
        devices="auto",
        strategy=(
            "ddp_find_unused_parameters_true"
            if torch.cuda.device_count() > 1
            else "auto"
        ),
        callbacks=callbacks,
        val_check_interval=cfg.trainer.val_check_interval,
        check_val_every_n_epoch=None,
        limit_val_batches=cfg.trainer.num_val_batches,
        gradient_clip_val=cfg.trainer.gradient_clip_val,
        max_steps=cfg.trainer.max_steps,
        # plugins=[SLURMEnvironment(requeue_signal=signal.SIGUSR1)],  # Uncomment for SLURM auto resubmission.
        fast_dev_run=cfg.mode == "dev",
        accumulate_grad_batches=cfg.trainer.accumulate_grad_batches,
        num_sanity_val_steps=0 if cfg.wandb.mode != "online" else None,
        # profiler = AdvancedProfiler(dirpath='profiler', filename='profiler_file')
        # enable_progress_bar=False,
        # detect_anomaly=True,
    )
    torch.manual_seed(cfg_dict.seed + trainer.global_rank)
    torch.set_float32_matmul_precision("high")

    encoder = get_encoder(cfg.model.encoder)

    # Load the encoder weights.
    if cfg.checkpointing.load is not None and cfg.checkpointing.load_weights_only:
        weight_path = cfg.checkpointing.load
        ckpt_weights = torch.load(weight_path, map_location="cpu")["state_dict"]
        ckpt_weights = {k.partition("encoder.")[2]: v for k, v in ckpt_weights.items()}

        if cfg.checkpointing.load_dense_from_sparse:
            if cfg.model.encoder.dpt_rays:
                print("Initializing dense input conv from linear weights")
                input_conv_weight = (
                    repeat(
                        ckpt_weights["input_conv.weight"],
                        "dino_dim ray_dim -> dino_dim ray_dim h w",
                        h=14,
                        w=14,
                    )
                    / 224.0
                )
                input_conv_bias = ckpt_weights["input_conv.bias"]
                encoder.input_conv.weight.data = input_conv_weight
                encoder.input_conv.bias.data = input_conv_bias

                ckpt_weights["input_conv.weight"] = input_conv_weight
                ckpt_weights["input_conv.bias"] = input_conv_bias

            print("Making gaussian head initialize from random")
            keys_to_delete = []
            for key in ckpt_weights.keys():
                if "gaussian_head" in key:
                    keys_to_delete.append(key)
            print(f"{keys_to_delete=}")
            for key in keys_to_delete:
                del ckpt_weights[key]

        missing_keys, unexpected_keys = encoder.load_state_dict(
            ckpt_weights, strict=False
        )
        print(f"{missing_keys=}")
        print(f"{unexpected_keys=}")

    model_wrapper = ModelWrapper(
        cfg.optimizer,
        cfg.test,
        cfg.train,
        encoder,
        cfg.loss,
        cfg.model.pose_renderer,
        step_tracker,
    )
    data_module = DataModule(
        cfg.dataset,
        cfg.data_loader,
        step_tracker,
        global_rank=trainer.global_rank,
    )

    if cfg.mode == "train" and cfg.checkpointing.load_weights_only:
        # this prevents lightning from loading training state
        # so that we can train starting from step 0 but with weights
        # initialized from `cfg.checkpointing.load`
        checkpoint_path = None
    else:
        checkpoint_path = cfg.checkpointing.load

    if cfg.mode == "train":
        # torch.cuda.memory._record_memory_history(max_entries=100000)
        trainer.fit(model_wrapper, datamodule=data_module, ckpt_path=checkpoint_path)
        # torch.cuda.memory._dump_snapshot('test.pkl')
        # torch.cuda.memory._record_memory_history(enabled=None)
    elif cfg.mode == "test":
        trainer.test(
            model_wrapper,
            datamodule=data_module,
            ckpt_path=checkpoint_path,
        )
    elif cfg.mode == "predict":
        test_dataset = data_module.test_dataloader().dataset
        target_idx = [cfg.test.rerun_visualization_index]
        dataset = Subset(test_dataset, target_idx)
        dataloader = DataLoader(dataset, batch_size=1, collate_fn=lambda x: x)
        model_wrapper.rerun_visualization = True
        trainer.predict(
            model_wrapper, dataloaders=dataloader, ckpt_path=checkpoint_path
        )


if __name__ == "__main__":
    train()
