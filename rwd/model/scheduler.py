from dataclasses import dataclass
from typing import Literal

import numpy as np
import torch
import torch.nn as nn
from jaxtyping import Float
from torch import Tensor


@dataclass
class NoiseSchedulerCfg:
    max_timesteps: float = 1000
    beta_start: float = 0.0001
    beta_end: float = 0.02
    cos_power: float = 2
    num_inference_steps: int = 100
    schedule_type: Literal["linear", "cosine", "scaled_linear"] = "linear"


class NoiseScheduler(nn.Module):
    def __init__(
        self,
        cfg: NoiseSchedulerCfg,
    ):
        super().__init__()
        self.max_timesteps = cfg.max_timesteps
        self.num_inference_steps = cfg.num_inference_steps
        self.beta_start = cfg.beta_start
        self.beta_end = cfg.beta_end
        self.cos_power = cfg.cos_power
        self.schedule_type = cfg.schedule_type

        if self.schedule_type == "linear":
            self.register_linear_schedule()
        elif self.schedule_type == "cosine":
            self.register_cosine_schedule(cfg.cos_power)
        elif self.schedule_type == "scaled_linear":
            self.register_scaled_linear_schedule()

        self.inference_timesteps = self.compute_inference_timesteps()

    def register_linear_schedule(self):
        # zero terminal SNR (https://arxiv.org/pdf/2305.08891)
        betas = torch.linspace(
            self.beta_start,
            self.beta_end,
            self.max_timesteps,
            dtype=torch.float32,
        )
        alphas = 1.0 - betas
        alphas_cumprod = torch.cumprod(alphas, dim=0)
        alphas_bar_sqrt = alphas_cumprod.sqrt()

        alphas_bar_sqrt_0 = alphas_bar_sqrt[0].clone()
        alphas_bar_sqrt_T = alphas_bar_sqrt[-1].clone()

        alphas_bar_sqrt -= alphas_bar_sqrt_T
        alphas_bar_sqrt *= alphas_bar_sqrt_0 / (alphas_bar_sqrt_0 - alphas_bar_sqrt_T)

        alphas_bar = alphas_bar_sqrt**2
        alphas = alphas_bar[1:] / alphas_bar[:-1]
        alphas = torch.cat([alphas_bar[0:1], alphas])
        betas = 1 - alphas

        self.register_buffer(
            "betas",
            betas,
        )
        self.register_buffer("alphas", 1.0 - self.betas)
        self.register_buffer("alphas_cumprod", torch.cumprod(self.alphas, dim=0))

        self.register_buffer("snr", alphas_bar / (1.0 - alphas_bar))

    def register_cosine_schedule(self, cos_power, s=0.008):
        timesteps = (
            torch.arange(self.max_timesteps + 1, dtype=torch.float64)
            / self.max_timesteps
        )
        alpha_bars = (timesteps + s) / (1 + s) * np.pi / 2
        alpha_bars = torch.cos(alpha_bars).pow(cos_power)
        alpha_bars = alpha_bars / alpha_bars[0]
        betas = 1 - alpha_bars[1:] / alpha_bars[:-1]
        betas = torch.clip(betas, min=0, max=0.999)
        alphas = 1.0 - betas

        self.register_buffer(
            "betas",
            betas.float(),
        )
        self.register_buffer("alphas", alphas.float())
        self.register_buffer("alphas_cumprod", torch.cumprod(alphas, dim=0).float())
        self.register_buffer("snr", (alpha_bars / (1.0 - alpha_bars)).float())

    def register_scaled_linear_schedule(self):
        self.register_buffer(
            "betas",
            torch.linspace(
                self.beta_start**0.5,
                self.beta_end**0.5,
                self.max_timesteps,
                dtype=torch.float32,
            )
            ** 2,
        )
        self.register_buffer("alphas", 1.0 - self.betas)
        self.register_buffer("alphas_cumprod", torch.cumprod(self.alphas, dim=0))

    def compute_inference_timesteps(
        self,
        num_inference_steps=None,
        num_train_steps=None,
        spacing_type: str = "linear",
    ):
        # based on diffusers's scheduling code
        if num_inference_steps is None:
            num_inference_steps = self.num_inference_steps
        if num_train_steps is None:
            num_train_steps = self.max_timesteps
        if spacing_type == "linear":
            timesteps = np.linspace(0, num_train_steps - 1, num_inference_steps)
        elif spacing_type == "quadratic":
            timesteps = (
                np.linspace(0, np.sqrt(num_train_steps - 1), num_inference_steps) ** 2
            )
        else:
            raise ValueError(
                f"Unsupported spacing_type: {spacing_type}. Use 'linear' or 'quadratic'."
            )
        timesteps = timesteps.round()[::-1].astype(int)
        return timesteps

    def forward_noise(
        self,
        x: Float[Tensor, "b ..."],
        t: Float[Tensor, "b ..."],
        zero_out_mask=None,
    ):
        """
        Applies forward diffusion (adds noise) to the input.
        If a mask is provided, the noise is only applied to the masked inputs.
        """
        t = t.reshape(-1, 1, 1, 1, 1)
        epsilon = torch.randn_like(x)

        alpha_bar = self.alphas_cumprod[t]
        x_noise = torch.sqrt(alpha_bar) * x + torch.sqrt(1 - alpha_bar) * epsilon

        if zero_out_mask is not None:
            x_noise = zero_out_mask * x_noise

        return x_noise, epsilon
