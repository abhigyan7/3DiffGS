from typing import Literal

import matplotlib.axes
import matplotlib.figure
import matplotlib.pyplot as plt
import matplotlib.text
import numpy as np
import torch
from einops import rearrange
from torch import Tensor

from rwd.dataset.data_types import BatchedViews
from rwd.model.encoder import InferenceStepOutput
from rwd.utils.geometry import dehomogenize_chw, minmax_normalize
from rwd.utils.misc import clean_figure
from rwd.utils.rays_opencv import (
    RayMode,
)
from rwd.utils.visualization import plot_to_image

type PlotQuantity = Literal["r1", "r2", "render"]

cmap = plt.get_cmap("hsv")


def denormalize_for_vis(img: Tensor):
    return img.detach().cpu().numpy()


subfig_titles: dict[RayMode, dict[str, str]] = {
    "plucker": {
        "r1": "direction",
        "r2": "moments",
        "render": "render",
    },
    "ray": {
        "r1": "origin",
        "r2": "direction",
        "render": "render",
    },
    "segment": {
        "r1": "origin",
        "r2": "endpoint",
        "render": "render",
    },
}


class ReverseDiffusionVisualization:
    def __init__(
        self,
        V: int,
        visualize_images: bool,
        visualize_rays: bool,
        ts: list[int],
        suptitles: list[str],
        input_spatial_dim: int,
        ray_mode: RayMode,
    ):
        self.V = V
        self.ts = ts
        self.input_spatial_dim = input_spatial_dim
        self.visualize_images = visualize_images
        self.visualize_rays = visualize_rays
        self.ray_mode = ray_mode

        self.black = np.zeros((100, 100), dtype=np.float32)
        self.time_index = 0
        num_subfigs = 0
        fig_height = 2
        if visualize_images:
            num_subfigs += 1
            fig_height += 1
        if visualize_rays:
            num_subfigs += 2
            fig_height += 2

        self.per_view_figs: list[matplotlib.figure.Figure] = []
        self.axes: list[dict[PlotQuantity, list[matplotlib.axes.Axes]]] = []
        for v in range(V):
            fig = plt.figure(layout="constrained")
            fig.set_size_inches(12, fig_height)
            fig.suptitle(suptitles[v])
            fig.patch.set_linewidth(2)
            fig.patch.set_edgecolor("k")
            self.per_view_figs.append(fig)
            _subfigs = fig.subfigures(num_subfigs, 1, squeeze=False)
            subfigs: dict[PlotQuantity, matplotlib.figure.SubFigure] = dict()
            i = iter(range(num_subfigs))
            if visualize_rays:
                subfigs["r1"] = _subfigs[next(i)][0]
                subfigs["r2"] = _subfigs[next(i)][0]
            if visualize_images:
                subfigs["render"] = _subfigs[next(i)][0]
            imshows: dict[PlotQuantity, list[matplotlib.axes.Axes]] = {}
            for k, subfig in subfigs.items():
                # all the intermediate steps + GT + initial noise
                imshows[k] = subfig.subplots(1, len(ts) + 2)  # , sharey=True)
                subfig.suptitle(subfig_titles[self.ray_mode][k])
                for imshow in imshows[k]:
                    for s in ["bottom", "top", "left", "right"]:
                        imshow.spines[s].set_linewidth(1)
                    imshow.set_xticks([])
                    imshow.set_yticks([])
                    imshow.axis("off")

            first_plot_quantity = next(iter(subfigs))
            imshows[first_plot_quantity][0].set_title("Noise")
            imshows[first_plot_quantity][-1].set_title("GT")
            for i, imshow in enumerate(imshows[first_plot_quantity][1:-1]):
                imshow.set_title(f"t={ts[i]}")
            self.axes.append(imshows)

    @torch.no_grad()
    def insert_data(self, inference_output: InferenceStepOutput):

        if int(inference_output.t) not in self.ts:
            return

        for view_index in range(self.V):
            if self.visualize_rays:
                rays = inference_output.structure
                if rays is not None:
                    rays = rays.float()
                if rays is None:
                    self.axes[view_index]["r2"][self.time_index].imshow(self.black)
                    self.axes[view_index]["r1"][self.time_index].imshow(self.black)
                else:
                    *_, rays_dim, _, _ = rays.shape
                    homogeneous = rays_dim > 6
                    r1 = rays[0, ..., : rays_dim // 2, :, :]
                    r2 = rays[0, ..., rays_dim // 2 :, :, :]

                    if homogeneous:
                        r1 = dehomogenize_chw(r1)
                        r2 = dehomogenize_chw(r2)

                    r1 = minmax_normalize(r1)
                    r2 = minmax_normalize(r2)

                    r1 = rearrange(r1, "... c h w -> ... h w c")
                    self.axes[view_index]["r1"][self.time_index].imshow(
                        r1[view_index].cpu().clip(0.0, 1.0).numpy()
                    )

                    r2 = rearrange(r2, "... c h w -> ... h w c")
                    self.axes[view_index]["r2"][self.time_index].imshow(
                        r2[view_index].cpu().clip(0.0, 1.0).numpy()
                    )

            if self.visualize_images:
                if inference_output.renders is None:
                    self.axes[view_index]["render"][self.time_index].imshow(self.black)
                else:
                    renders = inference_output.renders.color.float()
                    self.axes[view_index]["render"][self.time_index].imshow(
                        renders[0, view_index]
                        .permute(1, 2, 0)
                        .detach()
                        .cpu()
                        .numpy()
                        .clip(0.0, 1.0)
                    )

        self.time_index += 1

    @torch.no_grad()
    def insert_gt_data(self, gt_view_data: BatchedViews):

        images = gt_view_data["image"]
        rays_gt = gt_view_data["camera_rays"]
        for view_index in range(self.V):
            if self.visualize_rays:
                *_, rays_dim, _, _ = rays_gt.shape
                homogeneous = rays_dim > 6
                r1 = rays_gt[0, :, : rays_dim // 2, :, :]
                r2 = rays_gt[0, :, rays_dim // 2 :, :, :]
                if homogeneous:
                    r1 = dehomogenize_chw(r1)
                    r2 = dehomogenize_chw(r2)
                r1 = minmax_normalize(r1)
                r2 = minmax_normalize(r2)

                r1 = rearrange(r1, "... c h w -> ... h w c")
                self.axes[view_index]["r1"][-1].imshow(
                    r1[view_index].cpu().clip(0.0, 1.0).numpy()
                )

                r2 = rearrange(r2, "... c h w -> ... h w c")
                self.axes[view_index]["r2"][-1].imshow(
                    r2[view_index].cpu().clip(0.0, 1.0).numpy()
                )

            if self.visualize_images:
                image_vis = (
                    images[0, view_index].cpu().permute(1, 2, 0).clip(0.0, 1.0).numpy()
                )
                self.axes[view_index]["render"][-1].imshow(image_vis)

    def close(
        self,
    ) -> np.ndarray:
        imgs = [plot_to_image(fig) for fig in self.per_view_figs]
        for view_dict in self.axes:  # Iterate over views
            for _, ax_list in view_dict.items():
                for ax in ax_list:
                    ax.clear()
                    ax.remove()
        for fig in self.per_view_figs:
            clean_figure(fig)
        plt.close("all")
        self.per_view_figs.clear()
        self.axes.clear()
        matplotlib.text._get_text_metrics_with_cache_impl.cache_clear()
        img = np.vstack(imgs)
        return img
