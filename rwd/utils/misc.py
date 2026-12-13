from functools import reduce
from typing import Callable, Mapping, Sequence, TypeVar

import matplotlib.figure
import matplotlib.pyplot as plt
import torch
import torch.nn.functional as F

from rwd.loss import BaseLossCfg

T = TypeVar("T")


def chain(*funcs: Callable[[T], T]) -> Callable[[T], T]:
    def chained_func(x: T) -> T:
        for func in funcs:
            x = func(x)
        return x

    return chained_func


def should_calculate(loss_cfg: BaseLossCfg, step: int):
    return (
        loss_cfg.enable
        and step >= loss_cfg.apply_from
        and (loss_cfg.apply_until < 0 or step < loss_cfg.apply_until)
    )


def resize_images(images: torch.Tensor, *, height, width, mode="bilinear"):
    *batch_dims, C, H, W = images.shape
    n_elems_in_batch = reduce(lambda x, y: x * y, batch_dims)
    images = images.reshape((n_elems_in_batch, C, H, W))
    images = F.interpolate(
        images,
        size=(
            height,
            width,
        ),
        mode=mode,
        align_corners=None if mode in ["nearest", "nearest-exact"] else False,
    )
    images = images.reshape((*batch_dims, C, height, width))
    return images


def noop(*_, **__):
    pass


def format_duration(seconds: int) -> str:
    seconds = int(seconds)
    h, rem = divmod(seconds, 3600)
    m, _ = divmod(rem, 60)
    return f"{h}h:{m:02d}m"


def clean_figure(fig: matplotlib.figure.Figure):
    fig.clear()
    plt.close(fig)


def recursive_to(obj, *args, **kwargs):
    if hasattr(obj, "to") and callable(obj.to):
        try:
            return obj.to(*args, **kwargs)
        except TypeError:
            return obj

    if isinstance(obj, Mapping):
        return obj.__class__(
            {k: recursive_to(v, *args, **kwargs) for k, v in obj.items()}
        )

    if isinstance(obj, Sequence) and not isinstance(obj, (str, bytes)):
        return obj.__class__(recursive_to(v, *args, **kwargs) for v in obj)

    return obj
