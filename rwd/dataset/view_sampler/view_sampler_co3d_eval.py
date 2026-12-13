import json
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import numpy as np

from rwd.utils.step_tracker import StepTracker

from .view_sampler import ViewSampler


def randint_noreplace(end, num_samples=1):
    ints = np.arange(end + 1)
    return np.random.choice(ints, num_samples, replace=False)


def get_target_views(context_views):
    sorted_context_views = sorted(context_views)
    averages = set(map(lambda ab: int(ab[0]+(ab[1]-ab[0])/2), zip(sorted_context_views, sorted_context_views[1:])))
    [averages.discard(v) for v in context_views]
    return averages


@dataclass
class ViewSamplerCO3DEvalCfg:
    name: Literal["co3d_eval"]
    order_file_ids: list[int]
    view_counts: list[int]
    order_path: Path


class ViewSamplerCO3DEval(ViewSampler):
    def __init__(
        self,
        cfg: ViewSamplerCO3DEvalCfg,
        stage: str,
        is_overfitting: bool,
        step_tracker: StepTracker | None,
    ) -> None:
        self.cfg: ViewSamplerCO3DEvalCfg = cfg
        self.stage = stage
        self.is_overfitting = is_overfitting
        self.step_tracker = step_tracker

        self.return_matrix = [
            (order_file_id, num_view)
            for order_file_id in self.cfg.order_file_ids
            for num_view in self.cfg.view_counts
        ]
        self.cursors = defaultdict(lambda: 0)

        self.order_samples: dict[str, dict] = {i: {} for i in self.cfg.order_file_ids}

        for order_file_id in self.cfg.order_file_ids:
            order_files = (
                self.cfg.order_path / f"co3d_v2_random_order_{order_file_id}"
            ).glob("*.json")
            for order_file in order_files:
                with open(order_file, "r") as f:
                    order_data = json.load(f)
                    self.order_samples[order_file_id].update(order_data)

    def __len__(self):
        # this is the total number of times a single scene needs to be sampled
        # so for eg with all 5 order files and 2-8 views this would be 35
        return len(self.return_matrix)

    def sample(
        self,
        scene: str,
        num_views: int,  # pylint: disable=unused-variable
    ):
        scene_cursor = self.cursors[scene]
        self.cursors[scene] = (self.cursors[scene] + 1) % len(self)
        self.order_file_id, num_context_views = self.return_matrix[scene_cursor]

        views = self.order_samples[self.order_file_id][scene]
        context_views = views[:num_context_views]

        # target_views = get_target_views(context_views)
        target_views = []

        return context_views, target_views, []

    @property
    def num_context_views(self):
        return max(self.cfg.view_counts)

    @property
    def num_target_views(self):
        return 0
        # print("Unsure if this should be called")
        # return max(0, max(self.cfg.view_counts)-1)

    @property
    def num_novel_views(self):
        return 0
