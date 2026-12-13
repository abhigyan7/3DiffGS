import random
from dataclasses import dataclass
from typing import Literal

import numpy as np

from rwd.utils.step_tracker import StepTracker

from .view_sampler import ViewSampler


def randint_noreplace(end, num_samples=1):
    ints = np.arange(end + 1)
    return np.random.choice(ints, num_samples, replace=False)


@dataclass
class ViewSamplerCO3DCfg:
    num_context_views: int
    num_target_views: int
    num_novel_views: int
    name: Literal["co3d"]

    # these define the range in which we sample the context and target views
    min_extent: int = 45
    max_extent: int = 100
    initial_min_extent: int = 10
    initial_max_extent: int = 20

    # We want novel views to be close to contexts and targets
    novel_view_gap: int = 5

    warm_up_steps: int = 100000


class ViewSamplerCO3D(ViewSampler):
    def __init__(
        self,
        cfg: ViewSamplerCO3DCfg,
        stage: str,
        is_overfitting: bool,
        step_tracker: StepTracker | None,
    ) -> None:
        self.cfg = cfg
        self.stage = stage
        self.is_overfitting = is_overfitting
        self.step_tracker = step_tracker

    def schedule(self, initial: int, final: int) -> int:
        fraction = self.global_step / self.cfg.warm_up_steps
        return min(initial + int((final - initial) * fraction), final)

    def sample_novel_views(
        self,
        context_views: set[int],
        target_views: set[int],
        num_views: int,
    ):
        novel_gap = self.cfg.novel_view_gap
        novel_view_candidates = []
        # for each context_view, generate views that we can use as novel
        # one from before and one from after the context view
        for context_view in context_views:
            bucket_1 = np.random.randint(context_view - novel_gap, context_view)
            bucket_2 = np.random.randint(context_view, novel_gap + context_view) + 1
            novel_view_candidates.append(bucket_1 if random.randint(0, 1) else bucket_2)
            # novel_view_candidates.extend([bucket_1, bucket_2])

        # for target_view in target_views:
        #     bucket_1 = np.random.randint(target_view - novel_gap, target_view)
        #     bucket_2 = np.random.randint(target_view, novel_gap + target_view) + 1
        #     novel_view_candidates.append(bucket_1 if random.randint(0, 1) else bucket_2)

        # deduplicate
        # novel_view_candidates = list(dict.fromkeys(novel_view_candidates))
        if len(novel_view_candidates) == self.cfg.num_novel_views:
            novel_views = np.array(novel_view_candidates)
        else:
            novel_views = np.random.choice(
                novel_view_candidates, self.cfg.num_novel_views, replace=False
            )
        novel_views %= num_views
        return novel_views

    def sample(
        self,
        scene: str,  # pylint: disable=unused-variable
        num_views: int,
    ):
        num_context_and_target_views = (
            self.cfg.num_context_views + self.cfg.num_target_views
        )
        num_output_views = num_context_and_target_views + self.cfg.num_novel_views
        # Compute the context view spacing based on the current global step.
        if (
            self.stage == "test"
            or self.cfg.warm_up_steps == 0
            or self.global_step > self.cfg.warm_up_steps
        ):
            # When testing, sample randomly
            context_and_target_views = randint_noreplace(
                num_views + 1, num_context_and_target_views
            )
        else:
            max_gap = self.schedule(
                self.cfg.initial_max_extent,
                self.cfg.max_extent,
            )
            min_gap = self.schedule(
                self.cfg.initial_min_extent,
                self.cfg.min_extent,
            )
            min_gap = min(min_gap, num_views)
            min_gap = max(min_gap, num_output_views)
            start = np.random.randint(0, num_views + 1)
            max_gap = max(max_gap, num_output_views)
            max_gap = min(max_gap, num_views)
            gap = np.random.randint(min_gap, max_gap + 1)
            context_and_target_views = start + randint_noreplace(
                gap + 1, num_context_and_target_views
            )

        context_and_target_views %= num_views
        context_views = context_and_target_views[: self.cfg.num_context_views :]
        target_views = context_and_target_views[self.cfg.num_context_views :]

        novel_views = self.sample_novel_views(context_views, target_views, num_views)

        return (
            context_views,
            target_views,
            novel_views,
        )

    @property
    def num_context_views(self) -> int:
        return self.cfg.num_context_views

    @property
    def num_target_views(self) -> int:
        return self.cfg.num_target_views

    @property
    def num_novel_views(self) -> int:
        return self.cfg.num_novel_views

    @property
    def global_step(self) -> int:
        return 0 if self.step_tracker is None else self.step_tracker.get_step()

    @property
    def num_total_views(self) -> int:
        return self.num_context_views + self.num_target_views + self.num_novel_views

    def __len__(self) -> int:
        return 1
