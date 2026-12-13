from dataclasses import dataclass
from typing import Optional

import numpy as np
import pandas as pd
from jaxtyping import Float

from rwd.dataset.dataset_co3d import TEST_CATEGORIES, TRAINING_CATEGORIES


@dataclass
class TestResult:
    category: str
    scene: str
    indices: list[int]
    cc_errors: Float[np.ndarray, " V"]
    r_errors: Float[np.ndarray, " V"]
    num_images: int
    timestep: int
    psnrs: Optional[Float[np.ndarray, " V"]] = None
    ssims: Optional[Float[np.ndarray, " V"]] = None
    lpipses: Optional[Float[np.ndarray, " V"]] = None
    gt_psnrs: Optional[Float[np.ndarray, " V"]] = None
    gt_ssims: Optional[Float[np.ndarray, " V"]] = None
    gt_lpipses: Optional[Float[np.ndarray, " V"]] = None
    chamfer_dist: Optional[float] = None
    chamfer_dist_no_bg: Optional[float] = None
    sample_num: Optional[int] = None


def process_results(
    test_results: list[TestResult],
    rotation_threshold: float = 15,
    translation_threshold: float = 0.1,
    timestep=None,
    comprehensive=False,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:

    metrics = []

    for test_result in test_results:
        r_error_under_threshold = (
            (test_result.r_errors < rotation_threshold).mean().item()
        )
        cc_error_under_threshold = (
            (test_result.cc_errors < translation_threshold).mean().item()
        )

        mean_r_error = test_result.r_errors.mean().item()
        mean_cc_error = test_result.cc_errors.mean().item()

        median_r_error = np.median(test_result.r_errors).item()
        median_cc_error = np.median(test_result.cc_errors).item()

        max_r_error = test_result.r_errors.max().item()
        max_cc_error = test_result.cc_errors.max().item()

        min_r_error = test_result.r_errors.min().item()
        min_cc_error = test_result.cc_errors.min().item()

        sample_metrics = {
            "r_accuracy": r_error_under_threshold,
            "cc_accuracy": cc_error_under_threshold,
            "timestep": test_result.timestep,
            "num_images": test_result.num_images,
            "category": test_result.category,
            "scene": test_result.scene,
        }
        if comprehensive:
            sample_metrics.update(
                {
                    "mean_r_error": mean_r_error,
                    "mean_cc_error": mean_cc_error,
                    "median_r_error": median_r_error,
                    "median_cc_error": median_cc_error,
                    "max_r_error": max_r_error,
                    "max_cc_error": max_cc_error,
                    "min_r_error": min_r_error,
                    "min_cc_error": min_cc_error,
                }
            )
        if test_result.psnrs is not None:
            sample_metrics["psnr"] = test_result.psnrs.mean().item()
            sample_metrics["ssim"] = test_result.ssims.mean().item()
            sample_metrics["lpips"] = test_result.lpipses.mean().item()
        if test_result.gt_psnrs is not None:
            sample_metrics["gt_psnr"] = test_result.gt_psnrs.mean().item()
            sample_metrics["gt_ssim"] = test_result.gt_ssims.mean().item()
            sample_metrics["gt_lpips"] = test_result.gt_lpipses.mean().item()
        if test_result.chamfer_dist is not None:
            sample_metrics["cd"] = test_result.chamfer_dist
        if test_result.chamfer_dist_no_bg is not None:
            sample_metrics["cd_nobg"] = test_result.chamfer_dist_no_bg
        if test_result.sample_num is not None:
            sample_metrics["sample_num"] = test_result.sample_num

        metrics.append(sample_metrics)

    df = pd.DataFrame(metrics)
    if timestep is not None:
        df = df[df["timestep"] == timestep].copy()

    df["split"] = np.where(
        df["category"].isin(TRAINING_CATEGORIES),
        "Seen",
        np.where(df["category"].isin(TEST_CATEGORIES), "Unseen", "Other"),
    )
    df = df[df["split"] != "Other"]

    agg_dict = {
        "r_accuracy": "mean",
        "cc_accuracy": "mean",
    }
    if comprehensive:
        agg_dict.update(
            {
                "mean_r_error": "mean",
                "mean_cc_error": "mean",
                "median_r_error": "median",
                "median_cc_error": "median",
                "min_r_error": "mean",
                "min_cc_error": "mean",
                "max_r_error": "mean",
                "max_cc_error": "mean",
            }
        )

    if "cd" in df.columns:
        agg_dict["cd"] = "median"
    if "cd_nobg" in df.columns:
        agg_dict["cd_nobg"] = "median"
    if "psnr" in df.columns:
        agg_dict["psnr"] = "mean"
        agg_dict["lpips"] = "mean"
        agg_dict["ssim"] = "mean"

    if "gt_psnr" in df.columns:
        agg_dict["gt_psnr"] = "mean"
        agg_dict["gt_lpips"] = "mean"
        agg_dict["gt_ssim"] = "mean"

    metric_cols = list(agg_dict.keys())

    # within each category, for each sample run
    level_1 = (
        df.groupby(["split", "category", "num_images", "sample_num"])
        .agg(agg_dict)
        .reset_index()
    )

    # for all categories
    level_2_global = (
        level_1.groupby(["split", "num_images", "sample_num"])
        .agg(agg_dict)
        .reset_index()
    )
    level_3_global = (
        level_2_global.groupby(["split", "num_images"]).mean().reset_index()
    )
    global_table = level_3_global.pivot(
        index="num_images", columns="split", values=metric_cols
    )
    global_table = global_table.swaplevel(0, 1, axis=1).sort_index(axis=1)

    # sort the metrics so that we get the same order in both percat and global
    # and easily copy paste later
    splits = global_table.columns.get_level_values(0).unique()
    global_table = global_table.reindex(
        columns=pd.MultiIndex.from_product([splits, metric_cols])
    )

    # add a mean row to the global table
    mean_row = global_table.mean(numeric_only=True)
    global_table.loc["Mean"] = mean_row

    # per category
    per_category_table = level_1.groupby(["category", "num_images"])[metric_cols].mean()

    return global_table, per_category_table, df


def process_results_from_df(
    df: pd.DataFrame,
    rotation_threshold: float = 15,
    translation_threshold: float = 0.1,
    timestep=None,
    comprehensive=False,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:

    agg_dict = {
        "r_accuracy": "mean",
        "cc_accuracy": "mean",
    }
    if comprehensive:
        agg_dict.update(
            {
                "mean_r_error": "mean",
                "mean_cc_error": "mean",
                "median_r_error": "median",
                "median_cc_error": "median",
                "min_r_error": "mean",
                "min_cc_error": "mean",
                "max_r_error": "mean",
                "max_cc_error": "mean",
            }
        )

    if "cd" in df.columns:
        agg_dict["cd"] = "median"
    if "cd_nobg" in df.columns:
        agg_dict["cd_nobg"] = "median"
    if "psnr" in df.columns:
        agg_dict["psnr"] = "mean"
        agg_dict["lpips"] = "mean"
        agg_dict["ssim"] = "mean"

    metric_cols = list(agg_dict.keys())

    # within each category, for each sample run
    level_1 = (
        df.groupby(["split", "category", "num_images", "sample_num"])
        .agg(agg_dict)
        .reset_index()
    )

    # for all categories
    level_2_global = (
        level_1.groupby(["split", "num_images", "sample_num"])
        .agg(agg_dict)
        .reset_index()
    )
    level_3_global = (
        level_2_global.groupby(["split", "num_images"]).mean().reset_index()
    )
    global_table = level_3_global.pivot(
        index="num_images", columns="split", values=metric_cols
    )
    global_table = global_table.swaplevel(0, 1, axis=1).sort_index(axis=1)

    # sort the metrics so that we get the same order in both percat and global
    # and easily copy paste later
    splits = global_table.columns.get_level_values(0).unique()
    global_table = global_table.reindex(
        columns=pd.MultiIndex.from_product([splits, metric_cols])
    )

    # add a mean row to the global table
    mean_row = global_table.mean(numeric_only=True)
    global_table.loc["Mean"] = mean_row

    # per category
    per_category_table = level_1.groupby(["category", "num_images"])[metric_cols].mean()

    return global_table, per_category_table, df
