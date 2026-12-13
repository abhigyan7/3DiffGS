import os
import pickle
import sys

sys.path.append(".")

import time
from functools import partial
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import tqdm
from lightning.pytorch import seed_everything
from einops import rearrange

from rwd.eval.rgb_metrics import compute_lpips, compute_psnr, compute_ssim
from rwd.dataset.augmentations import AugmentationCfg
from rwd.dataset.data_types import BatchedExample, collate_examples, index_examples, align_predicted_to_gt
from rwd.dataset.dataset_co3d import (
    TEST_CATEGORIES,
    TRAINING_CATEGORIES,
    DatasetCO3D,
    DatasetCO3DCfg,
)
from rwd.dataset.shims import augment_example_crop, inflate_image
from rwd.dataset.view_sampler.view_sampler_co3d_eval import (
    ViewSamplerCO3DEval,
    ViewSamplerCO3DEvalCfg,
)
from rwd.model.baselines import BaselineAnySplat, BaselineRWD
from rwd.model.types import calculate_pose_errors
from rwd.utils.eval_table import TestResult, process_results
from rwd.utils.metrics import calculate_chamfer_distance
from rwd.utils.misc import chain, recursive_to
from rwd.utils.rays_opencv import (
    cameras_unproject_points,
)
from math import sqrt
from rwd.model.rgb_decoder.rgb_decoder_pose import (
    RGBDecoderPose, RGBDecoderPoseCfg
)
from rwd.model.rgb_decoder.common import RGBDecoderOutput

def c_to_sh(c: int):
    return int(sqrt(c)) - 1

seed_everything(7)

device = "cuda"
torch.set_printoptions(sci_mode=False)

eval_on_seen = False

order_file_ids = [0,]
chamfer_distance = False
n_context = [2, 4, 6]
n_target = 2
view_counts = [n+ n_target for n in n_context]
root = os.environ["CO3D_DIR"]
annotation_root = os.environ["CO3D_ANNOTATION_DIR"]
if eval_on_seen:
    categories = TRAINING_CATEGORIES
    # categories = ['bowl']
    chamfer_distance = False
else:
    categories = TEST_CATEGORIES
    # categories = ["kite"]
    # chamfer_distance = False

baseline = BaselineAnySplat(None, device)
baseline_name = "test_anysplat_nvseval"

pose_renderer = RGBDecoderPose(RGBDecoderPoseCfg(
    background_color=[0, 0, 0], sh_degree=4))

dataset_cfg = DatasetCO3DCfg(
    name="co3d",
    root=root,
    annotation_root=annotation_root,
    category=categories,
    load_object_masks=chamfer_distance,
    load_depths=chamfer_distance,
    mask_holes=False,
    center_crop=True,
    image_size=(
        224,
        224,
    ),
    depth_size=(
        224,
        224,
    ),
    background_color=[0, 0, 0],
    # overfit_to_scene="apple/110_13051_23361",
    overfit_to_scene=None,
    verbose=True,
    view_sampler=None,
    eval_view_sampler=None,
    test_root=None,
    test_annotation_root=None,
    use_lmdb_cache=False,
    use_annotation_cache=False,
)


view_sampler = ViewSamplerCO3DEval(
    ViewSamplerCO3DEvalCfg(
        "co3d_eval", order_file_ids, view_counts, Path("data/co3d_order_paths")
    ),
    "test",
    False,
    None,
)

trainset = DatasetCO3D(dataset_cfg, "test", view_sampler)

dataloader = torch.utils.data.DataLoader(
    trainset,
    1,
    num_workers=1,
    collate_fn=lambda x: x,
)

augment_shim_test = partial(
    augment_example_crop,
    out_size=224,
    augmentation_cfg=AugmentationCfg.null(),
    step_tracker=None,
)

shim = chain(
    inflate_image,
    augment_shim_test,
    collate_examples,
)
from copy import deepcopy

test_results = []
for i, batch in tqdm.tqdm(enumerate(dataloader), total=len(trainset)):
    batch: BatchedExample = shim(batch)
    batch = recursive_to(batch, device)
    # print(i)
    c = batch["context"]
    scene_scale = batch["scene_scale"][0]
    scene = batch["scene"][0]

    extent = batch["scene_extent"][0]

    images = batch["context"]["image"]
    gt_cams = batch["context"]["cameras"]
    _, V, _, H, W = images.shape

    full_batch = batch

    context_batch = deepcopy(batch)
    context_batch = index_examples(batch, (slice(None), slice(None, -n_target)))
    target_batch = index_examples(batch, (slice(None), slice(-n_target, None)))

    with torch.autocast("cuda", dtype=torch.bfloat16, enabled=True):
        context_output = baseline.forward(batch)
        full_output = baseline.forward(full_batch)

    aligned_cams, aligned_points, (scale, R_um, t_um) = align_predicted_to_gt(
        full_output.cameras, context_output.cameras, None,
    )
    target_cams = aligned_cams[:, -n_target:]
    rendered: RGBDecoderOutput = pose_renderer.forward(
        context_output.gaussians,
        target_cams,
        depth_mode="none",
    )
    # Compute validation metrics.
    rgb_gt = rearrange(target_batch['context']['image'], "b v ... -> (b v) ...")
    rgb_pred = rearrange(rendered.color, "b v ... -> (b v) ...")
    psnrs = compute_psnr(rgb_gt, rgb_pred).cpu().numpy()
    lpipses = compute_lpips(rgb_gt, rgb_pred).cpu().numpy()
    ssims = compute_ssim(rgb_gt, rgb_pred).cpu().numpy()

    test_result = TestResult(
        cc_errors=np.array([0]),
        r_errors=np.array([0]),
        scene=batch["scene"][0],
        category=batch["category"][0],
        indices=context_batch["context"]["index"].cpu().numpy()[0],
        num_images=context_batch["context"]["image"].shape[1],
        timestep=0,
        sample_num=0,
        chamfer_dist=None,
        chamfer_dist_no_bg=None,
        psnrs=np.array(psnrs),
        lpipses=np.array(lpipses),
        ssims=np.array(ssims),
    )
    test_results.append(test_result)


global_metrics, per_category_metrics, full_df = process_results(
    test_results,
)

global_metrics_5, _, _ = process_results(
    test_results,
    rotation_threshold=5,
)

print("Test results:")
with pd.option_context(
    "display.float_format",
    lambda x: f"{x:.3f}",
    "display.max_rows",
    None,
    "display.max_columns",
    None,
):
    print("PER CATEGORY -------------")
    print(per_category_metrics)
    print()
    print("GLOBAL 5deg -------------")
    print(global_metrics_5)
    print()
    print("GLOBAL -------------")
    print(global_metrics)
    print()


cat_label = "seen" if eval_on_seen else "unseen"
label = "".join(map(str, order_file_ids)) + "_" + "".join(map(str, view_counts))
label = label + f"_{int(time.time())}"
with open(f"output/{baseline_name}/{cat_label}/{label}.pkl", "wb") as f:
    pickle.dump(test_results, f)
global_metrics.to_csv(f"output/{baseline_name}/{cat_label}/{label}_global.csv")
global_metrics_5.to_csv(f"output/{baseline_name}/{cat_label}/{label}_global_5deg.csv")
per_category_metrics.to_csv(f"output/{baseline_name}/{cat_label}/{label}_percat.csv")
full_df.to_csv(f"output/{baseline_name}/{cat_label}/{label}_full.csv")
