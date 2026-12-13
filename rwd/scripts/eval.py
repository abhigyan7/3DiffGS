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

from rwd.dataset.augmentations import AugmentationCfg
from rwd.dataset.data_types import BatchedExample, collate_examples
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
from rwd.model.baselines import BaselineRayDiffusion, BaselineAnySplat, BaselineVGGT
from rwd.model.types import calculate_pose_errors
from rwd.utils.eval_table import TestResult, process_results
from rwd.utils.metrics import calculate_chamfer_distance
from rwd.utils.misc import chain, recursive_to, resize_images
from rwd.utils.rays_opencv import (
    cameras_unproject_points,
)

seed_everything(7)

device = "cuda"
torch.set_printoptions(sci_mode=False)

eval_on_seen = False

order_file_ids = [0, 1, 2, 3, 4]
# order_file_ids = [0,]
view_counts = [2, 3, 4, 5, 6, 7, 8][6:]
# order_file_ids = [4]
chamfer_distance = True
root = os.environ["CO3D_DIR"]
annotation_root = os.environ["CO3D_ANNOTATION_DIR"]
if eval_on_seen:
    categories = TRAINING_CATEGORIES
    # categories = ['bowl']
    chamfer_distance = False
else:
    categories = TEST_CATEGORIES
    # chamfer_distance = False

baseline = BaselineVGGT(None, device)
baseline_name = "vggt_fullres_final"
eval_nvs = False

# baseline = BaselineAnySplat(None, device)
# baseline_name = "anysplat_fullres_final"
# baseline_name = "__test_anysplat_cd"
# eval_nvs = True

os.makedirs(f"output/{baseline_name}/seen", exist_ok=True)
os.makedirs(f"output/{baseline_name}/unseen", exist_ok=True)

from rwd.model.rgb_decoder.rgb_decoder_pose import (
    RGBDecoderPose, RGBDecoderPoseCfg
)
from rwd.model.rgb_decoder.common import RGBDecoderOutput
from einops import rearrange
from rwd.eval.rgb_metrics import compute_lpips, compute_psnr, compute_ssim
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

    with torch.autocast("cuda", dtype=torch.bfloat16, enabled=True):
        with torch.no_grad():
            # baseline_output = diffusionsfm.forward(batch)
            # baseline_output = vggt.forward(batch)
            baseline_output = baseline.forward(batch)

    psnrs = None
    if baseline_output.renders is not None:
        # Compute validation metrics.
        rgb_gt = rearrange(batch['context']['image'], "b v ... -> (b v) ...")
        rgb_pred = rearrange(baseline_output.renders.color, "b v ... -> (b v) ...")
        psnrs = compute_psnr(rgb_gt, rgb_pred).cpu().numpy()

    rotation_error, translation_error, *_ = calculate_pose_errors(
        gt_cams, baseline_output.cameras, scene_scale, extent
    )

    cd = None
    cd_obj = None
    if chamfer_distance and (baseline_output.points is not None):
        gt_depth = batch["context"]["depth"].to(device)
        gt_points = cameras_unproject_points(gt_cams, H, W, gt_depth)
        pred_points = baseline_output.points.reshape((-1, 3))
        gt_points = gt_points.reshape((-1, 3))
        gt_depth_mask = gt_depth = batch["context"]["depth_masks"]
        gt_depth_mask = gt_depth_mask.reshape((-1, 1)).to(device)
        cd = calculate_chamfer_distance(
            V, gt_points, pred_points, gt_depth_mask, gt_depth_mask, H
        )

        object_masks = batch["context"]["object_masks"].to(device).reshape((-1, 1))
        cd_obj = calculate_chamfer_distance(
            V,
            gt_points,
            pred_points,
            gt_depth_mask * object_masks,
            gt_depth_mask * object_masks,
            H,
        )
    psnrs = np.array(psnrs) if psnrs is not None else None
    test_result = TestResult(
        cc_errors=np.array(translation_error),
        r_errors=np.array(rotation_error),
        scene=batch["scene"][0],
        category=batch["category"][0],
        indices=batch["context"]["index"].cpu().numpy()[0],
        num_images=batch["context"]["image"].shape[1],
        timestep=0,
        sample_num=0,
        chamfer_dist=cd,
        chamfer_dist_no_bg=cd_obj,
        psnrs=psnrs,
        lpipses=psnrs,
        ssims=psnrs,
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
