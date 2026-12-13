import os
import sys

sys.path.append(".")

import pickle
import time
from functools import partial
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import tqdm
from lightning.pytorch import seed_everything
from vggt.models.vggt import VGGT
from vggt.utils.pose_enc import pose_encoding_to_extri_intri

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
from rwd.model.types import PerspectiveCameras, calculate_pose_errors
from rwd.utils.eval_table import TestResult, process_results
from rwd.utils.metrics import calculate_chamfer_distance
from rwd.utils.misc import chain
from rwd.utils.rays_opencv import (
    cameras_unproject_points,
)

seed_everything(7)

device = "cuda"
torch.set_printoptions(sci_mode=False)


eval_on_seen = True

order_file_ids = [0, 1, 2, 3, 4]
view_counts = [2]
# order_file_ids = [4]
chamfer_distance = True
root = os.environ["CO3D_DIR"]
annotation_root = os.environ["CO3D_ANNOTATION_DIR"]
if eval_on_seen:
    categories = TRAINING_CATEGORIES
    chamfer_distance = False
else:
    categories = TEST_CATEGORIES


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

vggt = VGGT.from_pretrained("facebook/VGGT-1B").to("cuda")

augment_shim_test = partial(
    augment_example_crop,
    out_size=224,
    augmentation_cfg=AugmentationCfg.null(),
    step_tracker=None,
)

# augmentation shim is much faster on the GPU
shim = chain(
    inflate_image,
    augment_shim_test,
    collate_examples,
)

test_results = []
for i, batch in tqdm.tqdm(enumerate(dataloader), total=len(trainset)):
    batch: BatchedExample = shim(batch)
    # print(i)
    c = batch["context"]
    scene_scale = batch["scene_scale"][0]
    scene = batch["scene"][0]

    extent = batch["scene_extent"][0]

    images = batch["context"]["image"].to("cuda")
    gt_cams = batch["context"]["cameras"].to("cuda")

    _, V, _, H, W = images.shape

    with torch.no_grad():
        with torch.autocast("cuda", torch.bfloat16):
            predictions = vggt(images.cuda())
            vggt_points = predictions["world_points"]
            Rt, K = pose_encoding_to_extri_intri(
                predictions["pose_enc"], images.shape[-2:]
            )
            pred_cams = PerspectiveCameras(Rt, K, W, H)
    rotation_error, translation_error, *_ = calculate_pose_errors(
        gt_cams, pred_cams, scene_scale, extent
    )

    cd = None
    cd_obj = None
    if chamfer_distance:
        gt_depth = batch["context"]["depth"].to(device)
        gt_points = cameras_unproject_points(gt_cams, H, W, gt_depth)
        pred_points = vggt_points.reshape((-1, 3))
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


folder_name = "__vggt_test_fullres"
os.makedirs(f"output/{folder_name}/seen", exist_ok=True)
os.makedirs(f"output/{folder_name}/unseen", exist_ok=True)

cat_label = "seen" if eval_on_seen else "unseen"
label = "".join(map(str, order_file_ids)) + "_" + "".join(map(str, view_counts))
label = label + f"_{int(time.time())}"
with open(f"output/{folder_name}/{cat_label}/{label}.pkl", "wb") as f:
    pickle.dump(test_results, f)
global_metrics.to_csv(f"output/{folder_name}/{cat_label}/{label}_global.csv")
global_metrics_5.to_csv(f"output/{folder_name}/{cat_label}/{label}_global_5deg.csv")
per_category_metrics.to_csv(f"output/{folder_name}/{cat_label}/{label}_percat.csv")
full_df.to_csv(f"output/{folder_name}/{cat_label}/{label}_full.csv")
