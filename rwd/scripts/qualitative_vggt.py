import os
import sys

from einops import rearrange

sys.path.append(".")

import pickle
from functools import partial
from pathlib import Path

import rerun as rr
import torch
import tqdm
from lightning.pytorch import seed_everything
from torch import Tensor
from torchvision import transforms
from vggt.models.vggt import VGGT
from vggt.utils.pose_enc import pose_encoding_to_extri_intri

from rwd.dataset.augmentations import AugmentationCfg
from rwd.dataset.data_types import BatchedExample, collate_examples
from rwd.dataset.dataset_co3d import (
    DatasetCO3D,
    DatasetCO3DCfg,
)
from rwd.dataset.shims import augment_example_crop, inflate_image
from rwd.dataset.view_sampler.view_sampler_co3d_eval import (
    ViewSamplerCO3DEval,
    ViewSamplerCO3DEvalCfg,
)
from rwd.eval.pose_metrics import compute_optimal_alignment
from rwd.model.types import PerspectiveCameras, calculate_pose_errors
from rwd.utils.metrics import calculate_chamfer_distance
from rwd.utils.misc import chain
from rwd.utils.rays_opencv import (
    cameras_unproject_points,
)
from rwd.utils.rerun_visualization import (
    log_cameras,
)
from rwd.utils.step_tracker import StepTracker

seed_everything(7)

device = "cuda"
torch.set_printoptions(sci_mode=False)


def align_predicted_to_gt(
    pred_cams: PerspectiveCameras, gt_cams: PerspectiveCameras, points_pred: Tensor
):
    # --- 1. Flatten inputs to (N, 3) to fix batch dimension issues ---
    C_pred = pred_cams.get_camera_position().view(-1, 3)
    C_gt = gt_cams.get_camera_position().view(-1, 3)

    Z_pred = pred_cams.get_camera_rotation()[..., :, 2].view(-1, 3)
    Z_gt = gt_cams.get_camera_rotation()[..., :, 2].view(-1, 3)

    # --- 2. Calculate approximate scale from centers ONLY ---
    # This prevents the Z-vectors from corrupting the scale estimation
    var_pred = torch.sum((C_pred - C_pred.mean(0)) ** 2)
    var_gt = torch.sum((C_gt - C_gt.mean(0)) ** 2)
    # clamp to avoid division by zero just in case
    approx_scale = torch.sqrt(var_gt / torch.clamp(var_pred, min=1e-8))

    # --- 3. Create Look-at points with relative scaling ---
    # Divide Z_pred by approx_scale so that when Umeyama applies the final
    # scale, the Z vector restores to exactly length 1.
    L_pred = C_pred + (Z_pred / approx_scale)
    L_gt = C_gt + Z_gt

    # --- 4. Build A and B (strictly 2N x 3) ---
    A = torch.cat([C_gt, L_gt], dim=0)
    B = torch.cat([C_pred, L_pred], dim=0)

    A = C_gt
    B = C_pred

    _, scale, R_um, t_um = compute_optimal_alignment(A, B)

    # --- 5. Apply Transform to Point Cloud ---
    points_aligned = scale * (points_pred @ R_um) + t_um

    # --- 6. Update Camera Extrinsics mathematically ---
    # We flatten R_pred so torch.matmul works cleanly with the 3x3 R_um
    original_R_shape = pred_cams.extrinsics[..., :3, :3].shape
    R_pred_flat = pred_cams.extrinsics[..., :3, :3].reshape(-1, 3, 3)

    R_new_flat = torch.matmul(R_pred_flat, R_um)
    C_new_flat = scale * (C_pred @ R_um) + t_um

    T_new_flat = -torch.bmm(R_new_flat, C_new_flat.unsqueeze(-1)).squeeze(-1)

    # --- 7. Reconstruct into original shape ---
    extrinsics_new = pred_cams.extrinsics.clone()
    extrinsics_new[..., :3, :3] = R_new_flat.view(original_R_shape)
    # T needs to map back to whatever shape the translation vector was
    T_shape = extrinsics_new[..., :3, 3].shape
    extrinsics_new[..., :3, 3] = T_new_flat.view(T_shape)

    new_cams = pred_cams.clone()
    new_cams.extrinsics = extrinsics_new

    return new_cams, points_aligned, (scale, R_um, t_um)


step_tracker = StepTracker()

eval_on_seen = True
chamfer_distance = False
order_file_ids = [1]
view_counts = [3]
categories = ["apple"]
save_index = 13  # sammy/18 -> cc is bad
# save_index = 7 #

root = os.environ["CO3D_DIR"]
annotation_root = os.environ["CO3D_ANNOTATION_DIR"]
if eval_on_seen:
    chamfer_distance = False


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
imagenet_transform = transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
raydiffusion_transform = transforms.Normalize([0.5, 0.5, 0.5], [0.5, 0.5, 0.5])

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

    print(f"{i} {rotation_error.mean()} {translation_error.mean()}")

    cd = None
    cd_obj = None
    if chamfer_distance:
        gt_depth = batch["context"]["depth"].to(device)
        gt_points_hwc = cameras_unproject_points(gt_cams, H, W, gt_depth)
        pred_points = vggt_points.reshape((-1, 3))
        gt_points = gt_points_hwc.reshape((-1, 3))
        gt_depth_mask_hwc = gt_depth = batch["context"]["depth_masks"]
        gt_depth_mask = gt_depth_mask_hwc.reshape((-1, 1)).to(device)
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

    print(f"{rotation_error=} {translation_error=}")

    aligned_cams, aligned_points, sim3 = align_predicted_to_gt(
        pred_cams, gt_cams, vggt_points
    )
    aligned_cams.intrinsics = gt_cams.intrinsics

    if i == save_index:
        with open(f"vggt_pred_{i}.pkl", "wb") as f:
            pickle.dump(
                {
                    "image": images.cpu(),
                    "gtcam": gt_cams.to("cpu"),
                    "scen": scene,
                    "scale": scene_scale,
                    "extent": extent,
                    "predcam": pred_cams.to("cpu"),
                    "points": vggt_points.cpu(),
                    "aligned_cams": aligned_cams.to("cpu"),
                    "aligned_points": aligned_points.cpu(),
                },
                f,
            )
        break


rr.init(f"vggt_{save_index}")
rr.log("/", rr.ViewCoordinates.RIGHT_HAND_Y_DOWN, static=True)

img_hwc = rearrange(images, "... C H W -> ... H W C")
log_cameras(aligned_cams[0], "aligned_pred", images=img_hwc[0].cpu())
log_cameras(gt_cams[0], "gt_cams", images=img_hwc[0].cpu())
log_cameras(pred_cams[0], "pred_cams", images=img_hwc[0].cpu())
for v in range(len(aligned_cams[0])):
    rr.log(
        f"pred_points/{v}",
        rr.Points3D(
            aligned_points[0, v].cpu().reshape(-1, 3),
            colors=img_hwc[0, v].cpu().reshape(-1, 3),
        ),
    )
    # # breakpoint()
    # rr.log(
    #     f"gt_points/{v}",
    #     rr.Points3D(
    #         gt_points_hwc[0,v].cpu().reshape(-1, 3)[gt_depth_mask_hwc[0, v].reshape(-1)>0],
    #         colors=img_hwc[0,v].cpu().reshape(-1, 3)[gt_depth_mask_hwc[0, v].reshape(-1)>0],
    #     ),
    # )

rr.save(f"vggt_{save_index}.rrd")
