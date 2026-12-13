import math
from typing import Callable, Literal, Optional, TypedDict

import torch
from jaxtyping import Float, Int64
from torch import Tensor

from rwd.utils.misc import resize_images

from ..model.types import PerspectiveCameras
from ..utils.geometry import compute_optimal_alignment

Stage = Literal["train", "val", "test"]

# The following types mainly exist to make type-hinted keys show up in VS Code. Some
# dimensions are annotated as "_" because either:
# 1. They're expected to change as part of a function call (e.g., resizing the dataset).
# 2. They're expected to vary within the same function call (e.g., the number of views,
#    which differs between context and target BatchedViews).


class BatchedViews(TypedDict, total=False):
    image: Float[Tensor, "batch _ _ _ _"]  # batch view channel height width
    depth: Float[Tensor, "batch _ _ _"]  # batch view height width
    index: Int64[Tensor, "batch _"]  # batch view
    gs_rays: Optional[Float[Tensor, "batch _ _ _ _"]]  # batch view channel height width
    camera_rays: Optional[
        Float[Tensor, "batch _ _ _ _"]
    ]  # batch view channel height width
    structure_rays: Optional[
        Float[Tensor, "batch _ _ _ _"]
    ]  # batch view channel height width
    depth_masks: Optional[Float[Tensor, "batch _ _ _"]]  # batch view height width
    object_masks: Optional[Float[Tensor, "batch _ _ _"]]  # batch view height width
    bboxes: Optional[Float[Tensor, "batch _"]]  # batch 4
    median_depths: Float[Tensor, "batch view"]  # batch view
    cameras: PerspectiveCameras


class BatchedExample(TypedDict, total=False):
    context: BatchedViews
    target: BatchedViews
    novel: BatchedViews
    scene: list[str]
    scene_scale: Float[Tensor, " batch"]
    scene_extent: float


class UnbatchedViews(TypedDict, total=False):
    image: Float[Tensor, "_ 3 height width"]
    depth: Optional[Float[Tensor, "_ depth_height depth_width"]]
    index: Int64[Tensor, " _"]
    gs_rays: Optional[Float[Tensor, " _ _ _ _"]]  # view channel height width
    structure_rays: Optional[Float[Tensor, " _ _ _ _"]]  # view channel height width
    camera_rays: Optional[Float[Tensor, " _ _ _ _"]]  # view channel height width
    depth_masks: Optional[Float[Tensor, " _ _ _"]]  # view height width
    object_masks: Optional[Float[Tensor, " _ _ _"]]  # batch view height width
    bboxes: Optional[Float[Tensor, " _"]]  # batch 4
    median_depths: Float[Tensor, "view"]  # batch view
    cameras: PerspectiveCameras


class UnbatchedExample(TypedDict, total=False):
    context: UnbatchedViews
    target: UnbatchedViews
    novel: UnbatchedViews
    scene: str
    scene_scale: float
    scene_extent: float


# A data shim modifies the example after it's been returned from the data loader.
DataShim = Callable[[BatchedExample], BatchedExample]

AnyExample = BatchedExample | UnbatchedExample
AnyViews = BatchedViews | UnbatchedViews


def collate_views(views: list[UnbatchedViews]) -> BatchedViews:
    return {
        "image": torch.stack([v["image"] for v in views]),
        "index": torch.stack([v["index"] for v in views]),
        "cameras": None
        if views[0]["cameras"] is None
        else PerspectiveCameras.stack([v["cameras"] for v in views], dim=0),
        "depth_masks": None
        if views[0]["depth_masks"] is None
        else torch.stack([v["depth_masks"] for v in views]),
        "depth": None
        if views[0]["depth"] is None
        else torch.stack([v["depth"] for v in views]),
        "object_masks": None
        if views[0]["object_masks"] is None
        else torch.stack([v["object_masks"] for v in views]),
    }


def collate_examples(batch: list[UnbatchedExample]) -> BatchedExample:

    items = []
    for sample in batch:
        # some images have a NaN median depth, which throws training off rails
        if not math.isnan(sample["scene_scale"]):
            items.append(sample)

    if len(items) == 0:
        return None

    ret = {
        "context": collate_views([item["context"] for item in items]),
        "scene": [item["scene"] for item in items],
        "scene_scale": torch.tensor(
            [item["scene_scale"] for item in items],
            device=sample["context"]["image"].device,
        ),
        "scene_extent": torch.tensor(
            [item["scene_extent"] for item in items],
            device=sample["context"]["image"].device,
        ),
    }

    if items[0]["target"] is not None:
        ret["target"] = collate_views([item["target"] for item in items])
    else:
        ret["target"] = None
    if items[0]["novel"] is not None:
        ret["novel"] = collate_views([item["novel"] for item in items])
    else:
        ret["novel"] = None

    for extra_key in items[0].keys() - ret.keys():
        vals = [item[extra_key] for item in items]
        ret[extra_key] = vals
    return ret


def index_if_not_none[T](thing: T, idx: slice | tuple[slice]) -> T:
    if thing is None:
        return thing
    return thing[idx]


def index_views(views: AnyViews, idx: slice | tuple[slice]) -> AnyViews:
    return {
        "cameras": views["cameras"][idx],
        "image": views["image"][idx],
        "index": views["index"][idx],
        "gs_rays": index_if_not_none(views.get("gs_rays"), idx),
        "camera_rays": index_if_not_none(views.get("camera_rays"), idx),
        "structure_rays": index_if_not_none(views.get("structure_rays"), idx),
        "depth": index_if_not_none(views["depth"], idx),
        "depth_masks": index_if_not_none(views["depth_masks"], idx),
        "object_masks": index_if_not_none(views["object_masks"], idx),
        "bboxes": index_if_not_none(views.get("bboxes"), idx),
        "median_depths": index_if_not_none(views.get("median_depths"), idx),
    }


def index_examples(example: AnyExample, idx: slice | tuple[slice]) -> AnyExample:
    ret = {
        "context": index_views(example["context"], idx),
        "scene_extent": example["scene_extent"],
        "scene_scale": example["scene_scale"],
        "scene": example["scene"],
    }

    if example["novel"] is not None:
        example["novel"] = index_views(example["novel"], idx)
    if example["target"] is not None:
        example["target"] = index_views(example["target"], idx)

    # if there are any keys in the example, assume
    # they're one per example just like "scene"
    for extra_key in example.keys() - ret.keys():
        ret[extra_key] = example[extra_key]

    return ret


def scale_views(views: AnyViews, s: float) -> AnyViews:
    # TODO(abhigyan) we might need to scale depths and masks too
    views["cameras"] = views["cameras"].scale(s).detach()
    views["image"] = resize_images(
        views["image"],
        height=views["cameras"].height,
        width=views["cameras"].width,
    ).detach()
    return views


def scale_examples(example: AnyExample, s: float) -> AnyExample:

    example["context"] = scale_views(example["context"], s)
    if example["target"] is not None:
        example["target"] = scale_views(example["target"], s)
    if example["novel"] is not None:
        example["novel"] = scale_views(example["novel"], s)

    return example

def align_predicted_to_gt(
    pred_cams: PerspectiveCameras,
    gt_cams: PerspectiveCameras,
    points_pred: Optional[torch.Tensor],
):
    # --- 1. Flatten inputs to (N, 3) to fix batch dimension issues ---
    C_pred = pred_cams.get_camera_position().view(-1, 3)
    C_gt = gt_cams.get_camera_position().view(-1, 3)

    N =  C_gt.shape[0]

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

    if N == 2:
        # --- 4. Build A and B (strictly 2N x 3) ---
        A = torch.cat([C_gt, L_gt], dim=0)
        B = torch.cat([C_pred, L_pred], dim=0)
    else:
        A = C_gt
        B = C_pred

    _, scale, R_um, t_um = compute_optimal_alignment(A, B)

    # --- 5. Apply Transform to Point Cloud ---
    points_aligned = None
    if points_pred is not None:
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