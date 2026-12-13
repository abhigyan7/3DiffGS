import gzip
import json
import os.path as osp
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import cv2
import lmdb
import numpy as np
import pyarrow as pa
import torch
from PIL import Image, ImageFile
from pytorch3d.renderer import PerspectiveCameras as PerspectiveCamerasPT3d
from scipy import ndimage as nd
from torch.utils.data import Dataset
from torchvision import transforms
from tqdm import tqdm

from ..model.types import PerspectiveCameras
from ..utils.camera import pytorch3d_to_opencv_Rt_K
from .data_types import Stage, UnbatchedExample, UnbatchedViews
from .dataset import DatasetCfgCommon
from .view_sampler import ViewSamplerCO3D

TRAINING_CATEGORIES = [
    "apple",
    "backpack",
    "banana",
    "baseballbat",
    "baseballglove",
    "bench",
    "bicycle",
    "bottle",
    "bowl",
    "broccoli",
    "cake",
    "car",
    "carrot",
    "cellphone",
    "chair",
    "cup",
    "donut",
    "hairdryer",
    "handbag",
    "hydrant",
    "keyboard",
    "laptop",
    "microwave",
    "motorcycle",
    "mouse",
    "orange",
    "parkingmeter",
    "pizza",
    "plant",
    "stopsign",
    "teddybear",
    "toaster",
    "toilet",
    "toybus",
    "toyplane",
    "toytrain",
    "toytruck",
    "tv",
    "umbrella",
    "vase",
    "wineglass",
]

TEST_CATEGORIES = [
    "ball",
    "book",
    "couch",
    "frisbee",
    "hotdog",
    "kite",
    "remote",
    "sandwich",
    "skateboard",
    "suitcase",
]

assert len(TRAINING_CATEGORIES) + len(TEST_CATEGORIES) == 51

Image.MAX_IMAGE_PIXELS = None
ImageFile.LOAD_TRUNCATED_IMAGES = True

co3d_v2_annotation_schema = pa.schema(
    [
        pa.field("sequence", pa.string()),
        pa.field(
            "annotations",
            pa.list_(
                pa.struct(
                    [
                        pa.field("filepath", pa.string()),
                        pa.field("bbox", pa.list_(pa.int32(), 4)),
                        pa.field("R", pa.list_(pa.list_(pa.float32(), 3), 3)),
                        pa.field("T", pa.list_(pa.float32(), 3)),
                        pa.field("focal_length", pa.list_(pa.float32(), 2)),
                        pa.field("principal_point", pa.list_(pa.float32(), 2)),
                    ]
                )
            ),
        ),
    ]
)

custom_co3d_v2_annotation_schema = pa.schema(
    [
        pa.field("sequence", pa.string()),
        pa.field(
            "annotations",
            pa.list_(
                pa.struct(
                    [
                        pa.field("filepath", pa.string()),
                        pa.field("bbox", pa.list_(pa.int32(), 4)),
                        pa.field("R", pa.list_(pa.list_(pa.float32(), 3), 3)),
                        pa.field("T", pa.list_(pa.float32(), 3)),
                        pa.field("focal_length", pa.list_(pa.float32(), 2)),
                        pa.field("principal_point", pa.list_(pa.float32(), 2)),
                        pa.field("median_depths", pa.float32()),
                    ]
                )
            ),
        ),
    ]
)


def fill_depths(data, invalid):
    data_list = []
    for i in range(data.shape[0]):
        data_item = data[i].numpy()
        # Invalid must be 1 where stuff is invalid, 0 where valid
        ind = nd.distance_transform_edt(
            invalid[i], return_distances=False, return_indices=True
        )
        data_list.append(torch.tensor(data_item[tuple(ind)]))
    return torch.stack(data_list, dim=0)


def full_scene_scale(batch):
    cameras = PerspectiveCamerasPT3d(R=batch["R"], T=batch["T"], device="cuda")
    cc = cameras.get_camera_center()
    centroid = torch.mean(cc, dim=0)

    diffs = cc - centroid
    norms = torch.linalg.norm(diffs, dim=1)

    furthest_index = torch.argmax(norms).item()
    scale = norms[furthest_index].item()
    return scale


def square_bbox(bbox, padding=0.0, astype=None, tight=False):
    """
    Computes a square bounding box, with optional padding parameters.
    Args:
        bbox: Bounding box in xyxy format (4,).
    Returns:
        square_bbox in xyxy format (4,).
    """
    if astype is None:
        astype = type(bbox[0])
    bbox = np.array(bbox)
    center = (bbox[:2] + bbox[2:]) / 2
    extents = (bbox[2:] - bbox[:2]) / 2

    # No black bars if tight
    if tight:
        s = min(extents) * (1 + padding)
    else:
        s = max(extents) * (1 + padding)

    square_bbox = np.array(
        [center[0] - s, center[1] - s, center[0] + s, center[1] + s],
        dtype=astype,
    )
    return square_bbox


def jitter_bbox(
    square_bbox,
    jitter_scale=(1.1, 1.2),
    jitter_trans=(-0.07, 0.07),
    direction_from_size=None,
):
    square_bbox = np.array(square_bbox.astype(float))
    s = np.random.uniform(jitter_scale[0], jitter_scale[1])

    # Jitter only one dimension if center cropping
    tx, ty = np.random.uniform(jitter_trans[0], jitter_trans[1], size=2)
    if direction_from_size is not None:
        if direction_from_size[0] > direction_from_size[1]:
            tx = 0
        else:
            ty = 0

    side_length = square_bbox[2] - square_bbox[0]
    center = (square_bbox[:2] + square_bbox[2:]) / 2 + np.array([tx, ty]) * side_length
    extent = side_length / 2 * s
    ul = center - extent
    lr = ul + 2 * extent
    return np.concatenate((ul, lr))


@dataclass
class DatasetCO3DCfg(DatasetCfgCommon):
    name: str
    root: Path
    annotation_root: Path

    test_root: Optional[Path]
    test_annotation_root: Optional[Path]

    category: list[str]

    load_object_masks: bool
    load_depths: bool
    mask_holes: bool
    center_crop: bool

    use_lmdb_cache: bool
    use_annotation_cache: bool

    verbose: bool


@dataclass
class DatasetCO3DCfgWrapper:
    co3d: DatasetCO3DCfg


class DatasetCO3D(Dataset):
    cfg: DatasetCO3DCfg
    stage: Stage
    view_sampler: ViewSamplerCO3D

    def __init__(
        self,
        cfg: DatasetCO3DCfg,
        stage: Stage,
        view_sampler: ViewSamplerCO3D,
    ):
        start_time = time.time()

        self.cfg = cfg
        self.stage = stage
        self.category = cfg.category
        self.split = "train" if stage == "train" else "test"
        self.image_size = cfg.image_size
        self.depth_size = cfg.depth_size
        self.mask_holes = cfg.mask_holes
        self.view_sampler = view_sampler
        self.num_images = (
            self.view_sampler.num_context_views
            + self.view_sampler.num_target_views
            + self.view_sampler.num_novel_views
        )

        self.name = "CO3Dv2"

        if self.cfg.verbose:
            self.print_fn = print
        else:
            self.print_fn = lambda *_, **__: None  # type: ignore

        self.co3d_dir = (
            cfg.test_root
            if (cfg.test_root is not None and self.split == "test")
            else cfg.root
        )
        self.co3d_annotation_dir = (
            cfg.test_annotation_root
            if (cfg.test_annotation_root is not None and self.split == "test")
            else cfg.annotation_root
        )

        if isinstance(self.category, str):
            self.category = [self.category]

        if "all_train" in self.category:
            self.category = TRAINING_CATEGORIES
        if "all_test" in self.category:
            self.category = TEST_CATEGORIES
        if "full" in self.category:
            self.category = TRAINING_CATEGORIES + TEST_CATEGORIES

        if self.cfg.overfit_to_scene is not None:
            category, overfit_sequence = self.cfg.overfit_to_scene.split("/")
            self.category = [category]
            self.print_fn(f"Overfitting to: {self.category=}, {overfit_sequence=}")
        self.category = sorted(self.category)

        self.print_fn(f"Co3d ({self.split}):")

        self.rotations = {}
        self.category_map = {}

        need_to_cache_annotations = False
        need_to_calc_annotations = True
        if self.cfg.use_annotation_cache and self.split == "train":
            annotations_jgz = self.co3d_annotation_dir / f"annotations_{self.split}.jgz"
            catmap_jgz = self.co3d_annotation_dir / f"catmap_{self.split}.jgz"
            if annotations_jgz.exists():
                self.print_fn(f"Found annotations cache at {annotations_jgz}")
                with gzip.open(
                    annotations_jgz, "rt", encoding="ascii"
                ) as annotations_file:
                    self.rotations = json.load(annotations_file)
                with gzip.open(catmap_jgz, "rt", encoding="ascii") as annotations_file:
                    self.category_map = json.load(annotations_file)
                need_to_calc_annotations = False
            else:
                self.print_fn(
                    f"Requested annotations cache but didn't find any at {annotations_jgz}"
                )
                need_to_cache_annotations = True
        if need_to_calc_annotations:
            for c in tqdm(self.category, disable=not self.cfg.verbose):
                # use the annotation file with median depths if we can
                annotation_file = osp.join(
                    str(self.co3d_annotation_dir),
                    f"{c}_{self.split}_with_median_depths.jgz",
                )
                if not osp.exists(annotation_file):
                    self.print_fn(f"Didn'f find median depths at {annotation_file}")
                    annotation_file = osp.join(
                        str(self.co3d_annotation_dir), f"{c}_{self.split}.jgz"
                    )
                    if not osp.exists(annotation_file):
                        self.print_fn(
                            f"Ignoring category {c} because annotation file {annotation_file} does not exist"
                        )
                        continue
                else:
                    self.print_fn(f"Found median depths at {annotation_file}")
                with gzip.open(annotation_file, "r") as fin:
                    annotation = json.loads(fin.read())

                for seq_name, seq_data in annotation.items():
                    if len(seq_data) < self.num_images:
                        continue
                    if (
                        self.cfg.overfit_to_scene is not None
                        and seq_name != overfit_sequence
                    ):
                        continue

                    filtered_data = []
                    self.category_map[seq_name] = c
                    for data in seq_data:
                        # if image does not exist, move on
                        # this happens because we've subsampled the frames in each
                        # sequence in order to save on storage, so this image was deleted
                        # but its annotation exists
                        # we don't care about files if we're using the lmdb cache -- assume everything
                        # was inserted into the db
                        if not self.cfg.use_lmdb_cache and not osp.exists(
                            osp.join(self.co3d_dir, data["filepath"])
                        ):
                            continue

                        annotations = {
                            "filepath": data["filepath"],
                            "bbox": data["bbox"],
                            "R": data["R"],
                            "T": data["T"],
                            "focal_length": data["focal_length"],
                            "principal_point": data["principal_point"],
                        }
                        if "median_depths" in data:
                            annotations["median_depths"] = data["median_depths"]
                        filtered_data.append(annotations)

                    self.rotations[seq_name] = filtered_data

        self.print_fn(f"Using {len(self.rotations)} unique sequences")

        if need_to_cache_annotations:
            self.print_fn(f"Saving annotations to at {annotations_jgz}...")
            with gzip.open(annotations_jgz, "wt", encoding="ascii") as annotations_file:
                json.dump(self.rotations, annotations_file)
            with gzip.open(catmap_jgz, "wt", encoding="ascii") as annotations_file:
                json.dump(self.category_map, annotations_file)
            self.print_fn(f"Saved annotations to at {annotations_jgz}")
        self.sequence_list = list(self.rotations.keys())

        annotations = [
            {"sequence": sequence, "annotations": views}
            for sequence, views in self.rotations.items()
        ]
        del self.rotations
        if "median_depths" in annotations[0]["annotations"][0]:
            self.rotations = pa.Table.from_pylist(
                annotations, schema=custom_co3d_v2_annotation_schema
            ).combine_chunks()
        else:
            self.rotations = pa.Table.from_pylist(
                annotations, schema=co3d_v2_annotation_schema
            ).combine_chunks()

        self.transform = transforms.Compose(
            [
                transforms.ToTensor(),
            ]
        )
        self.transform_depth = transforms.Compose(
            [
                transforms.Resize(
                    self.depth_size,
                    antialias=False,
                    interpolation=transforms.InterpolationMode.NEAREST_EXACT,
                ),
            ]
        )

        self.print_fn(f"Data size: {len(self)}")
        self.print_fn(f"Data loading took {(time.time() - start_time)} seconds.")

        self.env = None
        self.txn = None

    def __len__(self):
        if self.cfg.overfit_to_scene is not None and self.stage == "train":
            # this forces pytorch to oversample the dataset
            # otherwise we'd be limited to batch sizes of 1
            return 1000
        return len(self.view_sampler) * len(self.sequence_list)

    def load_data_for_views(
        self, category, sequence_name, annotations, ids
    ) -> UnbatchedViews:
        if len(annotations) == 0:
            return None
        if self.cfg.use_lmdb_cache and (self.env is None):
            db_path = Path(self.co3d_dir) / f"lmdb_new_{self.split}"
            self.env = lmdb.open(
                str(db_path), readonly=True, lock=False, readahead=False
            )
            self.txn = self.env.begin()
        # Read image & camera information from annotations
        images = []
        image_sizes = []
        PP = []
        FL = []
        filenames = []
        depths = []
        depth_masks = []
        object_masks = []
        median_depths = []
        bboxes = []
        for idx, anno in zip(ids, annotations):
            filepath = anno["filepath"].as_py()

            if self.cfg.use_lmdb_cache:
                img = self.txn.get(str(filepath).encode("ascii"))
                img = np.frombuffer(img, dtype=np.uint8)
                img = cv2.imdecode(img, cv2.IMREAD_COLOR)
                img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            else:
                image = Image.open(osp.join(self.co3d_dir, filepath)).convert("RGB")
                img = np.array(image, dtype=np.uint8)
            image = torch.from_numpy(img).permute(2, 0, 1)
            _, H, W = image.shape

            # PIL order
            image_size = (W, H)

            if "median_depths" in anno:
                median_depths.append(anno["median_depths"].as_py())
            else:
                median_depths.append(1.0)

            if self.cfg.load_object_masks:
                mask_name = osp.basename(filepath.replace(".jpg", ".png"))
                mask_path = osp.join(
                    self.co3d_dir, category, sequence_name, "masks", mask_name
                )
                mask = Image.open(mask_path).convert("L")

                if mask.size != image_size:
                    mask = mask.resize(image_size)
                mask = torch.from_numpy(np.array(mask) > 125)

            # Determine crop, Resnet wants square images
            width, height = image_size
            bbox = np.array(anno["bbox"].as_py(), dtype=np.float32).reshape(4)
            good_bbox = ((bbox[2:] - bbox[:2]) > 30).all()
            bbox = (
                bbox
                if not self.cfg.center_crop and good_bbox
                else [0, 0, width, height]
            )

            bbox = square_bbox(np.array(bbox), tight=self.cfg.center_crop)
            bbox = np.around(bbox).astype(int)
            bboxes.append(bbox)

            # Crop parameters
            principal_point = torch.tensor(anno["principal_point"].as_py())
            focal_length = torch.tensor(anno["focal_length"].as_py())

            images.append(image)

            if self.cfg.load_depths:
                # Open depth map
                depth_name = osp.basename(
                    filepath.replace(".jpg", ".jpg.geometric.png")
                )
                depth_path = osp.join(
                    self.co3d_dir,
                    category,
                    sequence_name,
                    "depths",
                    depth_name,
                )

                # 16 bit float type casting
                depth_image_u16 = cv2.imread(depth_path, cv2.IMREAD_UNCHANGED)
                depth_image_f32 = depth_image_u16.view(dtype=np.float16).astype(
                    np.float32
                )
                depth = torch.Tensor(depth_image_f32)
                depths.append(depth)

            if self.cfg.load_object_masks:
                object_masks.append(mask)

            PP.append(principal_point)
            FL.append(focal_length)
            image_sizes.append(torch.tensor(image_size[::-1]))
            filenames.append(filepath)

        R = torch.stack(
            [
                torch.from_numpy(np.array(anno["R"].as_py(), dtype=np.float32))
                for anno in annotations
            ]
        )
        T = torch.stack(
            [
                torch.from_numpy(np.array(anno["T"].as_py(), dtype=np.float32))
                for anno in annotations
            ]
        )

        if self.cfg.load_depths:
            depths = torch.stack(depths)

            depth_masks = torch.logical_or(depths <= 0, depths.isinf())
            depth_masks = (~depth_masks).long()

            if self.mask_holes:
                depths = fill_depths(depths, depth_masks == 0)

            # Sometimes mask_holes misses stuff
            new_masks = torch.logical_or(depths <= 0, depths.isinf())
            new_masks = (~new_masks).long()
            depths[new_masks == 0] = -1

            assert torch.logical_or(depths > 0, depths == -1).all()
            assert not (depths.isinf()).any()
            assert not (depths.isnan()).any()
        else:
            depths = None
            depth_masks = None

        if self.cfg.load_object_masks:
            object_masks = torch.stack(object_masks, dim=0)
        else:
            object_masks = None

        images = torch.stack(images)
        focal_lengths = torch.stack(FL)
        principal_points = torch.stack(PP)
        image_sizes = torch.stack(image_sizes)
        bboxes = torch.tensor(np.array(bboxes))

        extrinsics, intrinsics = pytorch3d_to_opencv_Rt_K(
            focal_lengths,
            R,
            T,
            principal_points,
            image_sizes,
        )

        width, height = image_size
        cameras = PerspectiveCameras(extrinsics, intrinsics, width, height)

        return {
            "cameras": cameras,
            "image": images,
            "index": torch.tensor(ids),
            "depth": depths,
            "filenames": filenames,
            "category": category,
            "depth_masks": depth_masks,
            "object_masks": object_masks,
            "median_depths": torch.tensor(median_depths),
            "bboxes": bboxes,
            "gs_rays": None,
            "structure_rays": None,
            "camera_rays": None,
        }

    def __getitem__(self, index) -> UnbatchedExample:
        sequence_id = index % len(self.sequence_list)
        sequence_name = self.rotations["sequence"][sequence_id].as_py()
        novel_view_ids = None
        metadata = self.rotations["annotations"][sequence_id]
        num_views = len(metadata)

        context_view_ids, target_view_ids, novel_view_ids = self.view_sampler.sample(
            sequence_name,
            num_views=num_views,
        )

        # context_view_ids = np.linspace(0, num_views-1, self.view_sampler.num_context_views).astype(np.int_)

        category = self.category_map[sequence_name]

        median_depths = None
        if "median_depths" in metadata[context_view_ids[0]]:
            median_depths = torch.tensor(
                metadata[context_view_ids[0]]["median_depths"].as_py()
            )

        context_view_data = self.load_data_for_views(
            category=category,
            sequence_name=sequence_name,
            annotations=[metadata[i] for i in context_view_ids],
            ids=context_view_ids,
        )

        target_view_data = self.load_data_for_views(
            category=category,
            sequence_name=sequence_name,
            annotations=[metadata[i] for i in target_view_ids],
            ids=target_view_ids,
        )

        novel_view_data = self.load_data_for_views(
            category=category,
            sequence_name=sequence_name,
            annotations=[metadata[i] for i in novel_view_ids],
            ids=novel_view_ids,
        )
        scene_extent = self._get_scene_extent(sequence_id)

        if median_depths is None and (depths := context_view_data["depth"]) is not None:
            depth_masks = context_view_data["depth_masks"]
            median_depths = depths[0][depth_masks[0] == 1].median()

        scene_scale = 1.0

        # if self.cfg.normalize_cameras:
        #     # sometimes median depths are NaNs
        #     # for now, I am setting them to 10
        #     # median_depths = torch.nan_to_num(median_depths, nan=10.0)
        #     # update: i am filtering samples during collate

        #     _, scene_scale, C2W0 = normalize_cameras_batch(
        #         context_view_data["cameras"],
        #         scale_fix_method=self.cfg.scale_fix_method,
        #         depths=context_view_data["depth"],
        #         num_patches_x=context_view_data["cameras"].width,
        #         num_patches_y=context_view_data["cameras"].height,
        #         constant_scale=self.cfg.constant_scale,
        #         median_depths=median_depths,
        #     )

        #     def normalize_pose(cams: PerspectiveCameras):
        #         """not pure!"""
        #         cams.extrinsics = cams.extrinsics @ C2W0
        #         cams.extrinsics[..., :3, 3] *= rearrange(
        #             scene_scale, "... -> ... () ()"
        #         )
        #         return cams

        #     context_view_data["cameras"] = normalize_pose(context_view_data["cameras"])
        #     if context_view_data["depth"] is not None:
        #         context_view_data["depth"] *= scene_scale
        #     if target_view_data is not None:
        #         target_view_data["cameras"] = normalize_pose(
        #             target_view_data["cameras"]
        #         )
        #         if target_view_data["depth"] is not None:
        #             target_view_data["depth"] *= scene_scale
        #     if novel_view_data is not None:
        #         novel_view_data["cameras"] = normalize_pose(novel_view_data["cameras"])
        #         if novel_view_data["depth"] is not None:
        #             novel_view_data["depth"] *= scene_scale

        return {
            "context": context_view_data,
            "target": target_view_data,
            "novel": novel_view_data,
            "scene": sequence_name,
            "category": category,
            "scene_scale": scene_scale,
            "scene_extent": scene_extent,
            "order_file_id": self.view_sampler.order_file_id,
        }

    def _get_scene_extent(self, sequence_id: int) -> float:
        n = len(self.rotations["annotations"][sequence_id])
        metadata = self.rotations["annotations"][sequence_id]

        R = torch.zeros(n, 3, 3)
        T = torch.zeros(n, 3)

        for i, ann in enumerate(metadata):
            R[i, ...] = torch.from_numpy(np.array(ann["R"].as_py()))
            T[i, ...] = torch.from_numpy(np.array(ann["T"].as_py()))

        cameras = PerspectiveCamerasPT3d(R=R, T=T)
        cc = cameras.get_camera_center()
        centeroid = torch.mean(cc, dim=0)
        diff = cc - centeroid

        norm = torch.norm(diff, dim=1)
        scale = torch.max(norm).item()

        return scale

    def _crop_image(self, image, bbox):
        image_crop = transforms.functional.crop(
            image,
            top=bbox[1],
            left=bbox[0],
            height=bbox[3] - bbox[1],
            width=bbox[2] - bbox[0],
        )
        return image_crop

    def _transform_intrinsic(self, image, bbox, principal_point, focal_length):
        half_box = np.array([image.width, image.height]).astype(np.float32) / 2
        org_scale = min(half_box).astype(np.float32)

        # Pixel coordinates
        principal_point_px = half_box - (np.array(principal_point) * org_scale)
        focal_length_px = np.array(focal_length) * org_scale
        principal_point_px -= bbox[:2]
        new_bbox = (bbox[2:] - bbox[:2]) / 2
        new_scale = min(new_bbox)

        # NDC coordinates
        new_principal_ndc = (new_bbox - principal_point_px) / new_scale
        new_focal_ndc = focal_length_px / new_scale

        return new_principal_ndc.astype(np.float32), new_focal_ndc.astype(np.float32)
