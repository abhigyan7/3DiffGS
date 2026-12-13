#! /usr/bin/env bash
set -e

train="apple backpack banana baseballbat baseballglove bench bicycle bottle bowl broccoli cake car carrot cellphone chair cup donut hairdryer handbag hydrant keyboard laptop microwave motorcycle mouse orange parkingmeter pizza plant stopsign teddybear toaster toilet toybus toyplane toytrain toytruck tv umbrella vase wineglass"
test="ball book couch frisbee hotdog kite remote sandwich skateboard suitcase"

mkdir -p "$CO3D_DIR" "$CO3D_ANNOTATION_DIR"

for category in $train $test; do
    python data/co3d/co3d/download_dataset.py \
        --download_categories $category \
        --download_folder "$CO3D_DIR" \
        --clear_archives_after_unpacking

    python data/preprocess_co3d.py \
        --category $category \
        --output_dir "$CO3D_ANNOTATION_DIR" \
        --co3d_v2_dir "$CO3D_DIR" \
        --precompute_bbox

    python data/preprocess_co3d.py \
        --category $category \
        --output_dir "$CO3D_ANNOTATION_DIR" \
        --co3d_v2_dir "$CO3D_DIR"
done
