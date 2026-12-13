# 3DiffGS: 3D Gaussian Splats from Unposed Images using Ray Diffusion

Abhigyan Bhusal, Bishad Koju, Danda Pani Paudel, François Rameau. BMVC 2026.

[Paper](https://www.bmva-archive.org.uk/bmvc/2026/assets/papers/01187.pdf)

## Setup

```bash
git clone --recursive https://github.com/abhigyan7/3DiffGS
cd 3DiffGS
conda env create -f environment.yml
conda activate 3diffgs
pip install -r requirements.txt
pip install --no-build-isolation ./thirdparty/gsplat \
    "git+https://github.com/facebookresearch/pytorch3d.git@75ebeeaea0908c5527e7b1e305fbc7681382db47"
```

## Data

Download and preprocess [CO3Dv2](https://github.com/facebookresearch/co3d):

```bash
export CO3D_DIR=/path/to/co3d
export CO3D_ANNOTATION_DIR=/path/to/co3d_annotations
bash data/setup_co3d.sh
```

Get the weights and evaluation view orders from [Releases](https://github.com/abhigyan7/3DiffGS/releases):

```bash
unzip 3diffgs_co3d.zip -d weights
unzip co3d_order_paths.zip -d data
```

## Evaluation

```bash
python -m rwd.main +exps=eval_unseen checkpointing.load=weights/3diffgs_co3d.ckpt
python -m rwd.main +exps=eval_seen checkpointing.load=weights/3diffgs_co3d.ckpt
```

## Training

```bash
python -m rwd.main +exps=3diffgs_co3d
```

## Acknowledgements

This code builds on [DiffusionSfM](https://github.com/QitaoZhao/DiffusionSfM) and
[RayDiffusion](https://github.com/jasonyzhang/RayDiffusion), and uses [gsplat](https://github.com/nerfstudio-project/gsplat).
The evaluation view orders are from [RelPose++](https://github.com/amyxlase/relpose-plus-plus).

## Citation

```bibtex
@inproceedings{bhusal20263diffgs,
  title     = {3DiffGS: 3D Gaussian Splats from Unposed Images using Ray Diffusion},
  author    = {Bhusal, Abhigyan and Koju, Bishad and Paudel, Danda Pani and Rameau, Fran{\c{c}}ois},
  booktitle = {British Machine Vision Conference (BMVC)},
  publisher = {BMVA},
  year      = {2026},
  url       = {https://www.bmva-archive.org.uk/bmvc/2026/assets/papers/01187.pdf}
}
```
