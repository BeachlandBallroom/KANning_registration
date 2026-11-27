# KANning Registration

Research code for affine and deformable registration of optical aerial images and brain MRI. The repository includes convolutional and Kolmogorov–Arnold Network (KAN) variants, comparative experiments, and a command for registering an image pair with trained weights.

## Publication

This code is used in the article **“[Sensor-Agnostic Image Registration: A KAN-Enhanced Cascade for Optical and Magnetic Resonance Sensors](https://www.mdpi.com/1424-8220/26/23/7397)”** by Ivan Granin and Nikita Davydov, *Sensors* **2026**, 26(23), 7397. [DOI: 10.3390/s26237397](https://doi.org/10.3390/s26237397).

The article studies optical Earth observation images (2D) and brain MRI volumes (3D). The repository also retains 2D MRI variants.

## Project layout

```text
run.py                     Register one image pair with trained weights
requirements.txt           Python dependencies, including KAN layers
registration/
  __main__.py               Training and experiment CLI
  statistics.py             Shared bootstrap and Holm correction
  aerial/
    config.py               Training and experiment settings
    data.py                 PNG loading and preprocessing
    models.py               Conv and KAN registration models
    metrics.py              Losses and evaluation metrics
    train.py                Training, validation, and diagnostics
    external.py             Evaluation of external methods
    statistics.py           Result aggregation
    cli.py                  Comparative experiment CLI
  mri/
    config.py               Training and experiment settings
    data.py                 NIfTI loading, masks, and preprocessing
    models.py               2D and 3D Conv/KAN registration models
    metrics.py              Losses and evaluation metrics
    train.py                Training, validation, and visualizations
    external.py             Evaluation of external methods
    statistics.py           Result aggregation
    cli.py                  Comparative experiment CLI
reg_*.py                    Compatibility entry points for the original scripts
tests/                      Model and inference checks
```

## Installation

Use Python 3.10 or newer and Git. From the repository root, install the dependencies:

```bash
python -m pip install -r requirements.txt
```

This installs the KAN layers from the upstream repositories at pinned commits. The same layers are available when installing this project as a package with `python -m pip install ".[kan]"`. The project uses:

| Layer | Used by | Upstream source |
| --- | --- | --- |
| `ConvKAN` (`convkan`) | Aerial KAN models | [StarostinV/convkan](https://github.com/StarostinV/convkan/tree/master) |
| `FastKANLayer` (`fastkan`) | 2D MRI KAN model | [ZiyaoLi/fast-kan](https://github.com/ZiyaoLi/fast-kan) |
| `effConvKAN3D` (`ConvKAN3D`) | 3D MRI KAN models | [FirasBDarwish/ConvKAN3D](https://github.com/FirasBDarwish/ConvKAN3D/tree/main) |

The layer implementations remain in their upstream projects; this repository imports them as dependencies.

## Training and experiments

Run commands from the repository root because dataset and output paths are relative to the current directory. MRI data are expected under `dataset/train` and `dataset/validation`. Aerial image pairs are expected under `aerial/train` and `aerial/validation`, with filenames ending in `_R.png` (reference) and `_T.png` (moving).

```bash
python -m registration aerial-conv
python -m registration aerial-kan
python -m registration mri-3d-conv
python -m registration mri-3d-kan
python -m registration aerial-experiment --configs conv_sep kan3_sep --seeds 0 1 2
python -m registration mri-experiment --configs conv kan4 --seeds 0 1 2
```

The original `reg_*.py` commands remain available. Edit `registration/aerial/config.py` or `registration/mri/config.py` to change data paths and training settings. Datasets and model weights are not included in this repository.

## Register a pair with trained weights

Use `run.py` with a moving image, a fixed reference image, and a checkpoint:

```bash
python run.py --pipeline aerial-conv --moving aerial/test/scene_T.png --fixed aerial/test/scene_R.png --weights weights_aerial_all_1709.pth --output results/scene_registered.png
python run.py --pipeline mri-3d-conv --moving dataset/test/moving.nii.gz --fixed dataset/test/fixed.nii.gz --weights weights_3d_1909.pth --output results/registered.nii.gz
python run.py --pipeline mri-experiment --config kan4 --moving dataset/test/moving.nii.gz --fixed dataset/test/fixed.nii.gz --weights runs_mri/kan4/seed0/weights.pth --output results/registered_kan4.nii.gz
```

Run `python run.py --help` for all pipeline names and options. For the standard training runs, `--weights` defaults to the path in `config.py`. Experiment checkpoints require `--weights` and a matching `--config`; the configuration can also be inferred from a path shaped like `runs_mri/<config>/seedN/weights.pth` or `runs/<config>/seedN/weights.pth`. Use `--affine-only` to save the output before deformable refinement, `--device cpu` or `--device cuda` to select a device, and `--overwrite` to replace an existing output.

Aerial results and 2D MRI central slices are saved as PNG files at the fixed image's original pixel dimensions. 3D MRI results are saved as NIfTI files at the fixed volume's original shape and affine. Output intensities retain the training normalization: 0–255 for PNG and approximately 0–1 for NIfTI.

## Checks

```bash
python -m unittest discover -s tests
```
