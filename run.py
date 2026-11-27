"""Register one moving image to one fixed image using trained weights.

Run ``python run.py --help`` for pipeline names and arguments.
"""

import argparse
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image


PIPELINES = (
    "mri-2d-conv", "mri-2d-fastkan", "mri-3d-conv", "mri-3d-kan",
    "aerial-conv", "aerial-kan", "mri-experiment", "aerial-experiment",
)


def is_volume_pipeline(pipeline):
    return pipeline.startswith("mri-") and pipeline not in ("mri-2d-conv", "mri-2d-fastkan")


def validate_output(pipeline, output):
    if is_volume_pipeline(pipeline):
        if not (output.name.endswith(".nii.gz") or output.suffix == ".nii"):
            raise ValueError("Для MRI 3D укажите выходной файл .nii или .nii.gz")
    elif output.suffix.lower() != ".png":
        raise ValueError("Для MRI 2D и аэроснимков укажите выходной файл .png")


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description="Регистрация пары изображений с обученными весами")
    parser.add_argument("--pipeline", choices=PIPELINES, required=True)
    parser.add_argument("--moving", type=Path, required=True, help="изображение, которое нужно совместить")
    parser.add_argument("--fixed", type=Path, required=True, help="неподвижное эталонное изображение")
    parser.add_argument("--weights", type=Path, help="путь к .pth; для обычных запусков есть значение по умолчанию")
    parser.add_argument("--output", type=Path, required=True, help="PNG для 2D/аэроснимков, NIfTI для MRI 3D")
    parser.add_argument("--config", help="имя конфигурации для экспериментального чекпоинта")
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--affine-only", action="store_true", help="сохранить результат до деформируемого этапа")
    parser.add_argument("--overwrite", action="store_true", help="перезаписать существующий результат")
    return parser.parse_args(argv)


def choose_device(name):
    if name == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA запрошена, но недоступна")
    return torch.device("cuda" if name == "cuda" or name == "auto" and torch.cuda.is_available() else "cpu")


def experiment_config(configs, name, weights):
    if name is None:
        # runs[_mri]/<config>/seedN/weights.pth
        candidate = weights.parent.parent.name
        name = candidate if candidate in configs else None
    if name not in configs:
        raise ValueError("Для экспериментальных весов укажите --config: " + ", ".join(configs))
    return configs[name]


def build_model(pipeline, weights, config_name):
    """Return the exact architecture and input size used by the selected training run."""
    if pipeline.startswith("mri-"):
        from registration.mri import config
        from registration.mri.models import (
            ConvAffineNetwork2D, ConvAffineNetwork3D, FastKANAffineNetwork2D,
            KANAffineNetwork3D, RegistrationNetwork2D, RegistrationNetwork3D, RegNet3D,
        )

        if pipeline == "mri-experiment":
            cfg = experiment_config(config.CONFIGS, config_name, weights)
            model = RegNet3D(config.SIZE, cfg["kan"], cfg["iters"], cfg["fine"], cfg["separate"])
            return model, config.SIZE, weights
        if config_name is not None:
            raise ValueError("--config применим только к экспериментальным весам")
        presets = {
            "mri-2d-conv": (config.MRI_2D_CONV, ConvAffineNetwork2D),
            "mri-2d-fastkan": (config.MRI_2D_FASTKAN, FastKANAffineNetwork2D),
            "mri-3d-conv": (config.MRI_3D_CONV, ConvAffineNetwork3D),
            "mri-3d-kan": (config.MRI_3D_KAN, KANAffineNetwork3D),
        }
        cfg, affine_cls = presets[pipeline]
        size = (256, 256) if cfg.dimension == 2 else (128, 128, 128)
        model = (RegistrationNetwork2D(size, affine_cls) if cfg.dimension == 2
                 else RegistrationNetwork3D(size, affine_cls))
        return model, size, weights or Path(cfg.model_path)

    from registration.aerial import config
    from registration.aerial.models import (
        AffineRegistrationNetwork, ConvAffineNetwork, KANAffineNetwork, RegNet,
    )

    if pipeline == "aerial-experiment":
        cfg = experiment_config(config.CONFIGS, config_name, weights)
        model = RegNet(config.IMAGE_SIZE, cfg["kan"], cfg.get("kan_kwargs"), cfg["separate"])
        return model, config.IMAGE_SIZE, weights
    if config_name is not None:
        raise ValueError("--config применим только к экспериментальным весам")
    cfg = config.AERIAL_KAN if pipeline == "aerial-kan" else config.AERIAL_CONV
    affine_cls = KANAffineNetwork if cfg.kan else ConvAffineNetwork
    model = AffineRegistrationNetwork(
        cfg.image_size, cfg.coarse_size, cfg.n_affine_iters, cfg.n_fine_iters,
        affine_cls=affine_cls,
    )
    return model, cfg.image_size, weights or Path(cfg.model_path)


def load_weights(model, path, device):
    if not path.is_file():
        raise FileNotFoundError(f"Веса не найдены: {path}")
    checkpoint = torch.load(path, map_location=device, weights_only=True)
    state = checkpoint["model"] if isinstance(checkpoint, dict) and "model" in checkpoint else checkpoint
    model.load_state_dict(state, strict=True)
    return model.to(device).eval()


def load_mri_pair(moving, fixed, size):
    import nibabel as nib
    from registration.mri.data import prepare_mri_2d, prepare_mri_3d

    moving_image, fixed_image = nib.load(str(moving)), nib.load(str(fixed))
    if len(size) == 2:
        if len(moving_image.shape) != 3 or len(fixed_image.shape) != 3:
            raise ValueError("Для MRI 2D нужны два 3D NIfTI-объёма")
        moving_array = np.asarray(moving_image.dataobj[:, :, moving_image.shape[2] // 2])
        fixed_array = np.asarray(fixed_image.dataobj[:, :, fixed_image.shape[2] // 2])
        source, _ = prepare_mri_2d(moving_array, size)
        target, _ = prepare_mri_2d(fixed_array, size)
        native_size = fixed_array.shape
    else:
        moving_array = np.asarray(moving_image.dataobj)
        fixed_array = np.asarray(fixed_image.dataobj)
        if moving_array.ndim != 3 or fixed_array.ndim != 3:
            raise ValueError("Для MRI 3D нужны два 3D NIfTI-объёма")
        source, _ = prepare_mri_3d(moving_array, size)
        target, _ = prepare_mri_3d(fixed_array, size)
        native_size = fixed_array.shape
    return source[None], target[None], native_size, fixed_image


def load_aerial_pair(moving, fixed, size):
    from registration.aerial.data import prepare_aerial

    source = prepare_aerial(moving, size)
    target = prepare_aerial(fixed, size)
    with Image.open(fixed) as image:
        native_size = (image.height, image.width)
    return source[None], target[None], native_size, None


def save_result(warped, native_size, reference, output, pipeline):
    output = Path(output)
    validate_output(pipeline, output)
    if is_volume_pipeline(pipeline):
        import nibabel as nib

        resized = F.interpolate(warped.cpu(), size=native_size, mode="trilinear", align_corners=False)
        array = resized[0, 0].numpy().astype(np.float32)
        nib.save(nib.Nifti1Image(array, reference.affine), str(output))
    else:
        resized = F.interpolate(warped.cpu(), size=native_size, mode="bilinear", align_corners=False)
        array = (resized[0, 0].clamp(0, 1).numpy() * 255).round().astype(np.uint8)
        Image.fromarray(array, mode="L").save(output)


def main(argv=None):
    args = parse_args(argv)
    validate_output(args.pipeline, args.output)
    for path in (args.moving, args.fixed):
        if not path.is_file():
            raise FileNotFoundError(f"Изображение не найдено: {path}")
    if args.output.exists() and not args.overwrite:
        raise FileExistsError(f"Результат уже существует: {args.output}. Для перезаписи укажите --overwrite")
    if args.pipeline.endswith("experiment") and args.weights is None:
        raise ValueError("Для экспериментального запуска нужен --weights")

    device = choose_device(args.device)
    model, size, weights = build_model(args.pipeline, args.weights, args.config)
    model = load_weights(model, weights, device)
    if args.pipeline.startswith("mri-"):
        source, target, native_size, reference = load_mri_pair(args.moving, args.fixed, size)
    else:
        source, target, native_size, reference = load_aerial_pair(args.moving, args.fixed, size)

    with torch.inference_mode():
        _, _, full, affine = model(source.to(device), target.to(device))
        warped = affine if args.affine_only else full
    args.output.parent.mkdir(parents=True, exist_ok=True)
    save_result(warped, native_size, reference, args.output, args.pipeline)
    print(f"Результат сохранён: {args.output} ({device})")
    return args.output


if __name__ == "__main__":
    main()
