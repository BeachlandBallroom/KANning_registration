"""Run one of the registration pipelines from a single entry point."""

import argparse
import sys


def main():
    parser = argparse.ArgumentParser(description="Регистрация МРТ и аэроснимков")
    parser.add_argument(
        "pipeline",
        choices=(
            "mri-2d-conv", "mri-2d-fastkan", "mri-3d-conv", "mri-3d-kan",
            "aerial-conv", "aerial-kan", "mri-experiment", "aerial-experiment",
        ),
    )
    parser.add_argument("pipeline_args", nargs=argparse.REMAINDER)
    args = parser.parse_args()

    if args.pipeline == "mri-experiment":
        from registration.mri.cli import main as run
        sys.argv = [sys.argv[0], *args.pipeline_args]
        return run()
    if args.pipeline == "aerial-experiment":
        from registration.aerial.cli import main as run
        sys.argv = [sys.argv[0], *args.pipeline_args]
        return run()
    if args.pipeline_args:
        parser.error("Дополнительные аргументы доступны только экспериментальным пайплайнам")

    if args.pipeline.startswith("mri-"):
        from registration.mri import config
        if args.pipeline == "mri-2d-conv":
            from registration.mri.train import run_2d
            return run_2d(config.MRI_2D_CONV)
        if args.pipeline == "mri-2d-fastkan":
            from registration.mri.train import run_2d
            return run_2d(config.MRI_2D_FASTKAN)
        if args.pipeline == "mri-3d-conv":
            from registration.mri.train import run_3d
            return run_3d(config.MRI_3D_CONV)
        from registration.mri.train import run_3d
        return run_3d(config.MRI_3D_KAN)

    from registration.aerial import config
    from registration.aerial.train import run_legacy
    return run_legacy(config.AERIAL_KAN if args.pipeline == "aerial-kan" else config.AERIAL_CONV)


if __name__ == "__main__":
    main()
