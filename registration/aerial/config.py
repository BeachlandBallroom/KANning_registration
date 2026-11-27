"""Configurations for the original aerial training runs."""

import random
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch


aug_max_translate = 0.12
aug_max_rotate_deg = 20.0
aug_scale_range = (0.9, 1.1)
aug_prob = 0.2


@dataclass(frozen=True)
class AerialConfig:
    kan: bool
    model_path: str
    val_output_dir: Path
    diagnostics_csv: str
    train_dir: str = "aerial/train"
    val_dir: str = "aerial/validation"
    image_size: tuple[int, int] = (300, 300)
    batch_size: int = 2
    lr: float = 2e-4
    affine_epochs: int = 50
    deformable_epochs: int = 50
    lambda_param: float = 0.2
    n_affine_iters: int = 4
    n_fine_iters: int = 2
    coarse_size: tuple[int, int] = (96, 96)

    @property
    def total_epochs(self):
        return self.affine_epochs + self.deformable_epochs


AERIAL_CONV = AerialConfig(False, "weights_aerial_all_1709.pth", Path("val_deformable_results"), "val_deformable_diagnostics.csv")
AERIAL_KAN = AerialConfig(True, "weights_aerial_all_kan_1709.pth", Path("val_kan_results"), "val_kan_diagnostics.csv")

# Comparative experiment: config

# ==========================================
# Конфигурация
# ==========================================
TRAIN_DIR = "aerial/train"
VAL_DIR = "aerial/validation"     # выбор чекпоинта / LR-планировщик + итоговая статистика по всем парам
TEST_DIR = "aerial/test"          # дополнительная независимая оценка, если папка существует
GT_CSV = None                     # опционально: name,a11,a12,a13,a21,a22,a23 (см. load_gt)
OUT_DIR = Path("runs")

IMAGE_SIZE = (300, 300)
BATCH_SIZE = 2
LR = 2e-4
AFFINE_EPOCHS = 50
DEFORM_EPOCHS = 50
LAMBDA_SMOOTH = 0.2
N_ITERS, N_FINE, COARSE_SIZE = 4, 2, (96, 96)
AUG = dict(translate=0.12, rotate=20.0, scale=(0.9, 1.1), prob=0.2)

# Слои энкодера аффинной сети (4 свёртки с индексами 0..3), заменяемые на ConvKAN.
KAN_LAYERS = {"none": set(), "last2": {2, 3}, "last3": {1, 2, 3}, "all": {0, 1, 2, 3}}

# Что сравниваем. "kan3_sep" = конфигурация из вашего текущего скрипта.
CONFIGS = {
    "conv_sep":     dict(kan="none",  separate=True,  head_lr=0.2),  # Conv в том же рецепте, что KAN
    "conv_sep_lr1": dict(kan="none",  separate=True,  head_lr=1.0),
    "conv_shared":  dict(kan="none",  separate=False, head_lr=0.2),
    "kan3_sep":     dict(kan="last3", separate=True,  head_lr=0.2),
    "kan2_sep":     dict(kan="last2", separate=True,  head_lr=0.2),
    "kan4_sep":     dict(kan="all",   separate=True,  head_lr=0.2),
    "kan3_shared":  dict(kan="last3", separate=False, head_lr=0.2),
    "kan3_sep_lr1": dict(kan="last3", separate=True,  head_lr=1.0),
    # Чувствительность к гиперпараметрам KAN (проверьте имена аргументов в вашей версии convkan):
    "kan3_grid8":   dict(kan="last3", separate=True,  head_lr=0.2, kan_kwargs=dict(grid_size=8)),
    "kan3_order2":  dict(kan="last3", separate=True,  head_lr=0.2, kan_kwargs=dict(spline_order=2)),
}

KEY_METRICS = ["ncc_full", "psnr_full", "psnr_gm_full", "ncc_affine", "psnr_affine",
               "err_px_full", "err_px_affine", "jac_nonpos_pct"]


def scene_id(name):
    """ID сцены из имени пары, напр. 'qh12_01_01' -> 'qh12'. Подправьте под своё именование."""
    return name.split("_")[0]


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


# ==========================================
# Данные
# ==========================================
