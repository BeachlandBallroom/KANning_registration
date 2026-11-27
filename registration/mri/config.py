"""Configurations for the original MRI training runs."""

import random
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch


@dataclass(frozen=True)
class MRIConfig:
    dimension: int
    kan: bool
    model_path: str
    train_dir: str = "dataset/train"
    val_dir: str = "dataset/validation"
    affine_epochs: int = 0
    deformable_epochs: int = 0
    lr: float = 1e-3
    lambda_param: float = 0.5

    @property
    def total_epochs(self):
        return self.affine_epochs + self.deformable_epochs


MRI_2D_CONV = MRIConfig(2, False, "weights_2d_1707.pth")
MRI_2D_FASTKAN = MRIConfig(2, True, "weights_2d_kan_1707.pth")
MRI_3D_CONV = MRIConfig(3, False, "weights_3d_1909.pth", affine_epochs=100)
MRI_3D_KAN = MRIConfig(3, True, "weights_3d_fastkan_1909.pth", affine_epochs=100)

# Comparative experiment: config

# ==========================================
# Конфигурация
# ==========================================
TRAIN_DIR = "dataset/train"
VAL_DIR = "dataset/validation"    # выбор чекпоинта / LR-планировщик + итоговая статистика по всем парам
TEST_DIR = "dataset/test"         # дополнительная независимая оценка, если папка существует
IMG_GLOB = "*.nii.gz"
AUX_TAGS = ("mask", "labels")     # файлы с такими подстроками в имени — не изображения
OUT_DIR = Path("runs_mri")


def gold_mask_path(p):
    """Эталонная маска NFBS для изображения p. Подправьте под своё именование файлов."""
    return p.with_name(p.name.replace("_brain.nii.gz", "_brainmask.nii.gz"))


def labels_path(p):
    """Опционально: карта структур (например, SynthSeg) рядом с изображением."""
    return p.with_name(p.name.replace(".nii.gz", "_labels.nii.gz"))


SIZE = (128, 128, 128)
BATCH_SIZE, LR = 1, 1e-3
AFFINE_EPOCHS, DEFORM_EPOCHS = 50, 50   # в загруженном скрипте DEFORM_EPOCHS = 0 (т.е. affine-only!)
LAMBDA_SMOOTH = 0.5                      # в загруженном скрипте 0.5 (в статье указано 0.2 — сверьте)
PAIRS_PER_VOLUME = 5                     # число партнёров для независимого test; validation оценивается по всем парам
IDENTITY_PROB = 0.15
COARSE_SIZE = (64, 64, 64)

KAN_LAYERS = {"none": set(), "last2": {2, 3}, "last3": {1, 2, 3}, "all": {0, 1, 2, 3}}

# iters=1, fine=1 воспроизводит загруженный скрипт (одно аффинное предсказание, без каскада).
# iters=4, fine=2, separate=True — каскад, как описан в статье для обоих use case.
CONFIGS = {
    "conv":        dict(kan="none",  iters=1, fine=1, separate=False, head_lr=1.0),
    "kan4":        dict(kan="all",   iters=1, fine=1, separate=False, head_lr=1.0),  # = загруженный скрипт
    "kan2":        dict(kan="last2", iters=1, fine=1, separate=False, head_lr=1.0),
    "kan4_head02": dict(kan="all",   iters=1, fine=1, separate=False, head_lr=0.2),
    "conv_casc":   dict(kan="none",  iters=4, fine=2, separate=True,  head_lr=1.0),
    "kan4_casc":   dict(kan="all",   iters=4, fine=2, separate=True,  head_lr=1.0),
}

KEY_METRICS = ["dice_gold_full", "dice_gold_affine", "dice_otsu_full", "dice_otsu_affine",
               "dice_lab_full", "dice_lab_affine", "ncc_roi_full", "centroid_dist_full", "jac_nonpos_pct"]


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


# ==========================================
# Данные
# ==========================================
