"""Paired aerial PNG loading and train augmentation."""

import math
import random
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from PIL import Image
from torch.utils.data import DataLoader, Dataset

from .config import (
    AUG,
    IMAGE_SIZE,
    aug_max_rotate_deg,
    aug_max_translate,
    aug_prob,
    aug_scale_range,
    scene_id,
)


def prepare_aerial(path, size=(300, 300)):
    """Load a grayscale PNG with the preprocessing used during training."""
    image = Image.open(path).convert("L")
    if image.size != size:
        image = image.resize(size, Image.BILINEAR)
    tensor = torch.from_numpy(np.array(image, dtype=np.float32) / 255.0).unsqueeze(0)
    tensor = (tensor - tensor.mean()) / (tensor.std() + 1e-8)
    return (torch.clamp(tensor, -3.0, 3.0) + 3.0) / 6.0


class AerialPairDataset(Dataset):
    def __init__(self, root_dir, size=(300, 300), augment=False):
        self.root_dir = Path(root_dir)
        self.size = size
        self.augment = augment
        self.pairs = []

        r_files = sorted(set(self.root_dir.glob("*_R.png")) | set(self.root_dir.glob("*_R.PNG")))

        print(f"Поиск пар в {root_dir}...")
        for r_path in r_files:
            stem = r_path.stem
            base_name = stem[:-2]
            t_name = f"{base_name}_T{r_path.suffix}"
            t_path = r_path.parent / t_name

            if t_path.exists():
                self.pairs.append((r_path, t_path))
            else:
                print(f"[WARN] Пропущено: найдено {r_path.name}, но отсутствует пара {t_name}")

        print(f"Успешно сформировано пар: {len(self.pairs)}")

    def __len__(self):
        return len(self.pairs)

    def _load_and_preprocess(self, path):
        return prepare_aerial(path, self.size)

    def _random_affine_perturb(self, img_t):
        """Синтетически "разбалтываем" изображение, чтобы сеть видела
        больше вариантов величины рассогласования, чем есть в реальных 348 парах."""
        angle = math.radians(random.uniform(-aug_max_rotate_deg, aug_max_rotate_deg))
        scale = random.uniform(*aug_scale_range)
        tx = random.uniform(-aug_max_translate, aug_max_translate)
        ty = random.uniform(-aug_max_translate, aug_max_translate)

        cos_a, sin_a = math.cos(angle) * scale, math.sin(angle) * scale
        theta = torch.tensor([[cos_a, -sin_a, tx],
                               [sin_a, cos_a, ty]], dtype=torch.float32).unsqueeze(0)

        grid = F.affine_grid(theta, size=(1, *img_t.shape), align_corners=True)
        warped = F.grid_sample(img_t.unsqueeze(0), grid, align_corners=True, mode='bilinear')
        return warped.squeeze(0)

    def __getitem__(self, idx):
        r_path, t_path = self.pairs[idx]
        ref_img = self._load_and_preprocess(r_path)
        mov_img = self._load_and_preprocess(t_path)

        if self.augment and random.random() < aug_prob:
            mov_img = self._random_affine_perturb(mov_img)

        name = r_path.stem[:-2]
        return mov_img, ref_img, name

# Comparative experiment: data

class PairDataset(Dataset):
    """Пары *_R.png (reference) / *_T.png (moving), как в исходном скрипте."""
    def __init__(self, root, augment=False):
        root = Path(root)
        self.augment = augment
        r_files = sorted(set(root.glob("*_R.png")) | set(root.glob("*_R.PNG")))
        self.pairs = []
        for r in r_files:
            t = r.parent / f"{r.stem[:-2]}_T{r.suffix}"
            if t.exists():
                self.pairs.append((r, t))
            else:
                print(f"[WARN] нет пары для {r.name}")
        print(f"{root}: {len(self.pairs)} пар")

    def __len__(self):
        return len(self.pairs)

    @staticmethod
    def load(path):
        return prepare_aerial(path, IMAGE_SIZE[::-1])

    @staticmethod
    def perturb(x):
        a = math.radians(random.uniform(-AUG["rotate"], AUG["rotate"]))
        s = random.uniform(*AUG["scale"])
        tx, ty = (random.uniform(-AUG["translate"], AUG["translate"]) for _ in range(2))
        theta = torch.tensor([[math.cos(a) * s, -math.sin(a) * s, tx],
                              [math.sin(a) * s, math.cos(a) * s, ty]]).unsqueeze(0)
        grid = F.affine_grid(theta, size=(1, *x.shape), align_corners=True)
        return F.grid_sample(x.unsqueeze(0), grid, align_corners=True).squeeze(0)

    def __getitem__(self, i):
        r, t = self.pairs[i]
        ref, mov = self.load(r), self.load(t)
        if self.augment and random.random() < AUG["prob"]:
            mov = self.perturb(mov)
        return mov, ref, r.stem[:-2]


def check_scene_overlap(sets):
    """Предупреждает, если одна сцена попала в разные сплиты (утечка)."""
    scenes = {k: {scene_id(p[0].stem[:-2]) for p in ds.pairs} for k, ds in sets.items()}
    for a, b in [("train", "val"), ("train", "test"), ("val", "test")]:
        both = scenes[a] & scenes[b]
        if both:
            print(f"[WARN] сцены одновременно в {a} и {b}: {sorted(both)[:10]} -> утечка данных")


def load_gt(path):
    """CSV: name,a11,a12,a13,a21,a22,a23 — GT как backward-map в нормализованных координатах
    [-1,1] (та же конвенция, что у theta и F.affine_grid): координаты reference -> координаты moving."""
    if not path or not Path(path).exists():
        return {}
    df = pd.read_csv(path)
    return {r["name"]: torch.tensor([[r["a11"], r["a12"], r["a13"]],
                                     [r["a21"], r["a22"], r["a23"]]], dtype=torch.float32).unsqueeze(0)
            for _, r in df.iterrows()}


# ==========================================
# Модель
# ==========================================
