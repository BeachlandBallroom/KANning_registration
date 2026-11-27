"""MRI slices, volumes, masks, and pair datasets."""

import random
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from scipy.ndimage import binary_dilation
from torch.utils.data import DataLoader, Dataset

from .config import AUX_TAGS, IDENTITY_PROB, IMG_GLOB, SIZE, gold_mask_path, labels_path


def auto_brain_mask(img_tensor, n_bins=256, threshold_scale=0.5, dilate_iterations=1):
    img_np = img_tensor.numpy().flatten()

    non_zero = img_np[img_np > 0.001]
    if len(non_zero) < 100:
        non_zero = img_np

    hist, bin_edges = np.histogram(non_zero, bins=n_bins, range=(float(non_zero.min()), float(non_zero.max())))
    bin_centers = (bin_edges[:-1] + bin_edges[1:]) / 2

    max_between_class_variance = 0
    optimal_threshold = 0.1

    for i in range(1, n_bins):
        w0 = hist[:i].sum()
        w1 = hist[i:].sum()
        if w0 == 0 or w1 == 0:
            continue

        mu0 = (hist[:i] * bin_centers[:i]).sum() / w0
        mu1 = (hist[i:] * bin_centers[i:]).sum() / w1
        between_class_variance = w0 * w1 * (mu0 - mu1) ** 2

        if between_class_variance > max_between_class_variance:
            max_between_class_variance = between_class_variance
            optimal_threshold = bin_centers[i]

    threshold = optimal_threshold * threshold_scale

    min_allowed = np.quantile(img_np, 0.02)
    threshold = max(threshold, min_allowed)

    mask = (img_tensor > threshold).numpy()

    if dilate_iterations > 0:
        mask = binary_dilation(mask, iterations=dilate_iterations)

    return torch.from_numpy(mask).float()


def _normalize_mri(image):
    image = torch.from_numpy(np.array(image, copy=True)).float()
    image = (image - image.mean()) / (image.std() + 1e-8)
    return (torch.clamp(image, -3.0, 3.0) + 3.0) / 6.0


def prepare_mri_2d(image, size=(256, 256)):
    """Apply the 2D training preprocessing to one axial slice."""
    image = _normalize_mri(image)
    mask = auto_brain_mask(image)
    image = F.interpolate(image[None, None], size=size, mode="bilinear")[0]
    mask = F.interpolate(mask[None, None], size=size, mode="nearest")[0]
    return image * mask, mask


def prepare_mri_3d(image, size=(128, 128, 128)):
    """Apply the 3D training preprocessing to one volume."""
    image = _normalize_mri(image)
    mask = auto_brain_mask(image)
    image = F.interpolate(image[None, None], size=size, mode="trilinear", align_corners=False)[0]
    mask = F.interpolate(mask[None, None], size=size, mode="nearest")[0]
    return image * mask, mask


class MRIDataset(Dataset):
    def __init__(self, root_dir, size=(256, 256)):
        import nibabel as nib
        self.root_dir = Path(root_dir)
        self.size = size
        self.data = []

        # Ищем все .nii файлы напрямую в папке (не .nii.gz)
        file_list = sorted(list(self.root_dir.glob("*.nii.gz")))
        
        print(f"Loading data from {root_dir}...")
        for img_path in file_list:
            # 1. ПЕРЕНОСИМ PRINT В НАЧАЛО: узнаем, на ком реально падаем
            print(f"Processing: {img_path.name} ...", end=" ")

            try:
                # Читаем только метаданные .nii (в ОЗУ ничего тяжелого не грузится)
                img_nifti = nib.load(str(img_path))
                
                if len(img_nifti.shape) < 3:
                    print(f" -> [ПРОПУСК] Ожидалось 3D, получено {img_nifti.shape}")
                    continue
                
                # Находим индекс центрального среза
                z = img_nifti.shape[2] // 2
                
                # ВАЖНО: Читаем ТОЛЬКО нужный срез напрямую, игнорируя остальной объем.
                # np.array(...) принудительно переводит этот кусочек в numpy
                slice_2d = np.array(img_nifti.dataobj[:, :, z])
                
                img_t, mask_t = prepare_mri_2d(slice_2d, size)

                self.data.append((img_t, mask_t))
                print("-> Успешно")

            except Exception as e:
                print(f"-> [ОШИБКА]: {e}")

        print(f"\nTotal images loaded from {root_dir}: {len(self.data)}")
        self.num_images = len(self.data)

    def __len__(self):
        return self.num_images

    def __getitem__(self, idx):
        # Логика выбора пары (15% шанс выбрать то же самое изображение для теста идентичности)
        if random.random() < 0.15:
            idx2 = idx
        else:
            idx2 = np.random.randint(self.num_images)
            
        img1, mask1 = self.data[idx]
        img2, mask2 = self.data[idx2]
        
        return img1, img2, mask1, mask2


class MRIDataset3D(Dataset):
    def __init__(self, root_dir, size=(64, 64, 64)):
        import nibabel as nib
        self.root_dir = Path(root_dir)
        self.size = size
        self.data = []

        file_list = sorted(list(self.root_dir.glob("*.nii.gz")))
        
        print(f"Loading data from {root_dir}...")
        for img_path in file_list:
            print(f"Processing: {img_path.name} ...", end=" ")

            try:
                img_nifti = nib.load(str(img_path))
                
                if len(img_nifti.shape) < 3:
                    print(f" -> [ПРОПУСК] Ожидалось 3D, получено {img_nifti.shape}")
                    continue
                
                vol_3d = np.array(img_nifti.dataobj)
                img_t, mask_t = prepare_mri_3d(vol_3d, size)

                self.data.append((img_t, mask_t))
                print("-> Успешно")

            except Exception as e:
                print(f"-> [ОШИБКА]: {e}")

        print(f"\nTotal images loaded from {root_dir}: {len(self.data)}")
        self.num_images = len(self.data)

    def __len__(self):
        return self.num_images

    def __getitem__(self, idx):
        if random.random() < 0.15:
            idx2 = idx
        else:
            idx2 = np.random.randint(self.num_images)
            
        img1, mask1 = self.data[idx]
        img2, mask2 = self.data[idx2]
        
        return img1, img2, mask1, mask2

# Comparative experiment: data

def load_nii(path):
    import nibabel as nib
    v = torch.from_numpy(np.asarray(nib.load(str(path)).dataobj).astype(np.float32))
    return v[..., 0] if v.ndim > 3 else v


def resize(v, mode):
    kw = {"align_corners": False} if mode == "trilinear" else {}
    return F.interpolate(v[None, None], size=SIZE, mode=mode, **kw)[0]          # (1, D, H, W)


class Volumes:
    """Все тома сплита, ресэмплированные до SIZE; маски хранятся как uint8, метки как int16."""
    def __init__(self, root):
        self.items = []
        files = [p for p in sorted(Path(root).glob(IMG_GLOB)) if not any(t in p.name for t in AUX_TAGS)]
        print(f"{root}: {len(files)} томов")
        for p in files:
            v = load_nii(p)
            if v.ndim < 3:
                continue
            v = torch.clamp((v - v.mean()) / (v.std() + 1e-8), -3.0, 3.0)
            v = (v + 3.0) / 6.0
            otsu = resize(auto_brain_mask(v), "nearest")
            img = resize(v, "trilinear") * otsu
            gp, lp = gold_mask_path(p), labels_path(p)
            self.items.append(dict(
                name=p.name.replace(".nii.gz", ""), img=img, otsu=otsu.to(torch.uint8),
                gold=(resize(load_nii(gp), "nearest") > 0.5).to(torch.uint8) if gp.exists() else None,
                labels=resize(load_nii(lp), "nearest").to(torch.int16) if lp.exists() else None))
        if self.items and self.items[0]["gold"] is None:
            print("[WARN] эталонные маски не найдены -> Dice только по Otsu-маскам (круговая оценка, см. gold_mask_path)")

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        return self.items[i]


def make_pairs(n, k):
    """Детерминированные пары: том i как moving, партнёры i+1..i+k (по кругу). Без identity."""
    return [(i, (i + d) % n) for i in range(n) for d in range(1, k + 1)]


class TrainPairs(Dataset):
    def __init__(self, vols):
        self.v = vols

    def __len__(self):
        return len(self.v)

    def __getitem__(self, i):
        j = i if random.random() < IDENTITY_PROB else np.random.randint(len(self.v))
        return self.v[i]["img"], self.v[j]["img"]


class FixedPairs(Dataset):
    def __init__(self, vols, pairs):
        self.v, self.p = vols, pairs

    def __len__(self):
        return len(self.p)

    def __getitem__(self, k):
        i, j = self.p[k]
        return self.v[i]["img"], self.v[j]["img"]


# ==========================================
# Модель
# ==========================================
