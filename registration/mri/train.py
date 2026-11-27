"""MRI training, evaluation, and visualizations."""

import copy
import json
import os
import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

from .config import (
    AFFINE_EPOCHS,
    BATCH_SIZE,
    DEFORM_EPOCHS,
    LR,
    OUT_DIR,
    PAIRS_PER_VOLUME,
    SIZE,
    set_seed,
)
from .data import FixedPairs, MRIDataset, MRIDataset3D, TrainPairs, make_pairs
from .metrics import (
    centroid_dist,
    compute_loss,
    compute_tre_com,
    compute_tre_com_2d,
    dice,
    dice_coefficient,
    dice_labels,
    gradient_loss,
    gradient_loss_3d,
    jacobian_stats,
    ncc_loss,
    ncc_loss_3d,
    ncc_masked,
    warp_vol,
)
from .models import (
    ConvAffineNetwork2D,
    ConvAffineNetwork3D,
    FastKANAffineNetwork2D,
    KANAffineNetwork3D,
    RegNet3D,
    RegistrationNetwork2D,
    RegistrationNetwork3D,
)


# 2D MRI

def run_2d(config):
    train_dir, val_dir = config.train_dir, config.val_dir
    model_path, lr = config.model_path, config.lr
    affine_epochs, total_epochs = config.affine_epochs, config.total_epochs
    lambda_param = config.lambda_param
    affine_cls = FastKANAffineNetwork2D if config.kan else ConvAffineNetwork2D
    print("Torch version:", torch.version)
    print("CUDA available:", torch.cuda.is_available())
    print("CUDA version (torch):", torch.version.cuda)
    print("Device count:", torch.cuda.device_count())
    device = "cuda"
    image_size = (256, 256)
    batch_size = 1
    print(f"Running on {device} with {torch.get_num_threads()} threads")

    train_dataset = MRIDataset(train_dir, image_size)
    val_dataset = MRIDataset(val_dir, image_size)

    train_dataloader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    val_dataloader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)

    model = RegistrationNetwork2D(image_size, affine_cls=affine_cls).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', factor=0.5, patience=5)

    best_loss = float('inf')
    start_epoch = 0

    history_train = []
    history_val = []

    # 3. Загрузка лучшей модели при перезапуске
    if os.path.exists(model_path):
        print(f"Loading checkpoint from {model_path}...")
        checkpoint = torch.load(model_path, map_location=device)
        model.load_state_dict(checkpoint["model"])
        optimizer.load_state_dict(checkpoint["optimizer"])
        best_loss = checkpoint.get("best_loss", float('inf'))
        start_epoch = checkpoint.get("epoch", 0) + 1
        print(f"Resuming from epoch {start_epoch} with best loss {best_loss:.5f}")
    else:
        print("Training from scratch")

    # -------------------------
    # Цикл обучения
    # -------------------------
    # Вычисляем конечную эпоху для текущего запуска
    end_epoch = start_epoch + total_epochs

    for epoch in range(start_epoch, end_epoch):
        model.train()
        epoch_loss = 0

        # Вычисляем, какая это эпоха относительно текущего запуска (от 0 до total_epochs)
        current_run_epoch = epoch - start_epoch

        # Логика переключения этапов теперь опирается на current_run_epoch
        if current_run_epoch < affine_epochs:
            phase = "Affine Only"
            model.affine_net.requires_grad_(True)
            model.unet.requires_grad_(False)
        else:
            phase = "Deformable Only"
            model.affine_net.requires_grad_(False)
            model.unet.requires_grad_(True)

        for src_img, tgt_img, src_mask, tgt_mask in train_dataloader:
            src_img = src_img.to(device)
            tgt_img = tgt_img.to(device)
            src_mask = src_mask.to(device)
            tgt_mask = tgt_mask.to(device)
            src_img = src_img * src_mask
            tgt_img = tgt_img * tgt_mask
            optimizer.zero_grad(set_to_none=True)

            theta, displacement, warped_final, warped_affine = model(src_img, tgt_img)

            if current_run_epoch < affine_epochs:
                loss = ncc_loss(warped_affine, tgt_img)
            else:
                loss_sim = ncc_loss(warped_final, tgt_img)
                loss_grad = gradient_loss(displacement)
                loss = loss_sim + lambda_param * loss_grad

            identity_theta = torch.tensor([[1, 0, 0], [0, 1, 0]], dtype=theta.dtype, device=theta.device)

            identity_theta = identity_theta.unsqueeze(0).expand_as(theta)

            affine_reg_loss = F.mse_loss(theta, identity_theta)
            
            affine_reg_lambda = 0.0001
            
            loss += affine_reg_lambda * affine_reg_loss
            
            loss.backward()
            optimizer.step()
            
            epoch_loss += loss.item()
            
        avg_loss = epoch_loss / len(train_dataloader)
        history_train.append(avg_loss)
        scheduler.step(avg_loss) # Сообщаем планировщику текущий лосс

        # Сохранение ТОЛЬКО если лосс улучшился
        if avg_loss < best_loss:
            print(f"  -> Loss improved from {best_loss:.5f} to {avg_loss:.5f}. Saving checkpoint.")
            best_loss = avg_loss
            torch.save({
                "model": model.state_dict(),
                "optimizer": optimizer.state_dict(),
                "epoch": epoch,
                "best_loss": best_loss
            }, model_path)

        # -------------------------
        # ВАЛИДАЦИЯ
        # -------------------------
        model.eval()

        val_loss = 0
        val_dice = 0
        num_batches = 0

        with torch.no_grad():
            for src_img, tgt_img, src_mask, tgt_mask in val_dataloader:
                src_img = src_img.to(device)
                tgt_img = tgt_img.to(device)
                src_mask = src_mask.to(device)
                tgt_mask = tgt_mask.to(device)

                src_img = src_img * src_mask
                tgt_img = tgt_img * tgt_mask

                theta, displacement, warped_final, warped_affine = model(src_img, tgt_img)

                if current_run_epoch < affine_epochs:
                    loss = ncc_loss(warped_affine, tgt_img)

                    grid_aff = F.affine_grid(theta, src_mask.size(), align_corners=True)
                    warped_mask = F.grid_sample(src_mask, grid_aff, mode='nearest', align_corners=True)

                else:
                    loss_sim = ncc_loss(warped_final, tgt_img)
                    loss_grad = gradient_loss(displacement)
                    loss = loss_sim + lambda_param * loss_grad

                    grid_aff = F.affine_grid(theta, src_mask.size(), align_corners=True)
                    mask_affine = F.grid_sample(src_mask, grid_aff, mode='nearest', align_corners=True)
                    warped_mask = model.stn(mask_affine, displacement, mode='nearest')

                val_loss += loss.item()
                val_dice += dice_coefficient(warped_mask, tgt_mask).item()
                num_batches += 1

        val_loss /= num_batches
        val_dice /= num_batches
            
        print(
            f"Epoch {epoch+1:03d}/{end_epoch} | Phase: {phase:15s} | "
            f"Train Loss: {avg_loss:.5f} | Val Loss: {val_loss:.5f} | Val Dice: {val_dice:.4f}")

        history_val.append(val_loss)

    # -------------------------
    # Визуализация (теперь с масками)
    # -------------------------

    # -------------------------
    # Визуализация нескольких пар
    # -------------------------
    
    # Загружаем лучшие веса перед тестом
    if os.path.exists(model_path):
        checkpoint = torch.load(model_path, map_location=device)
        model.load_state_dict(checkpoint["model"])
    model.eval()

    # 2. ЗАДАЙ ИНДЕКСЫ ЗДЕСЬ
    # Формат: (индекс_moving, индекс_fixed)
    pairs_to_process = [
        (0, 1),
        (2, 3),
        (4, 5),
        (6, 7),
        (8, 9),
        (10, 11),
        (12, 13),
        (14, 15),
        (16, 17),
        (18, 19),
        (20, 21),
        (22, 23),
        (24, 25),
        (26, 27),
        (28, 29),
    ]

    print(f"\nStarting manual registration for {len(pairs_to_process)} pairs...")

    for pair_idx, (idx_s, idx_t) in enumerate(pairs_to_process):
        # Проверка на выход за границы датасета
        if idx_s >= len(val_dataset) or idx_t >= len(val_dataset):
            print(f"Ошибка: Индекс {idx_s} или {idx_t} вне диапазона (max: {len(val_dataset)-1})")
            continue

        # Достаем данные
        src_img, src_mask = val_dataset.data[idx_s]
        tgt_img, tgt_mask = val_dataset.data[idx_t]

        # Подготовка тензоров
        src_img_t = src_img.unsqueeze(0).to(device)
        tgt_img_t = tgt_img.unsqueeze(0).to(device)
        src_mask_t = src_mask.unsqueeze(0).to(device)
        tgt_mask_t = tgt_mask.unsqueeze(0).to(device)

        with torch.no_grad():
            start_time = time.time()
            theta, displacement, warped_final, warped_affine = model(src_img_t, tgt_img_t)

            # Трансформация маски для проверки Dice
            grid_aff = F.affine_grid(theta, src_mask_t.size(), align_corners=True)
            mask_affine = F.grid_sample(src_mask_t, grid_aff, mode='nearest', align_corners=True)
            warped_mask_t = model.stn(mask_affine, displacement, mode='nearest')
            end_time = time.time()
            timer = end_time - start_time

            # Считаем метрики
            ncc_before = -ncc_loss(src_img_t, tgt_img_t).item()
            ncc_after = -ncc_loss(warped_final, tgt_img_t).item()
            dice_score = dice_coefficient(warped_mask_t, tgt_mask_t).item()

            # Добавленные Метрики MSE
            mse_before = F.mse_loss(src_img_t, tgt_img_t).item()
            mse_after = F.mse_loss(warped_final, tgt_img_t).item()

            # Добавленные Метрики TRE (через 2D центр масс)
            tre_before = compute_tre_com_2d(src_mask_t, tgt_mask_t)
            tre_after = compute_tre_com_2d(warped_mask_t, tgt_mask_t)

        # Визуализация (объединяем всё в одну сетку)
        fig, axes = plt.subplots(2, 3, figsize=(15, 10))
        fig.suptitle(f"Pair {pair_idx+1}: Source[{idx_s}] -> Target[{idx_t}]\n"
                     f"NCC: {ncc_before:.4f} -> {ncc_after:.4f} | Dice: {dice_score:.4f}", fontsize=14)

        # Данные для отрисовки
        imgs = [src_img_t, tgt_img_t, warped_final]
        masks = [src_mask_t, warped_mask_t, tgt_mask_t] # (Moving, Result, Fixed)
        titles = ["Source (Moving)", "Target (Fixed)", "Result (Warped)"]

        for i in range(3):
            # Верхний ряд: Изображения
            axes[0, i].imshow(imgs[i].cpu().squeeze(), cmap="gray")
            axes[0, i].set_title(titles[i])
            axes[0, i].axis("off")
            
            # Нижний ряд: Overlay (наложение мозга на мозг)
            # Сравниваем фиксированный (фоном) и текущий (горячим цветом)
            axes[1, i].imshow(tgt_img_t.cpu().squeeze(), cmap="gray")
            axes[1, i].imshow(imgs[i].cpu().squeeze(), cmap="hot", alpha=0.4)
            axes[1, i].set_title(f"Overlay: {titles[i]}")
            axes[1, i].axis("off")

        plt.tight_layout()
        plt.show()

        print(f"Pair {pair_idx+1}: Source[{idx_s}] -> Target[{idx_t}]\n"
              f"  NCC: {ncc_before:.4f} -> {ncc_after:.4f}\n"
              f"  MSE: {mse_before:.4f} -> {mse_after:.4f}\n"
              f"  TRE: {tre_before:.4f} -> {tre_after:.4f}\n"
              f"  Dice: {dice_score:.4f} | Time: {timer:.4f}s\n")

    if history_train: 
        # Устанавливаем стиль seaborn
        sns.set_theme(style="whitegrid")
        plt.figure(figsize=(10, 6))

        # Подготавливаем данные: seaborn любит "длинный" формат или словари
        epochs = list(range(1, len(history_train) + 1))
        data = pd.DataFrame({
            'Epoch': epochs * 2,
            'Loss': history_train + history_val,
            'Phase': ['Train'] * len(history_train) + ['Validation'] * len(history_val)
        })

        # Рисуем график
        ax = sns.lineplot(data=data, x='Epoch', y='Loss', hue='Phase', palette=['red', 'blue'], linewidth=2)

        # Настройки "плотного" прилегания
        plt.title('Training and Validation NCC Loss')
        plt.xlabel('Epoch')
        plt.ylabel('Loss')
        
        # Убираем отступы по оси X, чтобы график начинался с 1-й эпохи ровно от края
        plt.xlim(1, len(history_train))
        plt.margins(x=0) 

        plt.tight_layout()
        plt.show()


# 3D MRI

def run_3d(config):
    train_dir, val_dir = config.train_dir, config.val_dir
    model_path, lr = config.model_path, config.lr
    affine_epochs, total_epochs = config.affine_epochs, config.total_epochs
    lambda_param = config.lambda_param
    affine_cls = KANAffineNetwork3D if config.kan else ConvAffineNetwork3D
    print("Torch version:", torch.version)
    print("CUDA available:", torch.cuda.is_available())
    print("CUDA version (torch):", torch.version.cuda)
    print("Device count:", torch.cuda.device_count())
    device = "cuda" if torch.cuda.is_available() else "cpu"
    
    image_size = (128, 128, 128)
    batch_size = 1
    print(f"Running on {device} with {torch.get_num_threads()} threads")

    train_dataset = MRIDataset3D(train_dir, image_size)
    val_dataset = MRIDataset3D(val_dir, image_size)

    train_dataloader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    val_dataloader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)

    model = RegistrationNetwork3D(image_size, affine_cls=affine_cls).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', factor=0.5, patience=5)

    best_loss = float('inf')
    start_epoch = 0

    history_train = []
    history_val = []

    if os.path.exists(model_path):
        print(f"Loading checkpoint from {model_path}...")
        checkpoint = torch.load(model_path, map_location=device)
        model.load_state_dict(checkpoint["model"])
        optimizer.load_state_dict(checkpoint["optimizer"])
        best_loss = checkpoint.get("best_loss", float('inf'))
        start_epoch = checkpoint.get("epoch", 0) + 1
        print(f"Resuming from epoch {start_epoch} with best loss {best_loss:.5f}")
    else:
        print("Training from scratch")

    end_epoch = start_epoch + total_epochs

    for epoch in range(start_epoch, end_epoch):
        model.train()
        epoch_loss = 0
        current_run_epoch = epoch - start_epoch

        if current_run_epoch < affine_epochs:
            phase = "Affine Only"
            model.affine_net.requires_grad_(True)
            model.unet.requires_grad_(False)
        else:
            phase = "Deformable Only"
            model.affine_net.requires_grad_(False)
            model.unet.requires_grad_(True)

        for src_img, tgt_img, src_mask, tgt_mask in train_dataloader:
            src_img = src_img.to(device)
            tgt_img = tgt_img.to(device)
            src_mask = src_mask.to(device)
            tgt_mask = tgt_mask.to(device)
            
            src_img = src_img * src_mask
            tgt_img = tgt_img * tgt_mask
            optimizer.zero_grad(set_to_none=True)

            theta, displacement, warped_final, warped_affine = model(src_img, tgt_img)

            if current_run_epoch < affine_epochs:
                loss = ncc_loss_3d(warped_affine, tgt_img)
            else:
                loss_sim = ncc_loss_3d(warped_final, tgt_img)
                loss_grad = gradient_loss_3d(displacement)
                loss = loss_sim + lambda_param * loss_grad

            identity_theta = torch.tensor([[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, 0]], 
                                          dtype=theta.dtype, device=theta.device)
            identity_theta = identity_theta.unsqueeze(0).expand_as(theta)

            affine_reg_loss = F.mse_loss(theta, identity_theta)
            affine_reg_lambda = 0.0001
            loss += affine_reg_lambda * affine_reg_loss
            
            loss.backward()
            optimizer.step()
            
            epoch_loss += loss.item()
            
        avg_loss = epoch_loss / max(1, len(train_dataloader))
        history_train.append(avg_loss)
        scheduler.step(avg_loss) 

        if avg_loss < best_loss:
            print(f"  -> Loss improved from {best_loss:.5f} to {avg_loss:.5f}. Saving checkpoint.")
            best_loss = avg_loss
            torch.save({
                "model": model.state_dict(),
                "optimizer": optimizer.state_dict(),
                "epoch": epoch,
                "best_loss": best_loss
            }, model_path)

        # -------------------------
        # ВАЛИДАЦИЯ
        # -------------------------
        model.eval()
        val_loss = 0
        val_dice = 0
        num_batches = 0

        with torch.no_grad():
            for src_img, tgt_img, src_mask, tgt_mask in val_dataloader:
                src_img = src_img.to(device)
                tgt_img = tgt_img.to(device)
                src_mask = src_mask.to(device)
                tgt_mask = tgt_mask.to(device)

                src_img = src_img * src_mask
                tgt_img = tgt_img * tgt_mask

                theta, displacement, warped_final, warped_affine = model(src_img, tgt_img)

                if current_run_epoch < affine_epochs:
                    loss = ncc_loss_3d(warped_affine, tgt_img)
                    grid_aff = F.affine_grid(theta, src_mask.size(), align_corners=True)
                    warped_mask = F.grid_sample(src_mask, grid_aff, mode='nearest', align_corners=True)
                else:
                    loss_sim = ncc_loss_3d(warped_final, tgt_img)
                    loss_grad = gradient_loss_3d(displacement)
                    loss = loss_sim + lambda_param * loss_grad

                    grid_aff = F.affine_grid(theta, src_mask.size(), align_corners=True)
                    mask_affine = F.grid_sample(src_mask, grid_aff, mode='nearest', align_corners=True)
                    warped_mask = model.stn(mask_affine, displacement, mode='nearest')

                val_loss += loss.item()
                val_dice += dice_coefficient(warped_mask, tgt_mask).item()
                num_batches += 1

        val_loss /= max(1, num_batches)
        val_dice /= max(1, num_batches)
            
        print(
            f"Epoch {epoch+1:03d}/{end_epoch} | Phase: {phase:15s} | "
            f"Train Loss: {avg_loss:.5f} | Val Loss: {val_loss:.5f} | Val Dice: {val_dice:.4f}")

        history_val.append(val_loss)

    # -------------------------
    # Визуализация и Расчет дополнительных метрик
    # -------------------------

    if os.path.exists(model_path):
        checkpoint = torch.load(model_path, map_location=device)
        model.load_state_dict(checkpoint["model"])

    model.eval()

    vis_dir = Path(model_path).stem + ("_visualizations_fastkan" if config.kan else "_visualizations_conv")
    os.makedirs(vis_dir, exist_ok=True)

    pairs_to_process = [
        (0, 1),
        (2, 3),
        (4, 5),
        (6, 7),
        (8, 9),
        (10, 11),
        (12, 13),
        (14, 15),
        (16, 17),
        (18, 19),
        (20, 21),
        (22, 23),
        (24, 25),
        (26, 27),
        (28, 29),
    ]

    print(f"\nStarting manual 3D registration for {len(pairs_to_process)} pairs...")

    for pair_idx, (idx_s, idx_t) in enumerate(pairs_to_process):
        if idx_s >= len(val_dataset) or idx_t >= len(val_dataset):
            print(f"Ошибка: Индекс {idx_s} или {idx_t} вне диапазона.")
            continue

        src_img, src_mask = val_dataset.data[idx_s]
        tgt_img, tgt_mask = val_dataset.data[idx_t]

        src_img = src_img.unsqueeze(0).to(device)
        tgt_img = tgt_img.unsqueeze(0).to(device)
        src_mask = src_mask.unsqueeze(0).to(device)
        tgt_mask = tgt_mask.unsqueeze(0).to(device)

        with torch.no_grad():
            start_time = time.time()
            theta, displacement, warped_final, warped_affine = model(src_img, tgt_img)

            grid_aff = F.affine_grid(theta, src_mask.size(), align_corners=True)
            mask_affine = F.grid_sample(src_mask, grid_aff, mode='nearest', align_corners=True)
            warped_mask = model.stn(mask_affine, displacement, mode='nearest')
            end_time = time.time()
            timer = end_time - start_time

            # Метрики NCC и Dice
            ncc_before = -ncc_loss_3d(src_img, tgt_img).item()
            ncc_after = -ncc_loss_3d(warped_final, tgt_img).item()
            dice_score = dice_coefficient(warped_mask, tgt_mask).item()
            
            # Добавленные Метрики MSE
            mse_before = F.mse_loss(src_img, tgt_img).item()
            mse_after = F.mse_loss(warped_final, tgt_img).item()

            # Добавленные Метрики TRE (через центры масс)
            tre_before = compute_tre_com(src_mask, tgt_mask)
            tre_after = compute_tre_com(warped_mask, tgt_mask)

        mid_z = image_size[2] // 2

        moving_np = src_img[0, 0, :, :, mid_z].cpu().numpy()
        fixed_np = tgt_img[0, 0, :, :, mid_z].cpu().numpy()
        moved_np = warped_final[0, 0, :, :, mid_z].cpu().numpy()

        moving_mask_np = src_mask[0, 0, :, :, mid_z].cpu().numpy()
        fixed_mask_np = tgt_mask[0, 0, :, :, mid_z].cpu().numpy()
        moved_mask_np = warped_mask[0, 0, :, :, mid_z].cpu().numpy()

        moving_brain = moving_np * moving_mask_np
        fixed_brain = fixed_np * fixed_mask_np
        moved_brain = moved_np * moved_mask_np

        # Отдельная папка для этой пары
        pair_dir = os.path.join(vis_dir, f'pair_{pair_idx+1:02d}')
        os.makedirs(pair_dir, exist_ok=True)

        def _save_single(img_arr, filename, cmap="gray", overlay_arr=None,
                          overlay_cmap="hot", overlay_alpha=0.4):
            fig_single = plt.figure(figsize=(5, 5))
            plt.imshow(img_arr, cmap=cmap)
            if overlay_arr is not None:
                plt.imshow(overlay_arr, cmap=overlay_cmap, alpha=overlay_alpha)
            plt.axis("off")
            plt.savefig(os.path.join(pair_dir, filename), dpi=150,
                        bbox_inches='tight', pad_inches=0)
            plt.close(fig_single)

        # Сохраняем каждую картинку отдельным PNG-файлом
        _save_single(moving_np, "01_source_moving.png")
        _save_single(fixed_np, "02_target_fixed.png")
        _save_single(moved_np, "03_result_warped.png")
        _save_single(fixed_np, "04_overlay_before.png", overlay_arr=moving_brain)
        _save_single(fixed_np, "05_overlay_after.png", overlay_arr=moved_brain)
        _save_single(np.abs(fixed_np - moved_np), "06_absolute_difference.png", cmap="hot")

        fig, axes = plt.subplots(2, 3, figsize=(15, 10) if config.kan else (16, 10))
        if config.kan:
            fig.suptitle(f"Pair {pair_idx+1} (3D): Source[{idx_s}] -> Target[{idx_t}]\n"
                         f"3D NCC: {ncc_before:.4f} -> {ncc_after:.4f} | 3D Dice: {dice_score:.4f}", fontsize=14)
        else:
            fig.suptitle(f"Pair {pair_idx+1} (3D): Source[{idx_s}] -> Target[{idx_t}]\n"
                         f"NCC: {ncc_before:.4f} -> {ncc_after:.4f} | Dice: {dice_score:.4f}\n"
                         f"MSE: {mse_before:.4f} -> {mse_after:.4f} | TRE (CoM): {tre_before:.4f} -> {tre_after:.4f}", fontsize=13)

        axes[0, 0].imshow(moving_np, cmap="gray"); axes[0, 0].set_title("Source Slices (Moving)"); axes[0, 0].axis("off")
        axes[0, 1].imshow(fixed_np, cmap="gray"); axes[0, 1].set_title("Target Slices (Fixed)"); axes[0, 1].axis("off")
        axes[0, 2].imshow(moved_np, cmap="gray"); axes[0, 2].set_title("Result Slices (Warped)"); axes[0, 2].axis("off")

        axes[1, 0].imshow(fixed_np, cmap="gray")
        axes[1, 0].imshow(moving_brain, cmap="hot", alpha=0.4)
        axes[1, 0].set_title("Overlay BEFORE"); axes[1, 0].axis("off")

        axes[1, 1].imshow(fixed_np, cmap="gray")
        axes[1, 1].imshow(moved_brain, cmap="hot", alpha=0.4)
        axes[1, 1].set_title("Overlay AFTER"); axes[1, 1].axis("off")
        
        diff = np.abs(fixed_np - moved_np)
        axes[1, 2].imshow(diff, cmap="hot")
        axes[1, 2].set_title("Absolute Difference"); axes[1, 2].axis("off")

        plt.tight_layout()
        plt.savefig(os.path.join(pair_dir, "summary_plot.png"), dpi=150)
        #plt.show()

        # Обновленный вывод в терминале
        print(f"Pair {pair_idx+1}: Source[{idx_s}] -> Target[{idx_t}]\n"
              f"  NCC: {ncc_before:.4f} -> {ncc_after:.4f}\n"
              f"  MSE: {mse_before:.4f} -> {mse_after:.4f}\n"
              f"  TRE: {tre_before:.4f} -> {tre_after:.4f}\n"
              f"  Dice: {dice_score:.4f} | Time: {timer:.4f}s\n")

    print(f"\n[INFO] Визуализации срезов (отдельные PNG + summary_plot по каждой паре) сохранены в: {vis_dir}")

    if history_train: 
        sns.set_theme(style="whitegrid")
        plt.figure(figsize=(10, 6))

        epochs = list(range(1, len(history_train) + 1))
        data = pd.DataFrame({
            'Epoch': epochs * 2,
            'Loss': history_train + history_val,
            'Phase': ['Train'] * len(history_train) + ['Validation'] * len(history_val)
        })

        ax = sns.lineplot(data=data, x='Epoch', y='Loss', hue='Phase', palette=['red', 'blue'], linewidth=2)

        plt.title('Training and Validation NCC Loss')
        plt.xlabel('Epoch')
        plt.ylabel('Loss')
        
        plt.xlim(1, len(history_train))
        plt.ylim([-0.98, -0.84])
        plt.margins(x=0) 

        plt.tight_layout()
        plt.savefig(os.path.join(vis_dir, "training_loss_curve.png"), dpi=150)

# Comparative experiment: training

def train_phase(model, phase, cfg, train_dl, val_dl, device, history):
    """Фаза 1: только affine; фаза 2: только деформируемый блок. Лучший чекпоинт по VAL внутри фазы."""
    deform = phase == 2
    nets = [model.affine_coarse, model.affine_fine]
    for n in nets:
        n.requires_grad_(not deform)
    model.unet.requires_grad_(deform)
    if deform:
        groups = [{"params": list(model.unet.parameters()), "lr": LR}]
    else:
        seen, fc, conv = set(), [], []
        for n in nets:
            for p in n.fc.parameters():
                if id(p) not in seen:
                    seen.add(id(p)); fc.append(p)
        for n in nets:
            for p in n.conv.parameters():
                if id(p) not in seen:
                    seen.add(id(p)); conv.append(p)
        groups = [{"params": conv, "lr": LR}, {"params": fc, "lr": LR * cfg["head_lr"]}]
    opt = torch.optim.Adam(groups)
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, mode="min", factor=0.5, patience=5)
    best, best_state = float("inf"), None
    phase_name = "деформируемая регистрация" if deform else "аффинная регистрация"
    phase_epochs = DEFORM_EPOCHS if deform else AFFINE_EPOCHS
    print(f"\n[ЭТАП] Обучение: {phase_name} ({phase_epochs} эпох)", flush=True)
    for epoch_idx in range(1, phase_epochs + 1):
        model.train()
        tl = 0.0
        for src, tgt in train_dl:
            src, tgt = src.to(device), tgt.to(device)
            opt.zero_grad(set_to_none=True)
            theta, disp, warped, _ = model(src, tgt, deformable=deform)
            loss = compute_loss(theta, disp, warped, tgt, deform)
            loss.backward()
            opt.step()
            tl += loss.item()
        model.eval()
        vl = 0.0
        with torch.no_grad():
            for src, tgt in val_dl:
                src, tgt = src.to(device), tgt.to(device)
                theta, disp, warped, _ = model(src, tgt, deformable=deform)
                vl += compute_loss(theta, disp, warped, tgt, deform).item()
        tl, vl = tl / len(train_dl), vl / len(val_dl)
        sched.step(vl)
        history.append(dict(epoch=len(history) + 1, phase=phase, train_loss=tl, val_loss=vl, lr=opt.param_groups[0]["lr"]))
        if vl < best:
            best, best_state = vl, copy.deepcopy(model.state_dict())
        print(f"  [{phase_name}] эпоха {epoch_idx:03d}/{phase_epochs:03d} | train {tl:.4f} | val {vl:.4f}", flush=True)
    model.load_state_dict(best_state)
    print(f"[ЭТАП] Завершено: {phase_name}; лучший val loss={best:.6f}", flush=True)


@torch.no_grad()
def evaluate(model, vols, pairs, device, stage="оценка"):
    model.eval()
    rows = []
    total = len(pairs)
    print(f"[ЭТАП] {stage}: обработка {total} пар", flush=True)
    for pair_idx, (i, j) in enumerate(pairs, start=1):
        a, b = vols[i], vols[j]
        src, tgt = a["img"][None].to(device), b["img"][None].to(device)
        theta, disp, full, aff = model(src, tgt)
        t_otsu = b["otsu"][None].float().to(device)
        row = {"name": f"{a['name']}__{b['name']}", "scene": a["name"]}     # scene = moving-субъект (кластер для CI)
        for tag, (th, d, img) in {"before": (None, None, src), "affine": (theta, None, aff),
                                  "full": (theta, disp, full)}.items():
            m = warp_vol(model, a["otsu"][None].float().to(device), th, d)
            row[f"dice_otsu_{tag}"] = dice(m, t_otsu)
            row[f"centroid_dist_{tag}"] = centroid_dist(m, t_otsu)
            row[f"ncc_roi_{tag}"] = ncc_masked(img, tgt, ((m + t_otsu) > 0.5).float())
            if a["gold"] is not None and b["gold"] is not None:
                g = warp_vol(model, a["gold"][None].float().to(device), th, d)
                row[f"dice_gold_{tag}"] = dice(g, b["gold"][None].float().to(device))
            if a["labels"] is not None and b["labels"] is not None:
                lab = warp_vol(model, a["labels"][None].float().to(device), th, d)
                row[f"dice_lab_{tag}"] = dice_labels(lab, b["labels"][None].float().to(device))
        row["jac_nonpos_pct"], row["logjac_std"] = jacobian_stats(disp, t_otsu)
        rows.append(row)
        if pair_idx == 1 or pair_idx % 10 == 0 or pair_idx == total:
            print(f"  {stage}: {pair_idx}/{total} пар", flush=True)
    return pd.DataFrame(rows)


def complexity(model, sample, device):
    """Параметры, FLOPs (у KAN занижены: поэлементные операции не считаются), пиковая память, время
    (batch=1, warm-up 10, 50 повторов, cuda.synchronize)."""
    model.eval()
    src, tgt = sample[0][None].to(device), sample[1][None].to(device)
    aff = {id(p): p for n in (model.affine_coarse, model.affine_fine) for p in n.parameters()}
    info = {"params_total": sum(p.numel() for p in model.parameters()),
            "params_affine": sum(p.numel() for p in aff.values()),
            "params_unet": sum(p.numel() for p in model.unet.parameters())}
    try:
        from torch.utils.flop_counter import FlopCounterMode
        with torch.no_grad(), FlopCounterMode(display=False) as fc:
            model(src, tgt)
        info["flops_G"] = fc.get_total_flops() / 1e9
    except Exception as e:
        info["flops_G"] = None
        print("[WARN] FLOPs не посчитаны:", e)
    sync = torch.cuda.synchronize if device == "cuda" else (lambda: None)
    if device == "cuda":
        torch.cuda.reset_peak_memory_stats()
        with torch.no_grad():
            model(src, tgt)
        info["peak_mem_MB"] = torch.cuda.max_memory_allocated() / 2 ** 20
    for deformable, tag in [(False, "affine"), (True, "full")]:
        with torch.no_grad():
            for _ in range(10):
                model(src, tgt, deformable=deformable)
            sync()
            ts = []
            for _ in range(50):
                t0 = time.perf_counter()
                model(src, tgt, deformable=deformable)
                sync()
                ts.append((time.perf_counter() - t0) * 1000)
        info[f"time_ms_{tag}_mean"], info[f"time_ms_{tag}_std"] = float(np.mean(ts)), float(np.std(ts))
    return info


def overlay(ref, img):
    r, w = [(x - x.min()) / (x.max() - x.min() + 1e-8) for x in (ref, img)]
    return np.clip(np.stack([r, w, w], -1), 0, 1)       # reference — красный, результат — голубой


def save_figures(model, vols, pairs, out_dir, device):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    out_dir.mkdir(parents=True, exist_ok=True)
    model.eval()
    for i, j in pairs:
        src, tgt = vols[i]["img"][None].to(device), vols[j]["img"][None].to(device)
        with torch.no_grad():
            _, _, full, _ = model(src, tgt)
        z = SIZE[2] // 2                                   # центральный срез (как в исходном скрипте)
        s, t, f = (x[0, 0, :, :, z].cpu().numpy() for x in (src, tgt, full))
        panels = [("Reference", t, "gray"), ("Moving", s, "gray"), ("Registered", f, "gray"),
                  ("Overlay before", overlay(t, s), None), ("Overlay after", overlay(t, f), None),
                  ("|R - registered|", np.abs(t - f), "magma")]
        fig, axes = plt.subplots(1, 6, figsize=(18, 3.4))
        for ax, (title, im, cmap) in zip(axes, panels):
            ax.imshow(im, cmap=cmap); ax.set_title(title, fontsize=10); ax.axis("off")
        plt.tight_layout()
        plt.savefig(out_dir / f"{vols[i]['name']}__{vols[j]['name']}.png", dpi=300)
        plt.close(fig)


def plot_history(history, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    df = pd.DataFrame(history)
    plt.figure(figsize=(6, 4))
    plt.plot(df.epoch, df.train_loss, label="Train")
    plt.plot(df.epoch, df.val_loss, label="Validation")
    plt.axvline(AFFINE_EPOCHS + 0.5, ls="--", c="gray")
    ax = plt.gca()
    ax.set_ylim(-1.0, -0.5)
    ax.set_yticks(np.arange(-1.0, -0.5 + 0.001, 0.05))
    ax.grid(True, axis="y", alpha=0.25)
    plt.xlabel("Epoch"); plt.ylabel("Loss"); plt.legend(); plt.tight_layout()
    plt.savefig(path, dpi=300)
    plt.close()


def run_one(name, cfg, seed, data, device, n_figs):
    train_v, val_v, test_v = data
    out = OUT_DIR / name / f"seed{seed}"
    validation_csv = out / "test_pairs.csv"
    validation_pairs = make_pairs(len(val_v), len(val_v) - 1)
    expected_val_names = {f"{val_v[i]['name']}__{val_v[j]['name']}" for i, j in validation_pairs}
    independent_test_pairs = make_pairs(len(test_v), PAIRS_PER_VOLUME) if len(test_v) > 1 else []
    independent_test_csv = out / "independent_test_pairs.csv"

    # Не считаем старый CSV с test или неполной validation-выборкой готовым результатом.
    if validation_csv.exists():
        try:
            previous = pd.read_csv(validation_csv)
            is_current_validation = (
                "evaluation_split" in previous.columns
                and not previous.empty
                and set(previous["evaluation_split"].dropna().unique()) == {"validation"}
                and set(previous["name"].astype(str)) == expected_val_names
            )
            if independent_test_pairs:
                is_current_validation = is_current_validation and independent_test_csv.exists()
        except Exception:
            is_current_validation = False
        if is_current_validation:
            print(f"[ЭТАП] Пропуск {name}, seed={seed}: полная validation уже сохранена", flush=True)
            return
        print(f"[ЭТАП] Найден старый/неполный {validation_csv}; результаты будут пересчитаны", flush=True)

    out.mkdir(parents=True, exist_ok=True)
    print(f"\n[ЭТАП] Запуск конфигурации={name}, seed={seed}", flush=True)
    set_seed(seed)
    g = torch.Generator()
    g.manual_seed(seed)
    train_dl = DataLoader(TrainPairs(train_v), batch_size=BATCH_SIZE, shuffle=True, generator=g)
    checkpoint_pairs = make_pairs(len(val_v), min(2, len(val_v) - 1))
    val_dl = DataLoader(FixedPairs(val_v, checkpoint_pairs), batch_size=1)

    print(f"[ЭТАП] Создание модели ({cfg['kan']}, iters={cfg['iters']}, separate={cfg['separate']})", flush=True)
    model = RegNet3D(SIZE, cfg["kan"], cfg["iters"], cfg["fine"], cfg["separate"]).to(device)
    history = []
    train_phase(model, 1, cfg, train_dl, val_dl, device, history)
    if DEFORM_EPOCHS > 0:
        train_phase(model, 2, cfg, train_dl, val_dl, device, history)

    print("[ЭТАП] Сохранение весов, истории обучения и графика loss", flush=True)
    torch.save(model.state_dict(), out / "weights.pth")
    pd.DataFrame(history).to_csv(out / "history.csv", index=False)
    plot_history(history, out / "loss_curve.png")

    # Основной test_pairs.csv содержит все направленные пары разных томов validation.
    val_df = evaluate(model, val_v, validation_pairs, device, stage="Итоговая оценка validation")
    val_df["evaluation_split"] = "validation"
    val_df.to_csv(validation_csv, index=False)
    print(f"[ЭТАП] Статистика validation сохранена: {validation_csv} ({len(val_df)} пар)", flush=True)

    # Независимый test не смешивается с validation и сохраняется отдельным файлом.
    if independent_test_pairs:
        test_df = evaluate(model, test_v, independent_test_pairs, device,
                           stage="Итоговая оценка независимого test")
        test_df["evaluation_split"] = "test"
        test_df.to_csv(independent_test_csv, index=False)
        print(f"[ЭТАП] Независимый test сохранён: {independent_test_csv} ({len(test_df)} пар)", flush=True)
    elif len(test_v) > 0:
        print("[WARN] Для независимого test нужно минимум два корректных тома; оценка пропущена", flush=True)

    if not (OUT_DIR / name / "complexity.json").exists():
        print("[ЭТАП] Расчёт сложности и времени инференса", flush=True)
        (OUT_DIR / name / "complexity.json").write_text(
            json.dumps(complexity(model, (val_v[0]["img"], val_v[1]["img"]), device), indent=1))
    if n_figs:
        print("[ЭТАП] Сохранение диагностических изображений validation", flush=True)
        save_figures(model, val_v, validation_pairs[:n_figs], out / "figs", device)
    print(f"[ЭТАП] Прогон {name}, seed={seed} завершён\n", flush=True)


# ==========================================
# Внешние методы: те же пары, те же метрики
# ==========================================
