"""Training, validation, and diagnostics for aerial Conv/KAN variants."""

import copy
import json
import math
import os
import time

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
    IMAGE_SIZE,
    LR,
    OUT_DIR,
    scene_id,
    set_seed,
)
from .data import AerialPairDataset
from .metrics import (
    LocalNCCLoss,
    compute_loss,
    create_rgb_overlay,
    dice_score,
    gradient_loss,
    grid_error_px,
    jacobian_stats,
    ncc_loss,
    pair_metrics,
    psnr_score,
    save_rgb_as_png,
    save_tensor_as_png,
    valid_masks,
)
from .models import AffineRegistrationNetwork, ConvAffineNetwork, KANAffineNetwork, RegNet


def run_legacy(config):
    train_dir, val_dir = config.train_dir, config.val_dir
    model_path, val_output_dir = config.model_path, config.val_output_dir
    image_size, batch_size, lr = config.image_size, config.batch_size, config.lr
    affine_epochs, total_epochs = config.affine_epochs, config.total_epochs
    lambda_param = config.lambda_param
    n_affine_iters, n_fine_iters, coarse_size = config.n_affine_iters, config.n_fine_iters, config.coarse_size
    affine_cls = KANAffineNetwork if config.kan else ConvAffineNetwork
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Используем устройство: {device}")

    train_dataset = AerialPairDataset(train_dir, image_size, augment=True)
    val_dataset = AerialPairDataset(val_dir, image_size, augment=False)

    if len(train_dataset) == 0:
        raise ValueError("Папка train пуста или файлы не соответствуют формату *_R.png и *_T.png!")

    train_dataloader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    val_dataloader = DataLoader(val_dataset, batch_size=1, shuffle=False)

    model = AffineRegistrationNetwork(image_size, coarse_size, n_affine_iters, n_fine_iters, affine_cls=affine_cls).to(device)

    fc_params = list(model.affine_net_coarse.fc.parameters()) + list(model.affine_net_fine.fc.parameters())
    unet_params = list(model.unet.parameters())
    other_params = [
        p for n, p in model.named_parameters()
        if not any(p is fp for fp in fc_params) and not any(p is up for up in unet_params)
    ]

    optimizer = torch.optim.Adam([
        {"params": other_params, "lr": lr},
        {"params": fc_params, "lr": lr * 0.2},   # fc-головка учится в 5 раз медленнее
        {"params": unet_params, "lr": lr},       # деформирующий блок
    ])
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode='min', factor=0.5, patience=5, threshold=1e-3, threshold_mode='rel'
    )
    local_ncc_loss = LocalNCCLoss(win_size=31).to(device)
    lambda_lncc = 0

    best_loss = float('inf')
    start_epoch = 0
    history_train, history_val = [], []

    if os.path.exists(model_path):
        print(f"Загрузка весов из {model_path}...")
        checkpoint = torch.load(model_path, map_location=device)
        model.load_state_dict(checkpoint["model"])
        optimizer.load_state_dict(checkpoint["optimizer"])
        best_loss = checkpoint.get("best_loss", float('inf'))
        start_epoch = checkpoint.get("epoch", 0) + 1

    def compute_loss(theta, displacement, warped, tgt_img, use_deformable):
        loss = ncc_loss(warped, tgt_img) + lambda_lncc * local_ncc_loss(warped, tgt_img)
        identity_theta = torch.tensor([[1, 0, 0], [0, 1, 0]], dtype=theta.dtype, device=theta.device)
        identity_theta = identity_theta.unsqueeze(0).expand_as(theta)
        loss = loss + 0.0001 * F.mse_loss(theta, identity_theta)
        if use_deformable:
            loss = loss + lambda_param * gradient_loss(displacement)
        return loss

    history_grad_norm = []  # новое: сюда пишем среднюю/макс норму градиента за эпоху

    for epoch in range(start_epoch, total_epochs):
        model.train()
        epoch_loss = 0
        grad_norms_epoch = []  # нормы градиента по каждому батчу в этой эпохе
        clipped_count = 0      # сколько раз клип реально сработал

        # Вычисляем, какая это эпоха относительно текущего запуска (от 0 до total_epochs)
        current_run_epoch = epoch - start_epoch

        # На этапе "Affine Only" деформирующий блок заморожен (и наоборот),
        # чтобы каждый этап учился решать свою задачу без интерференции.
        if current_run_epoch < affine_epochs:
            phase = "Affine Only"
            use_deformable = False
            model.affine_net_coarse.requires_grad_(True)
            model.affine_net_fine.requires_grad_(True)
            model.unet.requires_grad_(False)
        else:
            phase = "Deformable Only"
            use_deformable = True
            model.affine_net_coarse.requires_grad_(False)
            model.affine_net_fine.requires_grad_(False)
            model.unet.requires_grad_(True)

        disp_abs_epoch = []  # средняя |displacement| по батчам (диагностика деформ. блока)

        for src_img, tgt_img, _ in train_dataloader:
            src_img, tgt_img = src_img.to(device), tgt_img.to(device)
            optimizer.zero_grad(set_to_none=True)
            theta, displacement, warped, warped_affine = model(src_img, tgt_img)
            warped_out = warped if use_deformable else warped_affine
            loss = compute_loss(theta, displacement, warped_out, tgt_img, use_deformable)
            loss.backward()

            if use_deformable:
                disp_abs_epoch.append(displacement.detach().abs().mean().item())

            #print(grad_norm_by_group(model))

            # clip_grad_norm_ возвращает norm ДО обрезки
            total_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=15.0)
            total_norm = total_norm.item()
            grad_norms_epoch.append(total_norm)
            if total_norm > 15.0:
                clipped_count += 1

            optimizer.step()
            epoch_loss += loss.item()

        avg_train_loss = epoch_loss / len(train_dataloader)
        history_train.append(avg_train_loss)

        # Статистика по градиентам за эпоху
        grad_norms_epoch = np.array(grad_norms_epoch)
        mean_grad_norm = grad_norms_epoch.mean()
        max_grad_norm = grad_norms_epoch.max()
        median_grad_norm = np.median(grad_norms_epoch)
        clip_ratio = clipped_count / len(grad_norms_epoch) * 100
        history_grad_norm.append({
            "epoch": epoch + 1,
            "mean": mean_grad_norm,
            "median": median_grad_norm,
            "max": max_grad_norm,
            "clip_ratio_pct": clip_ratio,
        })

        model.eval()
        val_loss = 0
        with torch.no_grad():
            for src_img, tgt_img, _ in val_dataloader:
                src_img, tgt_img = src_img.to(device), tgt_img.to(device)
                theta, displacement, warped, warped_affine = model(src_img, tgt_img)
                warped_out = warped if use_deformable else warped_affine
                loss = compute_loss(theta, displacement, warped_out, tgt_img, use_deformable)
                val_loss += loss.item()

        avg_val_loss = val_loss / max(1, len(val_dataloader))
        history_val.append(avg_val_loss)
        scheduler.step(avg_val_loss)

        disp_info = ""
        if use_deformable and disp_abs_epoch:
            disp_info = f" | Disp mean|abs|: {np.mean(disp_abs_epoch):.5f}"

        print(f"Epoch {epoch+1:03d}/{total_epochs} | Phase: {phase:15s} | Train Loss: {avg_train_loss:.4f} | Val Loss: {avg_val_loss:.4f} "
              f"| GradNorm mean/median/max: {mean_grad_norm:.2f}/{median_grad_norm:.2f}/{max_grad_norm:.2f} "
              f"| Clipped: {clip_ratio:.1f}%{disp_info}")

        if avg_val_loss < best_loss:
            best_loss = avg_val_loss
            torch.save({
                "model": model.state_dict(),
                "optimizer": optimizer.state_dict(),
                "epoch": epoch,
                "best_loss": best_loss
            }, model_path)
            print(f"  [+] Улучшение! Веса сохранены (Loss: {best_loss:.5f})")

    # -------------------------
    # Диагностика по каждой паре на валидации
    # -------------------------
    print("\nПодробная диагностика по валидационным парам...")
    if os.path.exists(model_path):
        checkpoint = torch.load(model_path, map_location=device)
        model.load_state_dict(checkpoint["model"])
    model.eval()
    
    val_output_dir.mkdir(parents=True, exist_ok=True)

    rows = []
    with torch.no_grad():
        for i, (src_img, tgt_img, name) in enumerate(val_dataloader):
            pair_name = name[0]
            src_img, tgt_img = src_img.to(device), tgt_img.to(device)

            start_time = time.time()
            theta, displacement, warped, warped_affine = model(src_img, tgt_img)
            proc_time = time.time() - start_time

            ncc_before = -ncc_loss(src_img, tgt_img).item()
            ncc_after = -ncc_loss(warped, tgt_img).item()
            dice_before = dice_score(src_img, tgt_img).item()
            dice_after = dice_score(warped, tgt_img).item()
            mse_before = F.mse_loss(src_img, tgt_img).item()
            mse_after = F.mse_loss(warped, tgt_img).item()
            psnr_before = psnr_score(src_img, tgt_img)
            psnr_after = psnr_score(warped, tgt_img)

            th = theta[0].detach().cpu().numpy()
            est_angle_deg = math.degrees(math.atan2(th[1, 0], th[0, 0]))
            est_scale = math.hypot(th[0, 0], th[1, 0])
            est_tx, est_ty = th[0, 2], th[1, 2]

            rows.append({
                "name": pair_name,
                "ncc_before": ncc_before, "ncc_after": ncc_after,
                "dice_before": dice_before, "dice_after": dice_after,
                "mse_before": mse_before, "mse_after": mse_after,
                "psnr_before": psnr_before, "psnr_after": psnr_after,
                "est_angle_deg": est_angle_deg, "est_scale": est_scale,
                "est_tx": est_tx, "est_ty": est_ty,
                "proc_time_ms": proc_time * 1000,
            })

            # Создаём индивидуальную папку для пары
            pair_dir = val_output_dir / pair_name
            pair_dir.mkdir(parents=True, exist_ok=True)

            if i < 42:
                # 1. Сохраняем исходные и обработанные PNG-изображения
                overlay_before = create_rgb_overlay(tgt_img, src_img)
                overlay_after = create_rgb_overlay(tgt_img, warped)
                diff_img = torch.abs(tgt_img - warped)

                save_tensor_as_png(src_img, pair_dir / "source_T.png")
                save_tensor_as_png(tgt_img, pair_dir / "target_R.png")
                save_tensor_as_png(warped, pair_dir / "registered_warped.png")
                save_tensor_as_png(diff_img, pair_dir / "abs_diff.png")
                save_rgb_as_png(overlay_before, pair_dir / "overlay_before.png")
                save_rgb_as_png(overlay_after, pair_dir / "overlay_after.png")

                # 2. Сохраняем сводный график визуализации этой пары
                fig, axes = plt.subplots(2, 3, figsize=(16, 9))
                fig.suptitle(
                    f"{pair_name} | NCC: {ncc_before:.4f} -> {ncc_after:.4f} | "
                    f"Dice: {dice_before:.4f} -> {dice_after:.4f} | "
                    f"MSE: {mse_before:.4f} -> {mse_after:.4f} | "
                    f"PSNR: {psnr_before:.2f} -> {psnr_after:.2f} dB | "
                    f"angle={est_angle_deg:.1f}° scale={est_scale:.2f}",
                    fontsize=11
                )
                axes[0, 0].imshow(src_img.cpu().squeeze(), cmap="gray"); axes[0, 0].set_title("Source (T)"); axes[0, 0].axis("off")
                axes[0, 1].imshow(tgt_img.cpu().squeeze(), cmap="gray"); axes[0, 1].set_title("Target (R)"); axes[0, 1].axis("off")
                axes[0, 2].imshow(warped.cpu().squeeze(), cmap="gray"); axes[0, 2].set_title("Registered"); axes[0, 2].axis("off")
                axes[1, 0].imshow(overlay_before); axes[1, 0].set_title(f"Overlay BEFORE (Dice {dice_before:.3f})"); axes[1, 0].axis("off")
                axes[1, 1].imshow(overlay_after); axes[1, 1].set_title(f"Overlay AFTER (Dice {dice_after:.3f})"); axes[1, 1].axis("off")
                axes[1, 2].imshow(diff_img.cpu().squeeze().numpy(), cmap="magma"); axes[1, 2].set_title("Abs Diff"); axes[1, 2].axis("off")
                
                plt.tight_layout()
                plt.savefig(pair_dir / "summary_plot.png")
                plt.close(fig)  # Закрываем, чтобы не забивать память

    diag_df = pd.DataFrame(rows).sort_values("dice_after")
    diag_df.to_csv(config.diagnostics_csv, index=False)
    print(f"\nСохранено {config.diagnostics_csv} — отсортировано по dice_after (худшие сверху).")
    print("Проверьте: коррелирует ли плохой результат с большим |est_angle_deg|,")
    print("большим est_scale (сильное начальное искажение) или конкретной локацией (name).")
    print(diag_df.head(10).to_string(index=False))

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
        plt.ylim(-1, -0.45)
        plt.margins(x=0) 

        plt.tight_layout()
        plt.savefig(os.path.join(val_output_dir, "training_loss_curve.png"), dpi=150)

# Comparative experiment: training

def train_phase(model, phase, cfg, loaders, device, history):
    """Фаза 1: только affine; фаза 2: только деформируемый блок. Чекпоинт — лучший по val ВНУТРИ фазы."""
    train_dl, val_dl = loaders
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
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, mode="min", factor=0.5, patience=5,
                                                       threshold=1e-3, threshold_mode="rel")
    best, best_state = float("inf"), None
    phase_name = "деформируемая регистрация" if deform else "аффинная регистрация"
    phase_epochs = DEFORM_EPOCHS if deform else AFFINE_EPOCHS
    print(f"\n[ЭТАП] Обучение: {phase_name} ({phase_epochs} эпох)", flush=True)
    for _ in range(phase_epochs):
        model.train()
        tl = 0.0
        for src, tgt, _ in train_dl:
            src, tgt = src.to(device), tgt.to(device)
            opt.zero_grad(set_to_none=True)
            theta, disp, warped, _ = model(src, tgt, deformable=deform)
            loss = compute_loss(theta, disp, warped, tgt, deform)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 15.0)
            opt.step()
            tl += loss.item()
        model.eval()
        vl = 0.0
        with torch.no_grad():
            for src, tgt, _ in val_dl:
                src, tgt = src.to(device), tgt.to(device)
                theta, disp, warped, _ = model(src, tgt, deformable=deform)
                vl += compute_loss(theta, disp, warped, tgt, deform).item()
        tl, vl = tl / len(train_dl), vl / len(val_dl)
        sched.step(vl)
        history.append(dict(epoch=len(history) + 1, phase=phase, train_loss=tl, val_loss=vl,
                            lr=opt.param_groups[0]["lr"]))
        if vl < best:
            best, best_state = vl, copy.deepcopy(model.state_dict())
        print(f"  [{phase_name}] эпоха {len(history):03d} | train {tl:.4f} | val {vl:.4f}", flush=True)
    model.load_state_dict(best_state)
    print(f"[ЭТАП] Завершено: {phase_name}; лучший val loss={best:.6f}", flush=True)


@torch.no_grad()
def evaluate(model, loader, device, gt, stage="оценка"):
    model.eval()
    ident = torch.tensor([[1.0, 0, 0], [0, 1.0, 0]], device=device).unsqueeze(0)
    rows = []
    total = len(loader.dataset)
    print(f"[ЭТАП] {stage}: обработка {total} пар", flush=True)
    for pair_idx, (src, tgt, name) in enumerate(loader, start=1):
        src, tgt, name = src.to(device), tgt.to(device), name[0]
        theta, disp, full, aff = model(src, tgt, deformable=True)
        m_aff, m_full = valid_masks(model, src, theta, disp)
        row = {"name": name, "scene": scene_id(name)}
        variants = {"before": (src, None, ident, None), "affine": (aff, m_aff, theta, None),
                    "full": (full, m_full, theta, disp)}
        for tag, (img, mask, th, d) in variants.items():
            row.update({f"{k}_{tag}": v for k, v in pair_metrics(img, tgt, mask).items()})
            if name in gt:
                row[f"err_px_{tag}"] = grid_error_px(th, d, gt[name], IMAGE_SIZE)
        row["jac_nonpos_pct"], row["logjac_std"] = jacobian_stats(disp)
        t = theta[0].cpu().numpy()
        row["est_angle_deg"] = math.degrees(math.atan2(t[1, 0], t[0, 0]))
        row["est_scale"] = math.hypot(t[0, 0], t[1, 0])
        rows.append(row)
        if pair_idx == 1 or pair_idx % 10 == 0 or pair_idx == total:
            print(f"  {stage}: {pair_idx}/{total} пар", flush=True)
    return pd.DataFrame(rows)


def complexity(model, sample, device):
    """Параметры, FLOPs (KAN считается занижено: поэлементные сплайн-операции не учитываются),
    пиковая память и время (batch=1, warm-up 10, 50 повторов, cuda.synchronize)."""
    model.eval()
    src, tgt = sample[0][None].to(device), sample[1][None].to(device)
    aff = {id(p): p for n in (model.affine_coarse, model.affine_fine) for p in n.parameters()}  # общая сеть считается 1 раз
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
    r, w = [(x - x.min()) / (x.max() - x.min() + 1e-8) for x in (ref.squeeze().cpu().numpy(), img.squeeze().cpu().numpy())]
    return np.clip(np.stack([r, w, w], -1), 0, 1)       # reference — красный, результат — голубой


def save_figures(model, ds, out_dir, n, device):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    out_dir.mkdir(parents=True, exist_ok=True)
    model.eval()
    for i in range(min(n, len(ds))):
        src, tgt, name = ds[i]
        src, tgt = src[None].to(device), tgt[None].to(device)
        with torch.no_grad():
            _, _, full, _ = model(src, tgt)
        panels = [("Reference R", tgt.squeeze().cpu(), "gray"), ("Moving T", src.squeeze().cpu(), "gray"),
                  ("Registered", full.squeeze().cpu(), "gray"), ("Overlay before", overlay(tgt, src), None),
                  ("Overlay after", overlay(tgt, full), None), ("|R - registered|", (tgt - full).abs().squeeze().cpu(), "magma")]
        fig, axes = plt.subplots(1, 6, figsize=(18, 3.4))
        for ax, (title, im, cmap) in zip(axes, panels):
            ax.imshow(im, cmap=cmap); ax.set_title(title, fontsize=10); ax.axis("off")
        plt.tight_layout()
        plt.savefig(out_dir / f"{name}.png", dpi=300)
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


def run_one(name, cfg, seed, data, device, gt, n_figs):  # рисунки сохраняются только при n_figs > 0
    out = OUT_DIR / name / f"seed{seed}"
    train_ds, val_ds, test_ds = data

    # Старый test_pairs.csv не должен ошибочно считаться уже готовым validation.
    validation_csv = out / "test_pairs.csv"
    expected_val_names = {r.stem[:-2] for r, _ in val_ds.pairs}
    if validation_csv.exists():
        try:
            previous = pd.read_csv(validation_csv)
            is_current_validation = (
                "evaluation_split" in previous.columns
                and not previous.empty
                and set(previous["evaluation_split"].dropna().unique()) == {"validation"}
                and set(previous["name"].astype(str)) == expected_val_names
                and (test_ds is None or len(test_ds) == 0 or (out / "independent_test_pairs.csv").exists())
            )
        except Exception:
            is_current_validation = False
        if is_current_validation:
            print(f"[ЭТАП] Пропуск {name}, seed={seed}: полный validation уже сохранён", flush=True)
            return
        print(f"[ЭТАП] Найден старый/неполный {validation_csv}; результаты будут пересчитаны", flush=True)

    out.mkdir(parents=True, exist_ok=True)
    print(f"\n[ЭТАП] Запуск конфигурации={name}, seed={seed}", flush=True)
    set_seed(seed)
    g = torch.Generator()
    g.manual_seed(seed)
    loaders = (DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True, generator=g),
               DataLoader(val_ds, batch_size=1))
    print(f"[ЭТАП] Создание модели ({cfg['kan']}, separate={cfg['separate']})", flush=True)
    model = RegNet(IMAGE_SIZE, cfg["kan"], cfg.get("kan_kwargs"), cfg["separate"]).to(device)
    history = []

    train_phase(model, 1, cfg, loaders, device, history)
    train_phase(model, 2, cfg, loaders, device, history)

    print("[ЭТАП] Сохранение весов и истории обучения", flush=True)
    torch.save(model.state_dict(), out / "weights.pth")
    pd.DataFrame(history).to_csv(out / "history.csv", index=False)
    plot_history(history, out / "loss_curve.png")

    # Основной test_pairs.csv теперь содержит ВСЕ пары из validation.
    val_df = evaluate(model, DataLoader(val_ds, batch_size=1), device, gt,
                      stage="Итоговая оценка validation")
    val_df["evaluation_split"] = "validation"
    val_df.to_csv(validation_csv, index=False)
    print(f"[ЭТАП] Статистика validation сохранена: {validation_csv} ({len(val_df)} пар)", flush=True)

    # Независимый test сохраняем отдельно, чтобы не смешивать сплиты.
    if test_ds is not None and len(test_ds) > 0:
        test_csv = out / "independent_test_pairs.csv"
        test_df = evaluate(model, DataLoader(test_ds, batch_size=1), device, gt,
                           stage="Итоговая оценка независимого test")
        test_df["evaluation_split"] = "test"
        test_df.to_csv(test_csv, index=False)
        print(f"[ЭТАП] Независимый test сохранён: {test_csv} ({len(test_df)} пар)", flush=True)

    if not (OUT_DIR / name / "complexity.json").exists():
        print("[ЭТАП] Расчёт сложности и времени инференса", flush=True)
        (OUT_DIR / name / "complexity.json").write_text(
            json.dumps(complexity(model, val_ds[0], device), indent=1)
        )
    if n_figs:
        print("[ЭТАП] Сохранение диагностических изображений validation", flush=True)
        save_figures(model, val_ds, out / "figs", n_figs, device)
    print(f"[ЭТАП] Прогон {name}, seed={seed} завершён\n", flush=True)


# ==========================================
# Внешние методы: тот же код метрик
# ==========================================
