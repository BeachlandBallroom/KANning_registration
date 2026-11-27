"""Losses, image metrics, and output helpers for aerial registration."""

import math

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image

from .config import LAMBDA_SMOOTH


class LocalNCCLoss(nn.Module):
    def __init__(self, win_size=9):
        super().__init__()
        self.win_size = win_size
        self.pad = win_size // 2
        self.register_buffer('kernel', torch.ones((1, 1, win_size, win_size), dtype=torch.float32))

    def forward(self, I, J):
        eps = 1e-5
        I_sum = F.conv2d(I, self.kernel, padding=self.pad)
        J_sum = F.conv2d(J, self.kernel, padding=self.pad)
        I2_sum = F.conv2d(I * I, self.kernel, padding=self.pad)
        J2_sum = F.conv2d(J * J, self.kernel, padding=self.pad)
        IJ_sum = F.conv2d(I * J, self.kernel, padding=self.pad)

        win_volume = self.win_size ** 2
        u_I = I_sum / win_volume
        u_J = J_sum / win_volume

        cross = IJ_sum - u_J * I_sum - u_I * J_sum + u_I * u_J * win_volume
        I_var = I2_sum - 2 * u_I * I_sum + u_I * u_I * win_volume
        J_var = J2_sum - 2 * u_J * J_sum + u_J * u_J * win_volume

        lncc = (cross * cross) / (I_var * J_var + eps)
        return -torch.mean(lncc)


def ncc_loss(I, J):
    eps = 1e-5
    I_mean = I.mean(dim=[1, 2, 3], keepdim=True)
    J_mean = J.mean(dim=[1, 2, 3], keepdim=True)
    I_c, J_c = I - I_mean, J - J_mean
    cov = torch.mean(I_c * J_c, dim=[1, 2, 3])
    I_var = torch.mean(I_c**2, dim=[1, 2, 3])
    J_var = torch.mean(J_c**2, dim=[1, 2, 3])
    ncc = cov / torch.sqrt(I_var * J_var + eps)
    return -torch.mean(ncc)


def gradient_loss(flow):
    """Регуляризация гладкости поля деформации (displacement field)."""
    dy = torch.abs(flow[:, :, 1:, :] - flow[:, :, :-1, :])
    dx = torch.abs(flow[:, :, :, 1:] - flow[:, :, :, :-1])
    return torch.mean(dx**2) + torch.mean(dy**2)


def dice_score(I, J, eps=1e-5):
    intersection = torch.sum(I * J, dim=[1, 2, 3])
    cardinality = torch.sum(I + J, dim=[1, 2, 3])
    dice = (2. * intersection + eps) / (cardinality + eps)
    return torch.mean(dice)


def psnr_score(I, J, data_range=1.0, eps=1e-10):
    """Peak Signal-to-Noise Ratio (dB) между двумя изображениями,
    нормированными в диапазон [0, data_range] (у нас после препроцессинга — [0, 1]).
    Чем выше PSNR, тем точнее (четче) регистрация."""
    mse = F.mse_loss(I, J).item()
    if mse < eps:
        return float('inf')
    return 10.0 * math.log10((data_range ** 2) / mse)


def create_rgb_overlay(target_img, warped_img):
    t_np = target_img.squeeze().cpu().numpy()
    w_np = warped_img.squeeze().cpu().numpy()
    t_norm = (t_np - t_np.min()) / (t_np.max() - t_np.min() + 1e-8)
    w_norm = (w_np - w_np.min()) / (w_np.max() - w_np.min() + 1e-8)
    rgb = np.zeros((*t_norm.shape, 3), dtype=np.float32)
    rgb[..., 0] = t_norm
    rgb[..., 1] = w_norm
    rgb[..., 2] = w_norm
    return np.clip(rgb, 0, 1)


def save_tensor_as_png(tensor, save_path):
    """Вспомогательная функция сохранения 2D тензора [0, 1] в PNG."""
    np_img = tensor.squeeze().cpu().numpy()
    np_img = np.clip(np_img * 255.0, 0, 255).astype(np.uint8)
    Image.fromarray(np_img).save(save_path)


def save_rgb_as_png(rgb_np, save_path):
    """Вспомогательная функция сохранения RGB-массива в PNG."""
    np_img = np.clip(rgb_np * 255.0, 0, 255).astype(np.uint8)
    Image.fromarray(np_img).save(save_path)


def grad_norm_by_group(model):
    groups = {
        "coarse_conv": model.affine_net_coarse.conv,
        "coarse_fc": model.affine_net_coarse.fc,
        "fine_conv": model.affine_net_fine.conv,
        "fine_fc": model.affine_net_fine.fc,
        "deform_unet": model.unet,
    }
    result = {}
    for name, module in groups.items():
        total = 0.0
        for p in module.parameters():
            if p.grad is not None:
                total += p.grad.data.norm(2).item() ** 2
        result[name] = total ** 0.5
    return result

# Comparative experiment: metrics

def compute_loss(theta, disp, warped, tgt, deform):
    ident = torch.tensor([[1, 0, 0], [0, 1, 0]], dtype=theta.dtype, device=theta.device).unsqueeze(0).expand_as(theta)
    loss = ncc_loss(warped, tgt) + 1e-4 * F.mse_loss(theta, ident)
    return loss + LAMBDA_SMOOTH * gradient_loss(disp) if deform else loss


def _prep(I, J, m):
    m = torch.ones_like(I) if m is None else m
    n = m.sum([1, 2, 3]).clamp(min=1)
    return m, n


def ncc_metric(I, J, m=None):
    """Чистый NCC (без eps из лосса: у ncc_loss eps=1e-5 при var~1e-3 занижает значение ~на 1%)."""
    m, n = _prep(I, J, m)
    Ic = (I - ((I * m).sum([1, 2, 3]) / n).view(-1, 1, 1, 1)) * m
    Jc = (J - ((J * m).sum([1, 2, 3]) / n).view(-1, 1, 1, 1)) * m
    return (Ic * Jc).sum([1, 2, 3]) / torch.sqrt((Ic ** 2).sum([1, 2, 3]) * (Jc ** 2).sum([1, 2, 3]) + 1e-12)


def psnr_metric(I, J, m=None, gain_match=False):
    """gain_match: перед подсчётом подгоняем I -> a*I+b по МНК (NCC к этому инвариантен, PSNR нет)."""
    m, n = _prep(I, J, m)
    if gain_match:
        mi, mj = (I * m).sum([1, 2, 3]) / n, (J * m).sum([1, 2, 3]) / n
        cov = (((I - mi.view(-1, 1, 1, 1)) * (J - mj.view(-1, 1, 1, 1))) * m).sum([1, 2, 3]) / n
        var = (((I - mi.view(-1, 1, 1, 1)) ** 2) * m).sum([1, 2, 3]) / n
        a = cov / (var + 1e-8)
        I = a.view(-1, 1, 1, 1) * I + (mj - a * mi).view(-1, 1, 1, 1)
    mse = (((I - J) ** 2) * m).sum([1, 2, 3]) / n
    return 10.0 * torch.log10(1.0 / (mse + 1e-10))


def pair_metrics(img, tgt, mask):
    return {"ncc": ncc_metric(img, tgt).item(), "psnr": psnr_metric(img, tgt).item(),
            "ncc_valid": ncc_metric(img, tgt, mask).item(), "psnr_valid": psnr_metric(img, tgt, mask).item(),
            "psnr_gm": psnr_metric(img, tgt, mask, gain_match=True).item()}


def valid_masks(model, src, theta, disp):
    """Зона, где результат построен из реальных пикселей moving (а не из паддинга нулями)."""
    ones = torch.ones_like(src)
    m_aff = F.grid_sample(ones, F.affine_grid(theta, size=src.size(), align_corners=True), align_corners=True)
    m_full = model.stn(m_aff, disp) if disp is not None else m_aff
    return (m_aff > 0.999).float(), (m_full > 0.999).float()


def grid_error_px(theta, disp, gt_theta, hw, n=5):
    """Средняя ошибка (px) в n x n точках: предсказанная backward-map vs GT (affine + поле смещений)."""
    H, W = hw
    dev = theta.device
    lin = torch.linspace(-0.9, 0.9, n, device=dev)
    yy, xx = torch.meshgrid(lin, lin, indexing="ij")
    pts = torch.stack([xx, yy], -1).view(1, n * n, 2)                        # (x, y), нормализованные
    one = torch.ones(1, n * n, 1, device=dev)
    q_gt = torch.cat([pts, one], -1) @ gt_theta.to(dev).transpose(1, 2)
    p1 = pts
    if disp is not None:
        d = F.grid_sample(disp, pts.view(1, 1, n * n, 2), align_corners=True).view(1, 2, n * n).permute(0, 2, 1)
        p1 = pts + torch.stack([d[..., 1] * 2 / (W - 1), d[..., 0] * 2 / (H - 1)], -1)
    q = torch.cat([p1, one], -1) @ theta.transpose(1, 2)
    scale = torch.tensor([(W - 1) / 2, (H - 1) / 2], device=dev)
    return ((q - q_gt) * scale).norm(dim=-1).mean().item()


def jacobian_stats(disp):
    """Для отображения phi = id + disp: % точек с det J <= 0 и std log det J (аффинная часть det>0)."""
    u, v = disp[:, 0], disp[:, 1]
    u_y, u_x = u[:, 1:, :-1] - u[:, :-1, :-1], u[:, :-1, 1:] - u[:, :-1, :-1]
    v_y, v_x = v[:, 1:, :-1] - v[:, :-1, :-1], v[:, :-1, 1:] - v[:, :-1, :-1]
    det = (1 + u_y) * (1 + v_x) - u_x * v_y
    return (det <= 0).float().mean().item() * 100, torch.log(det.clamp(min=1e-3)).std().item()


# ==========================================
# Обучение и оценка
# ==========================================
