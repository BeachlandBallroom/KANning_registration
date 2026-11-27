"""Losses and overlap/centroid metrics for MRI registration."""

import numpy as np
import torch
import torch.nn.functional as F

from .config import LAMBDA_SMOOTH


def gradient_loss(flow):
    dy = torch.abs(flow[:, :, 1:, :] - flow[:, :, :-1, :])
    dx = torch.abs(flow[:, :, :, 1:] - flow[:, :, :, :-1])
    return torch.mean(dx**2) + torch.mean(dy**2)


def dice_coefficient(pred, target):
    p = (pred > 0.5).float()
    t = (target > 0.5).float()
    return (2. * (p * t).sum() + 1e-5) / (p.sum() + t.sum() + 1e-5)


def ncc_loss(I, J):
    eps = 1e-5 # Убедись, что эпсилон достаточно велик
    I_mean = I.mean(dim=[1, 2, 3], keepdim=True)
    J_mean = J.mean(dim=[1, 2, 3], keepdim=True)
    
    I_centered = I - I_mean
    J_centered = J - J_mean
    
    cov = torch.mean(I_centered * J_centered, dim=[1, 2, 3])
    I_var = torch.mean(I_centered**2, dim=[1, 2, 3])
    J_var = torch.mean(J_centered**2, dim=[1, 2, 3])
    
    # Добавляем eps под корень, чтобы избежать деления на 0
    ncc = cov / (torch.sqrt(I_var * J_var + eps)) 
    
    return -torch.mean(ncc)


def calculate_com_2d(mask):
    H, W = mask.shape[2:]
    y, x = torch.meshgrid(
        torch.arange(H, device=mask.device),
        torch.arange(W, device=mask.device),
        indexing='ij'
    )
    total_mass = mask.sum() + 1e-8
    com_y = (y * mask).sum() / total_mass
    com_x = (x * mask).sum() / total_mass
    return torch.tensor([com_y, com_x], device=mask.device)


def compute_tre_com_2d(mask_a, mask_b):
    com_a = calculate_com_2d(mask_a)
    com_b = calculate_com_2d(mask_b)
    return torch.norm(com_a - com_b).item()


def gradient_loss_3d(flow):
    dz = torch.abs(flow[:, :, 1:, :, :] - flow[:, :, :-1, :, :])
    dy = torch.abs(flow[:, :, :, 1:, :] - flow[:, :, :, :-1, :])
    dx = torch.abs(flow[:, :, :, :, 1:] - flow[:, :, :, :, :-1])
    return torch.mean(dx**2) + torch.mean(dy**2) + torch.mean(dz**2)


def ncc_loss_3d(I, J):
    eps = 1e-5 
    I_mean = I.mean(dim=[2, 3, 4], keepdim=True)
    J_mean = J.mean(dim=[2, 3, 4], keepdim=True)
    
    I_centered = I - I_mean
    J_centered = J - J_mean
    
    cov = torch.mean(I_centered * J_centered, dim=[2, 3, 4])
    I_var = torch.mean(I_centered**2, dim=[2, 3, 4])
    J_var = torch.mean(J_centered**2, dim=[2, 3, 4])
    
    ncc = cov / (torch.sqrt(I_var * J_var + eps)) 
    return -torch.mean(ncc)


def calculate_com(mask):
    D, H, W = mask.shape[2:]
    z, y, x = torch.meshgrid(
        torch.arange(D, device=mask.device),
        torch.arange(H, device=mask.device),
        torch.arange(W, device=mask.device),
        indexing='ij'
    )
    total_mass = mask.sum() + 1e-8
    com_z = (z * mask).sum() / total_mass
    com_y = (y * mask).sum() / total_mass
    com_x = (x * mask).sum() / total_mass
    return torch.tensor([com_z, com_y, com_x], device=mask.device)


def compute_tre_com(mask_a, mask_b):
    com_a = calculate_com(mask_a)
    com_b = calculate_com(mask_b)
    return torch.norm(com_a - com_b).item()

# Comparative experiment: metrics

def compute_loss(theta, disp, warped, tgt, deform):
    ident = torch.tensor([[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, 0]], dtype=theta.dtype,
                         device=theta.device).unsqueeze(0).expand_as(theta)
    loss = ncc_loss_3d(warped, tgt) + 1e-4 * F.mse_loss(theta, ident)
    return loss + LAMBDA_SMOOTH * gradient_loss_3d(disp) if deform else loss


def dice(p, t):
    p, t = (p > 0.5).float(), (t > 0.5).float()
    return ((2 * (p * t).sum() + 1e-5) / (p.sum() + t.sum() + 1e-5)).item()


def dice_labels(p, t):
    """Средний Dice по структурам, присутствующим в target (метка 0 — фон)."""
    labs = torch.unique(t)
    ds = [(2 * ((p == l) & (t == l)).sum() / ((p == l).sum() + (t == l).sum()).clamp(min=1)).item()
          for l in labs if l > 0]
    return float(np.mean(ds)) if ds else float("nan")


def centroid_dist(a, b):
    """Расстояние между центроидами масок (воксели при SIZE). Это НЕ TRE по анатомическим ориентирам."""
    def com(m):
        z, y, x = torch.meshgrid(*[torch.arange(s, device=m.device) for s in m.shape[2:]], indexing="ij")
        tot = m.sum() + 1e-8
        return torch.stack([(z * m).sum() / tot, (y * m).sum() / tot, (x * m).sum() / tot])
    return torch.norm(com(a) - com(b)).item()


def ncc_masked(I, J, m):
    n = m.sum().clamp(min=1)
    Ic, Jc = (I - (I * m).sum() / n) * m, (J - (J * m).sum() / n) * m
    return ((Ic * Jc).sum() / torch.sqrt((Ic ** 2).sum() * (Jc ** 2).sum() + 1e-12)).item()


def jacobian_stats(disp, mask):
    """phi = id + disp (воксели): % точек с det J <= 0 и std log det J внутри маски target."""
    def d(c, axis):
        x = disp[:, c].diff(dim=axis)
        sl = [slice(None)] + [slice(0, -1) if a != axis else slice(None) for a in (1, 2, 3)]
        return x[tuple(sl)]
    J = [[d(c, a) + (1.0 if c == a - 1 else 0.0) for a in (1, 2, 3)] for c in range(3)]
    det = (J[0][0] * (J[1][1] * J[2][2] - J[1][2] * J[2][1]) - J[0][1] * (J[1][0] * J[2][2] - J[1][2] * J[2][0])
           + J[0][2] * (J[1][0] * J[2][1] - J[1][1] * J[2][0]))
    m = mask[:, 0, :-1, :-1, :-1] > 0.5
    det = det[m]
    return (det <= 0).float().mean().item() * 100, torch.log(det.clamp(min=1e-3)).std().item()


def warp_vol(model, x, theta, disp, mode="nearest"):
    if theta is None:
        return x
    x = F.grid_sample(x, F.affine_grid(theta, size=x.size(), align_corners=True), mode=mode, align_corners=True)
    return model.stn(x, disp, mode=mode) if disp is not None else x


# ==========================================
# Обучение и оценка
# ==========================================
