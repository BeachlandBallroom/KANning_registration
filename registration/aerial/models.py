"""Aerial affine/deformable network with Conv and KAN encoders."""

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from .config import COARSE_SIZE, KAN_LAYERS, N_FINE, N_ITERS


class ConvAffineNetwork(nn.Module):
    """Предсказывает similarity-преобразование: угол, лог-масштаб, tx, ty
    (4 DoF вместо полных 6) — меньше свободы, меньше шанс "нефизичного"
    решения на текстурно-однородных снимках."""
    
    def __init__(self, in_channels=2, max_angle_deg=20.0, max_translate=0.20, max_log_scale=0.10):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(in_channels, 16, 3, stride=2, padding=1),
            nn.BatchNorm2d(16), 
            nn.LeakyReLU(0.2),
            nn.Conv2d(16, 32, 3, stride=2, padding=1),
            nn.BatchNorm2d(32), 
            nn.LeakyReLU(0.2),
            nn.Conv2d(32, 64, 3, stride=2, padding=1),
            nn.BatchNorm2d(64), 
            nn.LeakyReLU(0.2),
            nn.Conv2d(64, 128, 3, stride=2, padding=1),
            nn.BatchNorm2d(128),
            nn.LeakyReLU(0.2),
        )

        # Вместо AdaptiveAvgPool2d(1) сохраняем немного пространственной
        # структуры (важно для оценки трансляции при больших сдвигах).
        self.pool = nn.AdaptiveAvgPool2d(3)

        # conv выдаёт 128 каналов, после pool(3) -> 128*3*3 = 1152
        self.fc = nn.Sequential(
            nn.Linear(128 * 3 * 3, 128),
            nn.LeakyReLU(0.2),
            nn.Linear(128, 4)
        )
        
        self.max_angle = math.radians(max_angle_deg)
        self.max_translate = max_translate
        self.max_log_scale = max_log_scale
        
        nn.init.normal_(self.fc[-1].weight, mean=0.0, std=1e-4)  # было 1e-3
        nn.init.zeros_(self.fc[-1].bias)

    def forward(self, source, target):
        x = torch.cat([source, target], dim=1)
        x = self.conv(x)
        x = self.pool(x)
        x = x.view(x.size(0), -1)

        raw = self.fc(x)  # (B,4), без микро-инициализации под identity
        angle = torch.tanh(raw[:, 0]) * self.max_angle
        log_scale = torch.tanh(raw[:, 1]) * self.max_log_scale
        tx = torch.tanh(raw[:, 2]) * self.max_translate
        ty = torch.tanh(raw[:, 3]) * self.max_translate
        scale = torch.exp(log_scale * 0.5)  # ограничивает диапазон масштаба

        cos_a = torch.cos(angle) * scale
        sin_a = torch.sin(angle) * scale

        zeros = torch.zeros_like(cos_a)
        theta = torch.stack([
            torch.stack([cos_a, -sin_a, tx], dim=1),
            torch.stack([sin_a, cos_a, ty], dim=1),
        ], dim=1)  # (B, 2, 3)
        return theta


class KANAffineNetwork(nn.Module):
    """Предсказывает similarity-преобразование: угол, лог-масштаб, tx, ty
    (4 DoF вместо полных 6) — меньше свободы, меньше шанс "нефизичного"
    решения на текстурно-однородных снимках.

    Вся KAN-нелинейность реализована сверточными слоями ConvKAN
    (fastkan/FastKANLayer больше не используется)."""
    def __init__(self, in_channels=2, max_angle_deg=20.0, max_translate=0.20, max_log_scale=0.10):
        super().__init__()
        from convkan import ConvKAN
        self.conv = nn.Sequential(
            nn.Conv2d(in_channels, 16, 3, stride=2, padding=1),
            nn.InstanceNorm2d(16), 
            nn.LeakyReLU(0.2),
            ConvKAN(16, 32, 3, stride=2, padding=1),
            nn.InstanceNorm2d(32), 
            nn.LeakyReLU(0.2),
            ConvKAN(32, 64, 3, stride=2, padding=1),
            nn.InstanceNorm2d(64), 
            nn.LeakyReLU(0.2),
            # Заменяет прежний dense FastKANLayer: ещё один свёрточный
            # KAN-слой вместо полносвязного, чтобы вся нелинейность KAN
            # оставалась сверточной (ConvKAN).
            ConvKAN(64, 128, 3, stride=2, padding=1),
            nn.InstanceNorm2d(128),
            nn.LeakyReLU(0.2),
        )

        # Вместо AdaptiveAvgPool2d(1) сохраняем немного пространственной
        # структуры (важно для оценки трансляции при больших сдвигах).
        self.pool = nn.AdaptiveAvgPool2d(3)

        # conv выдаёт 128 каналов, после pool(3) -> 128*3*3 = 1152
        self.fc = nn.Sequential(
            nn.Linear(128 * 3 * 3, 128),
            nn.LeakyReLU(0.2),
            nn.Linear(128, 4)
        )
        
        self.max_angle = math.radians(max_angle_deg)
        self.max_translate = max_translate
        self.max_log_scale = max_log_scale
        
        nn.init.normal_(self.fc[-1].weight, mean=0.0, std=1e-4)  # было 1e-3
        nn.init.zeros_(self.fc[-1].bias)

    def forward(self, source, target):
        x = torch.cat([source, target], dim=1)
        x = self.conv(x)
        x = self.pool(x)
        x = x.view(x.size(0), -1)

        raw = self.fc(x)  # (B,4), без микро-инициализации под identity
        angle = torch.tanh(raw[:, 0]) * self.max_angle
        log_scale = torch.tanh(raw[:, 1]) * self.max_log_scale
        tx = torch.tanh(raw[:, 2]) * self.max_translate
        ty = torch.tanh(raw[:, 3]) * self.max_translate
        scale = torch.exp(log_scale * 0.5)  # ограничивает диапазон масштаба

        cos_a = torch.cos(angle) * scale
        sin_a = torch.sin(angle) * scale

        zeros = torch.zeros_like(cos_a)
        theta = torch.stack([
            torch.stack([cos_a, -sin_a, tx], dim=1),
            torch.stack([sin_a, cos_a, ty], dim=1),
        ], dim=1)  # (B, 2, 3)
        return theta


def compose_affine(theta_outer, theta_inner):
    B = theta_outer.shape[0]
    bottom_row = torch.tensor([0, 0, 1], dtype=theta_outer.dtype, device=theta_outer.device)
    bottom_row = bottom_row.view(1, 1, 3).expand(B, 1, 3)

    outer_h = torch.cat([theta_outer, bottom_row], dim=1)
    inner_h = torch.cat([theta_inner, bottom_row], dim=1)

    composed_h = torch.bmm(outer_h, inner_h)
    return composed_h[:, :2, :]


class SpatialTransformer(nn.Module):
    """Применяет плотное поле смещений (displacement field) к изображению."""
    def __init__(self, size):
        super().__init__()
        vectors = [torch.arange(0, s) for s in size]
        grids = torch.meshgrid(vectors, indexing='ij')
        grid = torch.stack(grids).unsqueeze(0).float()
        self.register_buffer('grid', grid)

    def forward(self, src, flow, mode='bilinear'):
        new_locs = self.grid + flow
        shape = flow.shape[2:]
        for i in range(len(shape)):
            new_locs[:, i, ...] = 2 * (new_locs[:, i, ...] / (shape[i] - 1) - 0.5)
        new_locs = new_locs.permute(0, 2, 3, 1)[..., [1, 0]]
        return F.grid_sample(src, new_locs, align_corners=True, mode=mode)


class LightUNet(nn.Module):
    """Лёгкий U-Net, предсказывающий плотное поле деформации (displacement field)
    поверх уже аффинно выровненного изображения."""
    def __init__(self, in_channels=2, out_channels=2):
        super().__init__()
        def conv_block(in_c, out_c):
            return nn.Sequential(
                nn.Conv2d(in_c, out_c, 3, padding=1),
                nn.LeakyReLU(0.2),
                nn.Conv2d(out_c, out_c, 3, padding=1),
                nn.LeakyReLU(0.2)
            )
        self.enc1 = conv_block(in_channels, 8)
        self.enc2 = conv_block(8, 16)
        self.enc3 = conv_block(16, 32)
        self.pool = nn.MaxPool2d(2)
        self.up2 = nn.ConvTranspose2d(32, 16, 2, stride=2)
        self.dec2 = conv_block(32, 16)
        self.up1 = nn.ConvTranspose2d(16, 8, 2, stride=2)
        self.dec1 = conv_block(16, 8)
        self.out_conv = nn.Conv2d(8, out_channels, 3, padding=1)

        # Инициализация близкая к нулю: U-Net изначально почти не вносит деформаций,
        # но std увеличен с 1e-5 до 1e-3, чтобы с самого старта был ненулевой
        # градиентный сигнал (при слишком малой инициализации сеть застревает
        # в нуле и не обучается)
        nn.init.normal_(self.out_conv.weight, mean=0, std=1e-3)
        nn.init.constant_(self.out_conv.bias, 0)

    def forward(self, x):
        e1 = self.enc1(x)
        e2 = self.enc2(self.pool(e1))
        e3 = self.enc3(self.pool(e2))
        d2 = self.dec2(torch.cat([self.up2(e3), e2], dim=1))
        d1 = self.dec1(torch.cat([self.up1(d2), e1], dim=1))
        return self.out_conv(d1)


class AffineRegistrationNetwork(nn.Module):
    """Аффинная (similarity) регистрация с каскадным уточнением + деформирующий
    блок (LightUNet + SpatialTransformer). Первые итерации каскада —
    coarse-to-fine на уменьшенной копии (широкий радиус захвата для больших
    начальных смещений/поворотов), последние — на полном разрешении.
    Coarse и fine стадии используют РАЗНЫЕ веса, т.к. решают разные задачи
    (грубое выравнивание больших смещений vs точная подстройка).
    После аффинного каскада к результату применяется локальная нелинейная
    доводка (deformable stage) — предсказывается плотное поле смещений,
    устраняющее остаточные несовпадения, не описываемые аффинным
    преобразованием."""
    def __init__(self, size, coarse_size, n_iters=4, n_fine_iters=2, affine_cls=ConvAffineNetwork):
        super().__init__()
        self.size = size
        self.coarse_size = coarse_size
        self.n_iters = n_iters
        self.n_fine_iters = n_fine_iters

        # Раньше было: self.affine_net = affine_cls()
        self.affine_net_coarse = affine_cls()
        self.affine_net_fine = affine_cls()

        # Деформирующий блок
        self.unet = LightUNet()
        self.stn = SpatialTransformer(size)

    def forward(self, source, target):
        B = source.size(0)
        identity = torch.tensor([[1, 0, 0], [0, 1, 0]], dtype=source.dtype, device=source.device)
        theta_total = identity.unsqueeze(0).expand(B, 2, 3).contiguous()

        warped = source
        n_coarse_iters = self.n_iters - self.n_fine_iters

        for it in range(self.n_iters):
            use_coarse = it < n_coarse_iters
            if use_coarse:
                src_in = F.interpolate(warped, size=self.coarse_size, mode='bilinear', align_corners=True)
                tgt_in = F.interpolate(target, size=self.coarse_size, mode='bilinear', align_corners=True)
                delta_theta = self.affine_net_coarse(src_in, tgt_in)
            else:
                src_in, tgt_in = warped, target
                delta_theta = self.affine_net_fine(src_in, tgt_in)

            theta_total = compose_affine(theta_total, delta_theta)
            grid = F.affine_grid(theta_total, size=source.size(), align_corners=True)
            warped = F.grid_sample(source, grid, align_corners=True)

        warped_affine = warped

        # --- Деформирующий (нелинейный) этап ---
        x_deform = torch.cat([warped_affine, target], dim=1)
        displacement = self.unet(x_deform)
        warped_final = self.stn(warped_affine, displacement)

        return theta_total, displacement, warped_final, warped_affine

# Comparative experiment: models

class ExperimentAffineNetwork(nn.Module):
    """Similarity (угол, лог-масштаб, tx, ty). kan: какие из 4 свёрток энкодера -> ConvKAN."""
    def __init__(self, kan="none", kan_kwargs=None, in_channels=2,
                 max_angle_deg=20.0, max_translate=0.20, max_log_scale=0.10):
        super().__init__()
        if kan != "none":
            from convkan import ConvKAN
        ch = [in_channels, 16, 32, 64, 128]
        layers = []
        for i in range(4):
            if i in KAN_LAYERS[kan]:
                layers.append(ConvKAN(ch[i], ch[i + 1], 3, stride=2, padding=1, **(kan_kwargs or {})))
            else:
                layers.append(nn.Conv2d(ch[i], ch[i + 1], 3, stride=2, padding=1))
            layers += [nn.InstanceNorm2d(ch[i + 1]), nn.LeakyReLU(0.2)]
        self.conv = nn.Sequential(*layers)
        self.pool = nn.AdaptiveAvgPool2d(3)
        self.fc = nn.Sequential(nn.Linear(128 * 9, 128), nn.LeakyReLU(0.2), nn.Linear(128, 4))
        self.max_angle = math.radians(max_angle_deg)
        self.max_translate, self.max_log_scale = max_translate, max_log_scale
        nn.init.normal_(self.fc[-1].weight, mean=0.0, std=1e-4)
        nn.init.zeros_(self.fc[-1].bias)

    def forward(self, source, target):
        x = self.pool(self.conv(torch.cat([source, target], dim=1))).flatten(1)
        raw = self.fc(x)
        angle = torch.tanh(raw[:, 0]) * self.max_angle
        scale = torch.exp(torch.tanh(raw[:, 1]) * self.max_log_scale * 0.5)
        tx = torch.tanh(raw[:, 2]) * self.max_translate
        ty = torch.tanh(raw[:, 3]) * self.max_translate
        c, s = torch.cos(angle) * scale, torch.sin(angle) * scale
        return torch.stack([torch.stack([c, -s, tx], 1), torch.stack([s, c, ty], 1)], 1)


class ExperimentSpatialTransformer(nn.Module):
    """Поле смещений в ПИКСЕЛЯХ, каналы (dy, dx), определено на сетке reference."""
    def __init__(self, size):
        super().__init__()
        grids = torch.meshgrid([torch.arange(0, s) for s in size], indexing="ij")
        self.register_buffer("grid", torch.stack(grids).unsqueeze(0).float())

    def forward(self, src, flow):
        new_locs = self.grid + flow
        shape = flow.shape[2:]
        for i in range(len(shape)):
            new_locs[:, i, ...] = 2 * (new_locs[:, i, ...] / (shape[i] - 1) - 0.5)
        new_locs = new_locs.permute(0, 2, 3, 1)[..., [1, 0]]
        return F.grid_sample(src, new_locs, align_corners=True)


class ExperimentLightUNet(nn.Module):
    def __init__(self, in_channels=2, out_channels=2):
        super().__init__()
        def block(i, o):
            return nn.Sequential(nn.Conv2d(i, o, 3, padding=1), nn.LeakyReLU(0.2),
                                 nn.Conv2d(o, o, 3, padding=1), nn.LeakyReLU(0.2))
        self.enc1, self.enc2, self.enc3 = block(in_channels, 8), block(8, 16), block(16, 32)
        self.pool = nn.MaxPool2d(2)
        self.up2, self.dec2 = nn.ConvTranspose2d(32, 16, 2, stride=2), block(32, 16)
        self.up1, self.dec1 = nn.ConvTranspose2d(16, 8, 2, stride=2), block(16, 8)
        self.out_conv = nn.Conv2d(8, out_channels, 3, padding=1)
        nn.init.normal_(self.out_conv.weight, mean=0, std=1e-3)
        nn.init.constant_(self.out_conv.bias, 0)

    def forward(self, x):
        e1 = self.enc1(x)
        e2 = self.enc2(self.pool(e1))
        e3 = self.enc3(self.pool(e2))
        d2 = self.dec2(torch.cat([self.up2(e3), e2], 1))
        d1 = self.dec1(torch.cat([self.up1(d2), e1], 1))
        return self.out_conv(d1)


class RegNet(nn.Module):
    def __init__(self, size, kan="none", kan_kwargs=None, separate=True):
        super().__init__()
        self.affine_coarse = ExperimentAffineNetwork(kan, kan_kwargs)
        self.affine_fine = ExperimentAffineNetwork(kan, kan_kwargs) if separate else self.affine_coarse
        self.unet = ExperimentLightUNet()
        self.stn = ExperimentSpatialTransformer(size)

    def forward(self, source, target, deformable=True):
        B = source.size(0)
        ident = torch.tensor([[1, 0, 0], [0, 1, 0]], dtype=source.dtype, device=source.device)
        theta = ident.unsqueeze(0).expand(B, 2, 3).contiguous()
        warped = source
        for it in range(N_ITERS):
            if it < N_ITERS - N_FINE:
                s_in = F.interpolate(warped, size=COARSE_SIZE, mode="bilinear", align_corners=True)
                t_in = F.interpolate(target, size=COARSE_SIZE, mode="bilinear", align_corners=True)
                d_theta = self.affine_coarse(s_in, t_in)
            else:
                d_theta = self.affine_fine(warped, target)
            theta = compose_affine(theta, d_theta)
            grid = F.affine_grid(theta, size=source.size(), align_corners=True)
            warped = F.grid_sample(source, grid, align_corners=True)   # всегда из исходного moving
        if not deformable:
            return theta, None, warped, warped
        disp = self.unet(torch.cat([warped, target], dim=1))
        return theta, disp, self.stn(warped, disp), warped   # (theta, disp, full, affine-only)


# ==========================================
# Лоссы (для обучения) и метрики (для отчёта)
# ==========================================
