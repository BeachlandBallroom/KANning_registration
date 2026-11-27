"""MRI registration models."""

import torch
import torch.nn as nn
import torch.nn.functional as F

from .config import COARSE_SIZE, KAN_LAYERS


# 2D MRI

class ConvAffineNetwork2D(nn.Module):
    def __init__(self, in_channels=2):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(in_channels, 16, 3, stride=2, padding=1),  # 128
            nn.LeakyReLU(0.2),
            nn.Conv2d(16, 32, 3, stride=2, padding=1), # 64
            nn.LeakyReLU(0.2),
            nn.Conv2d(32, 64, 3, stride=2, padding=1), # 32
            nn.LeakyReLU(0.2),
            nn.Conv2d(64, 128, 3, stride=2, padding=1), # 16
            nn.LeakyReLU(0.2),
            nn.AdaptiveAvgPool2d(1) # <-- ОБЯЗАТЕЛЬНО ВЕРНУТЬ
        )
        self.fc = nn.Sequential(
            nn.Linear(128, 256), # Теперь здесь просто 128, а не 32768
            nn.LeakyReLU(0.2),
            nn.Linear(256, 6)
        )
        
        self.fc[-1].weight.data.zero_()
        self.fc[-1].bias.data.copy_(torch.tensor([1, 0, 0, 0, 1, 0], dtype=torch.float))

    def forward(self, source, target):
        x = torch.cat([source, target], dim=1)
        x = self.conv(x)
        x = x.view(x.size(0), -1) # Flatten (B, 128, 1, 1) -> (B, 128)
        theta = self.fc(x).view(-1, 2, 3)
        return theta


class FastKANAffineNetwork2D(nn.Module):
    def __init__(self, in_channels=2):
        super().__init__()
        from fastkan import FastKANLayer
        self.conv = nn.Sequential(
            nn.Conv2d(in_channels, 16, 3, stride=2, padding=1),  # 128
            nn.LeakyReLU(0.2),
            nn.Conv2d(16, 32, 3, stride=2, padding=1), # 64
            nn.LeakyReLU(0.2),
            nn.Conv2d(32, 64, 3, stride=2, padding=1), # 32
            nn.LeakyReLU(0.2),
            nn.AdaptiveAvgPool2d(1) # Пулинг здесь, чтобы получить вектор для FastKAN
        )
        
        # FastKAN заменяет ConvKAN и принимает плоский тензор на 64 признака
        self.fast_kan = FastKANLayer(64, 128)
        
        self.fc = nn.Sequential(
            nn.Linear(128, 256), 
            nn.LeakyReLU(0.2),
            nn.Linear(256, 6)
        )
        
        self.fc[-1].weight.data.zero_()
        self.fc[-1].bias.data.copy_(torch.tensor([1, 0, 0, 0, 1, 0], dtype=torch.float))

    def forward(self, source, target):
        x = torch.cat([source, target], dim=1)
        x = self.conv(x)
        x = x.view(x.size(0), -1) # Flatten (B, 64, 1, 1) -> (B, 64)
        x = self.fast_kan(x)      # Применяем FastKAN (B, 128)
        theta = self.fc(x).view(-1, 2, 3)
        return theta


class SpatialTransformer(nn.Module):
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
        
        # Инициализация близкая к нулю: U-Net изначально не вносит деформаций
        nn.init.normal_(self.out_conv.weight, mean=0, std=1e-5)
        nn.init.constant_(self.out_conv.bias, 0)

    def forward(self, x):
        e1 = self.enc1(x)
        e2 = self.enc2(self.pool(e1))
        e3 = self.enc3(self.pool(e2))
        d2 = self.dec2(torch.cat([self.up2(e3), e2], dim=1))
        d1 = self.dec1(torch.cat([self.up1(d2), e1], dim=1))
        return self.out_conv(d1)


class RegistrationNetwork2D(nn.Module):
    def __init__(self, size, affine_cls=ConvAffineNetwork2D):
        super().__init__()
        self.size = size
        self.affine_net = affine_cls()
        self.unet = LightUNet()
        self.stn = SpatialTransformer(size)

    def forward(self, source, target):
        theta = self.affine_net(source, target)
        grid_affine = F.affine_grid(theta, size=source.size(), align_corners=True)
        warped_affine = F.grid_sample(source, grid_affine, align_corners=True)

        x_deform = torch.cat([warped_affine, target], dim=1)
        displacement = self.unet(x_deform)
        warped_final = self.stn(warped_affine, displacement)

        return theta, displacement, warped_final, warped_affine


# 3D MRI

class ConvAffineNetwork3D(nn.Module):
    def __init__(self, in_channels=2):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv3d(in_channels, 16, 3, stride=2, padding=1),
            nn.LeakyReLU(0.2),
            nn.Conv3d(16, 32, 3, stride=2, padding=1),
            nn.LeakyReLU(0.2),
            nn.Conv3d(32, 64, 3, stride=2, padding=1),
            nn.LeakyReLU(0.2),
            nn.Conv3d(64, 128, 3, stride=2, padding=1),
            nn.LeakyReLU(0.2),
            nn.AdaptiveAvgPool3d(1)
        )
        self.fc = nn.Sequential(
            nn.Linear(128, 256),
            nn.LeakyReLU(0.2),
            nn.Linear(256, 12) 
        )
        
        self.fc[-1].weight.data.zero_()
        self.fc[-1].bias.data.copy_(torch.tensor([1, 0, 0, 0, 
                                                  0, 1, 0, 0, 
                                                  0, 0, 1, 0], dtype=torch.float))

    def forward(self, source, target):
        x = torch.cat([source, target], dim=1)
        x = self.conv(x)
        x = x.view(x.size(0), -1) 
        theta = self.fc(x).view(-1, 3, 4)
        return theta


class KANAffineNetwork3D(nn.Module):
    def __init__(self, in_channels=2):
        super().__init__()
        from ConvKAN3D.ConvKAN3D import effConvKAN3D
        self.conv = nn.Sequential(
            effConvKAN3D(in_channels, 16, 3, stride=2, padding=1),
            nn.LeakyReLU(0.2),
            effConvKAN3D(16, 32, 3, stride=2, padding=1),
            nn.LeakyReLU(0.2),
            effConvKAN3D(32, 64, 3, stride=2, padding=1),
            nn.LeakyReLU(0.2),
            effConvKAN3D(64, 128, 3, stride=2, padding=1),
            nn.AdaptiveAvgPool3d(1)
        )

        self.fc = nn.Sequential(
            nn.Linear(128, 256),
            nn.LeakyReLU(0.2),
            # Аффинная матрица 3D имеет размер 3x4 (12 параметров)
            nn.Linear(256, 12) 
        )
        
        self.fc[-1].weight.data.zero_()
        # Идентичная матрица 3D
        self.fc[-1].bias.data.copy_(torch.tensor([1, 0, 0, 0, 
                                                  0, 1, 0, 0, 
                                                  0, 0, 1, 0], dtype=torch.float))

    def forward(self, source, target):
        x = torch.cat([source, target], dim=1)
        x = self.conv(x)
        x = x.view(x.size(0), -1) 
        theta = self.fc(x).view(-1, 3, 4)
        return theta


class SpatialTransformer3D(nn.Module):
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
            
        new_locs = new_locs[:, [2, 1, 0], ...]
        new_locs = new_locs.permute(0, 2, 3, 4, 1) 
        return F.grid_sample(src, new_locs, align_corners=True, mode=mode)


class LightUNet3D(nn.Module):
    def __init__(self, in_channels=2, out_channels=3): 
        super().__init__()
        def conv_block(in_c, out_c):
            return nn.Sequential(
                nn.Conv3d(in_c, out_c, 3, padding=1),
                nn.LeakyReLU(0.2),
                nn.Conv3d(out_c, out_c, 3, padding=1),
                nn.LeakyReLU(0.2)
            )
        self.enc1 = conv_block(in_channels, 8)
        self.enc2 = conv_block(8, 16)
        self.enc3 = conv_block(16, 32)
        self.pool = nn.MaxPool3d(2)
        self.up2 = nn.ConvTranspose3d(32, 16, 2, stride=2)
        self.dec2 = conv_block(32, 16)
        self.up1 = nn.ConvTranspose3d(16, 8, 2, stride=2)
        self.dec1 = conv_block(16, 8)
        self.out_conv = nn.Conv3d(8, out_channels, 3, padding=1)
        
        nn.init.normal_(self.out_conv.weight, mean=0, std=1e-5)
        nn.init.constant_(self.out_conv.bias, 0)

    def forward(self, x):
        e1 = self.enc1(x)
        e2 = self.enc2(self.pool(e1))
        e3 = self.enc3(self.pool(e2))
        d2 = self.dec2(torch.cat([self.up2(e3), e2], dim=1))
        d1 = self.dec1(torch.cat([self.up1(d2), e1], dim=1))
        return self.out_conv(d1)


class RegistrationNetwork3D(nn.Module):
    def __init__(self, size, affine_cls=ConvAffineNetwork3D):
        super().__init__()
        self.size = size
        self.affine_net = affine_cls()
        self.unet = LightUNet3D()
        self.stn = SpatialTransformer3D(size)

    def forward(self, source, target):
        theta = self.affine_net(source, target)
        grid_affine = F.affine_grid(theta, size=source.size(), align_corners=True)
        warped_affine = F.grid_sample(source, grid_affine, align_corners=True)

        x_deform = torch.cat([warped_affine, target], dim=1)
        displacement = self.unet(x_deform)
        warped_final = self.stn(warped_affine, displacement)

        return theta, displacement, warped_final, warped_affine

# Comparative experiment: models

class AffineNet3D(nn.Module):
    """Как в загруженном скрипте: 4 свёртки stride 2, MLP -> 12 параметров (3x4), инициализация = identity."""
    def __init__(self, kan="none", kan_kwargs=None):
        super().__init__()
        if kan != "none":
            from ConvKAN3D.ConvKAN3D import effConvKAN3D
        ch, layers = [2, 16, 32, 64, 128], []
        for i in range(4):
            if i in KAN_LAYERS[kan]:
                layers.append(effConvKAN3D(ch[i], ch[i + 1], 3, stride=2, padding=1, **(kan_kwargs or {})))
            else:
                layers.append(nn.Conv3d(ch[i], ch[i + 1], 3, stride=2, padding=1))
            if i < 3:
                layers.append(nn.LeakyReLU(0.2))
        self.conv = nn.Sequential(*layers, nn.AdaptiveAvgPool3d(1))
        self.fc = nn.Sequential(nn.Linear(128, 256), nn.LeakyReLU(0.2), nn.Linear(256, 12))
        self.fc[-1].weight.data.zero_()
        self.fc[-1].bias.data.copy_(torch.tensor([1., 0, 0, 0, 0, 1., 0, 0, 0, 0, 1., 0]))

    def forward(self, source, target):
        x = self.conv(torch.cat([source, target], dim=1)).flatten(1)
        return self.fc(x).view(-1, 3, 4)


def compose_affine(outer, inner):
    B = outer.shape[0]
    bottom = torch.tensor([0, 0, 0, 1], dtype=outer.dtype, device=outer.device).view(1, 1, 4).expand(B, 1, 4)
    return torch.bmm(torch.cat([outer, bottom], 1), torch.cat([inner, bottom], 1))[:, :3, :]


class ExperimentSpatialTransformer3D(nn.Module):
    """Поле смещений в ВОКСЕЛЯХ, каналы (dz, dy, dx), определено на сетке reference."""
    def __init__(self, size):
        super().__init__()
        grids = torch.meshgrid([torch.arange(0, s) for s in size], indexing="ij")
        self.register_buffer("grid", torch.stack(grids).unsqueeze(0).float())

    def forward(self, src, flow, mode="bilinear"):
        new_locs = self.grid + flow
        for i, s in enumerate(flow.shape[2:]):
            new_locs[:, i, ...] = 2 * (new_locs[:, i, ...] / (s - 1) - 0.5)
        new_locs = new_locs[:, [2, 1, 0], ...].permute(0, 2, 3, 4, 1)
        return F.grid_sample(src, new_locs, align_corners=True, mode=mode)


class ExperimentLightUNet3D(nn.Module):
    def __init__(self, in_channels=2, out_channels=3):
        super().__init__()
        def block(i, o):
            return nn.Sequential(nn.Conv3d(i, o, 3, padding=1), nn.LeakyReLU(0.2),
                                 nn.Conv3d(o, o, 3, padding=1), nn.LeakyReLU(0.2))
        self.enc1, self.enc2, self.enc3 = block(in_channels, 8), block(8, 16), block(16, 32)
        self.pool = nn.MaxPool3d(2)
        self.up2, self.dec2 = nn.ConvTranspose3d(32, 16, 2, stride=2), block(32, 16)
        self.up1, self.dec1 = nn.ConvTranspose3d(16, 8, 2, stride=2), block(16, 8)
        self.out_conv = nn.Conv3d(8, out_channels, 3, padding=1)
        nn.init.normal_(self.out_conv.weight, mean=0, std=1e-3)   # как в 2D (1e-5 в старом скрипте — слишком мало)
        nn.init.constant_(self.out_conv.bias, 0)

    def forward(self, x):
        e1 = self.enc1(x)
        e2 = self.enc2(self.pool(e1))
        e3 = self.enc3(self.pool(e2))
        d2 = self.dec2(torch.cat([self.up2(e3), e2], 1))
        d1 = self.dec1(torch.cat([self.up1(d2), e1], 1))
        return self.out_conv(d1)


class RegNet3D(nn.Module):
    def __init__(self, size, kan, iters, fine, separate):
        super().__init__()
        self.iters, self.fine = iters, fine
        self.affine_fine = AffineNet3D(kan)
        coarse_used = iters - fine > 0
        self.affine_coarse = AffineNet3D(kan) if (coarse_used and separate) else self.affine_fine
        self.unet = ExperimentLightUNet3D()
        self.stn = ExperimentSpatialTransformer3D(size)

    def forward(self, source, target, deformable=True):
        B = source.size(0)
        ident = torch.tensor([[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, 0]], dtype=source.dtype, device=source.device)
        theta = ident.unsqueeze(0).expand(B, 3, 4).contiguous()
        warped = source
        for it in range(self.iters):
            if it < self.iters - self.fine:
                s_in = F.interpolate(warped, size=COARSE_SIZE, mode="trilinear", align_corners=True)
                t_in = F.interpolate(target, size=COARSE_SIZE, mode="trilinear", align_corners=True)
                d_theta = self.affine_coarse(s_in, t_in)
            else:
                d_theta = self.affine_fine(warped, target)
            theta = compose_affine(theta, d_theta)
            warped = F.grid_sample(source, F.affine_grid(theta, size=source.size(), align_corners=True), align_corners=True)
        if not deformable:
            return theta, None, warped, warped
        disp = self.unet(torch.cat([warped, target], dim=1))
        return theta, disp, self.stn(warped, disp), warped          # (theta, disp, full, affine-only)


# ==========================================
# Лоссы и метрики
# ==========================================
