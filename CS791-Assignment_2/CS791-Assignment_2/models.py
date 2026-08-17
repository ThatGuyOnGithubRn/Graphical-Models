# models.py

import torch
import torch.nn as nn
import math

class SinusoidalPositionEmbeddings(nn.Module):
    """
    Module for generating sinusoidal position embeddings for the timesteps.
    """
    def __init__(self, dim):
        super().__init__()
        self.dim = dim

    def forward(self, time):
        device = time.device
        half_dim = self.dim // 2
        embeddings = math.log(10000) / (half_dim - 1)
        embeddings = torch.exp(torch.arange(half_dim, device=device) * -embeddings)
        embeddings = time[:, None] * embeddings[None, :]
        embeddings = torch.cat((embeddings.sin(), embeddings.cos()), dim=-1)
        return embeddings

class ResidualConvBlock(nn.Module):
    """
    A residual block with two convolutions, GroupNorm, and SiLU activation.
    Time embeddings are incorporated into the block.
    """
    def __init__(self, in_channels, out_channels, time_emb_dim, is_res=False):
        super().__init__()
        self.is_res = is_res
        self.same_channels = in_channels == out_channels

        self.conv1 = nn.Conv2d(in_channels, out_channels, 3, 1, 1)
        self.conv2 = nn.Conv2d(out_channels, out_channels, 3, 1, 1)
        
        self.time_emb = nn.Linear(time_emb_dim, out_channels)
        
        self.gn1 = nn.GroupNorm(8, in_channels)
        self.gn2 = nn.GroupNorm(8, out_channels)
        
        self.silu = nn.SiLU()
        self.time_silu = nn.SiLU()
        
        if is_res:
            self.res_conv = nn.Conv2d(in_channels, out_channels, 1) if not self.same_channels else nn.Identity()

    def forward(self, x, t):
        h = self.silu(self.gn1(x))
        h = self.conv1(h)
        h += self.time_emb(self.time_silu(t))[:, :, None, None]
        h = self.silu(self.gn2(h))
        h = self.conv2(h)
        
        if self.is_res:
            return h + self.res_conv(x)
        return h

# --- D3PM Unet (Existing Code, Unchanged) ---
class Unet(nn.Module):
    def __init__(self, num_classes=None, num_pixel_vals=257):
        super().__init__()
        self.num_classes = num_classes
        self.num_pixel_vals = num_pixel_vals
        self.pixel_embedding = nn.Embedding(self.num_pixel_vals, 32)
        time_emb_dim = 128
        self.time_mlp = nn.Sequential(SinusoidalPositionEmbeddings(time_emb_dim), nn.Linear(time_emb_dim, time_emb_dim * 4), nn.SiLU(), nn.Linear(time_emb_dim * 4, time_emb_dim))
        if num_classes is not None: self.label_emb = nn.Embedding(num_classes, time_emb_dim)
        self.down1 = ResidualConvBlock(32, 64, time_emb_dim, is_res=True)
        self.pool1 = nn.MaxPool2d(2)
        self.down2 = ResidualConvBlock(64, 128, time_emb_dim, is_res=True)
        self.pool2 = nn.MaxPool2d(2)
        self.bot1 = ResidualConvBlock(128, 256, time_emb_dim)
        self.bot2 = ResidualConvBlock(256, 128, time_emb_dim)
        self.up1 = nn.ConvTranspose2d(128, 64, 2, 2)
        self.up2 = ResidualConvBlock(192, 64, time_emb_dim, is_res=True)
        self.up3 = nn.ConvTranspose2d(64, 32, 2, 2)
        self.up4 = ResidualConvBlock(96, 32, time_emb_dim, is_res=True)
        self.out = nn.Conv2d(32, self.num_pixel_vals, 1)

    def forward(self, x, t, y=None):
        x = self.pixel_embedding(x.squeeze(1)).permute(0, 3, 1, 2)
        t = self.time_mlp(t)
        if self.num_classes is not None:
            if y is None: raise ValueError("Class labels `y` must be provided for conditional model.")
            t += self.label_emb(y)
        x1 = self.down1(x, t)
        x2 = self.pool1(x1)
        x3 = self.down2(x2, t)
        x4 = self.pool2(x3)
        x5 = self.bot1(x4, t)
        x6 = self.bot2(x5, t)
        x7 = self.up1(x6)
        x7 = torch.cat([x7, x3], dim=1)
        x8 = self.up2(x7, t)
        x9 = self.up3(x8)
        x9 = torch.cat([x9, x1], dim=1)
        x10 = self.up4(x9, t)
        return self.out(x10)

class D3PM(nn.Module):
    def __init__(self):
        super().__init__()
        self.model = Unet(num_classes=None)
    def forward(self, x, t):
        return self.model(x, t)

class ConditionalD3PM(nn.Module):
    def __init__(self, num_classes):
        super().__init__()
        self.num_classes = num_classes
        self.model = Unet(num_classes=self.num_classes)
    def forward(self, x, t, y):
        return self.model(x, t, y)

# --- New Unet for DDPM ---
class UnetDDPM(nn.Module):
    """
    A U-Net tailored for DDPMs which operate on continuous data.
    It predicts the noise added to the image.
    """
    def __init__(self, num_classes=None):
        super().__init__()
        self.num_classes = num_classes

        # Initial convolution for the input image (1 channel for MNIST)
        self.inc = nn.Conv2d(1, 64, kernel_size=3, padding=1)

        time_emb_dim = 128
        self.time_mlp = nn.Sequential(SinusoidalPositionEmbeddings(time_emb_dim), nn.Linear(time_emb_dim, time_emb_dim * 4), nn.SiLU(), nn.Linear(time_emb_dim * 4, time_emb_dim))
        if num_classes is not None: self.label_emb = nn.Embedding(num_classes, time_emb_dim)

        # Downsampling path
        self.down1 = ResidualConvBlock(64, 128, time_emb_dim)
        self.pool1 = nn.MaxPool2d(2)
        self.down2 = ResidualConvBlock(128, 256, time_emb_dim)
        self.pool2 = nn.MaxPool2d(2)

        # Bottleneck
        self.bot1 = ResidualConvBlock(256, 256, time_emb_dim)

        # Upsampling path
        self.up1 = nn.ConvTranspose2d(256, 128, 2, 2)
        self.up2 = ResidualConvBlock(384, 128, time_emb_dim, is_res=True)
        self.up3 = nn.ConvTranspose2d(128, 64, 2, 2)
        self.up4 = ResidualConvBlock(192, 64, time_emb_dim, is_res=True)

        # Final output layer to predict noise (1 channel)
        self.out = nn.Conv2d(64, 1, 1)

    def forward(self, x, t, y=None):
        t = self.time_mlp(t)
        if self.num_classes is not None:
            if y is None: raise ValueError("Class labels `y` must be provided for conditional model.")
            t += self.label_emb(y)
        
        x = self.inc(x)
        
        x1 = self.down1(x, t)
        x2 = self.pool1(x1)
        x3 = self.down2(x2, t)
        x4 = self.pool2(x3)

        x5 = self.bot1(x4, t)
        
        x6 = self.up1(x5)
        x6 = torch.cat([x6, x3], dim=1)
        x7 = self.up2(x6, t)
        x8 = self.up3(x7)
        x8 = torch.cat([x8, x1], dim=1)
        x9 = self.up4(x8, t)

        return self.out(x9)


class DDPM(nn.Module):
    def __init__(self):
        super().__init__()
        self.model = UnetDDPM(num_classes=None)
    
    def forward(self, x, t):
        return self.model(x, t)

class ConditionalDDPM(nn.Module):
    def __init__(self, num_classes):
        super().__init__()
        self.num_classes = num_classes
        self.model = UnetDDPM(num_classes=self.num_classes)

    def forward(self, x, t, y):
        return self.model(x, t, y)