"""HiNet: Deep Image Hiding by Invertible Neural Network (DWT + Affine Coupling + STE).

Upgrades Baluja's Prep-Hide-Reveal CNN to a Discrete Wavelet Transform (Haar DWT/IWT)
Invertible Neural Network inspired by Jing et al. (ICCV 2021), engineered for:
  - Exact 8-bit lossless PNG survival via Straight-Through Estimator (STE) quantization
  - Low-frequency LL wavelet preservation (eliminates color tint / ghosting on flat skies)
  - YCbCr chroma + SSIM perceptual loss (vivid colors and sharp structure)
  - Pure PyTorch ops with zero external wavelet dependencies (clean ONNX / WebGPU export)
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint


def ste_quantize_8bit(x: torch.Tensor) -> torch.Tensor:
    """Straight-Through Estimator (STE) simulating exact 8-bit lossless PNG quantization.

    Forward pass: clamps to [0, 1] and rounds to nearest 1/255 increment.
    Backward pass: passes gradients straight through the rounding step.
    """
    orig_dtype = x.dtype
    xf = x.float()
    x_clamped = torch.clamp(xf, 0.0, 1.0)
    x_rounded = torch.round(x_clamped * 255.0) / 255.0
    out = x_clamped + (x_rounded - x_clamped).detach()
    return out.to(orig_dtype)


class HaarDWT(nn.Module):
    """2D Haar Discrete Wavelet Transform: (B, C, H, W) -> (B, 4*C, H/2, W/2).

    Outputs concatenated subbands in order [LL, LH, HL, HH].
    Uses pure tensor slicing (exact, differentiable, ONNX/WebGPU compatible).
    """

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x01 = x[:, :, 0::2, :] * 0.5
        x02 = x[:, :, 1::2, :] * 0.5
        x1 = x01[:, :, :, 0::2]
        x2 = x02[:, :, :, 0::2]
        x3 = x01[:, :, :, 1::2]
        x4 = x02[:, :, :, 1::2]

        ll = x1 + x2 + x3 + x4
        hl = -x1 - x2 + x3 + x4
        lh = -x1 + x2 - x3 + x4
        hh = x1 - x2 - x3 + x4
        return torch.cat((ll, lh, hl, hh), dim=1)


class HaarIWT(nn.Module):
    """Exact Inverse 2D Haar Wavelet Transform: (B, 4*C, H/2, W/2) -> (B, C, H, W).

    Satisfies HaarIWT()(HaarDWT()(x)) == x up to floating-point precision (~1e-7).
    Implemented via PixelShuffle so it exports cleanly to ONNX without scatter ops.
    """

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        c = x.shape[1] // 4
        ll = x[:, 0:c, :, :] * 0.5
        lh = x[:, c : 2 * c, :, :] * 0.5
        hl = x[:, 2 * c : 3 * c, :, :] * 0.5
        hh = x[:, 3 * c : 4 * c, :, :] * 0.5

        # Reconstruct the 2x2 spatial block per channel:
        # top-left (x1), top-right (x3), bottom-left (x2), bottom-right (x4)
        x1 = ll - hl - lh + hh
        x3 = ll + hl - lh - hh
        x2 = ll - hl + lh - hh
        x4 = ll + hl + lh + hh

        # Interleave into (B, C, 4, H/2, W/2) -> (B, C*4, H/2, W/2) -> PixelShuffle(2)
        b, _, h, w = ll.shape
        stacked = torch.stack((x1, x3, x2, x4), dim=2).reshape(b, c * 4, h, w)
        return F.pixel_shuffle(stacked, upscale_factor=2)


class DenseBlock(nn.Module):
    """5-layer residual DenseNet subnetwork used inside each HiNet coupling block.

    The final convolution is zero-initialized so the invertible block starts as an
    exact identity transform at initialization.
    """

    def __init__(self, in_channels: int, out_channels: int, growth_channels: int = 32):
        super().__init__()
        gc = growth_channels
        self.conv1 = nn.Conv2d(in_channels, gc, kernel_size=3, padding=1)
        self.conv2 = nn.Conv2d(in_channels + gc, gc, kernel_size=3, padding=1)
        self.conv3 = nn.Conv2d(in_channels + 2 * gc, gc, kernel_size=3, padding=1)
        self.conv4 = nn.Conv2d(in_channels + 3 * gc, gc, kernel_size=3, padding=1)
        self.conv5 = nn.Conv2d(in_channels + 4 * gc, out_channels, kernel_size=3, padding=1)
        self.act = nn.LeakyReLU(negative_slope=0.2, inplace=True)

        self._init_weights()

    def _init_weights(self) -> None:
        for conv in (self.conv1, self.conv2, self.conv3, self.conv4):
            nn.init.kaiming_normal_(conv.weight, a=0.2, mode="fan_in", nonlinearity="leaky_relu")
            if conv.bias is not None:
                nn.init.zeros_(conv.bias)
        nn.init.zeros_(self.conv5.weight)
        if self.conv5.bias is not None:
            nn.init.zeros_(self.conv5.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x1 = self.act(self.conv1(x))
        x2 = self.act(self.conv2(torch.cat((x, x1), dim=1)))
        x3 = self.act(self.conv3(torch.cat((x, x1, x2), dim=1)))
        x4 = self.act(self.conv4(torch.cat((x, x1, x2, x3), dim=1)))
        return self.conv5(torch.cat((x, x1, x2, x3, x4), dim=1))


class InvBlock(nn.Module):
    """Single HiNet Invertible Affine Coupling Block operating on (cover_feat, secret_feat).

    Forward (Hide):
        y1 = x1 + phi(x2)
        s  = clamp * (2 * sigmoid(rho(y1)) - 1)
        y2 = x2 * exp(s) + eta(y1)

    Inverse (Reveal):
        s  = clamp * (2 * sigmoid(rho(y1)) - 1)
        x2 = (y2 - eta(y1)) * exp(-s)
        x1 = y1 - phi(x2)
    """

    def __init__(self, channels: int = 12, growth_channels: int = 32, clamp: float = 2.0):
        super().__init__()
        self.clamp = clamp
        self.phi = DenseBlock(channels, channels, growth_channels=growth_channels)
        self.rho = DenseBlock(channels, channels, growth_channels=growth_channels)
        self.eta = DenseBlock(channels, channels, growth_channels=growth_channels)

    def _scale(self, y1: torch.Tensor) -> torch.Tensor:
        return self.clamp * (torch.sigmoid(self.rho(y1)) * 2.0 - 1.0)

    def forward(
        self, x1: torch.Tensor, x2: torch.Tensor, rev: bool = False
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if not rev:
            y1 = x1 + self.phi(x2)
            s = self._scale(y1)
            y2 = x2 * torch.exp(s) + self.eta(y1)
            return y1, y2
        else:
            s = self._scale(x1)
            y2 = (x2 - self.eta(x1)) * torch.exp(-s)
            y1 = x1 - self.phi(y2)
            return y1, y2


class HiNet(nn.Module):
    """Full HiNet Deep Steganography Network (Haar DWT + N InvBlocks + Haar IWT).

    Args:
        num_blocks: Number of invertible coupling blocks (default: 12; paper uses 16).
        growth_channels: DenseBlock growth rate (default: 32; 24 for ultra-light WebGPU).
        clamp: Scale clamp bound for affine coupling stability (default: 2.0).
        use_ste: Apply Straight-Through 8-bit quantization between encode & decode during training.
        z_noise_std: Std of auxiliary Gaussian z sampled during training reverse pass (default: 1.0).
                     At eval/inference, deterministic zeros are used (no RNG needed in ONNX/WebGPU).
    """

    def __init__(
        self,
        num_blocks: int = 12,
        growth_channels: int = 32,
        clamp: float = 2.0,
        use_ste: bool = True,
        z_noise_std: float = 1.0,
        use_checkpoint: bool = True,
        checkpoint_every: int = 2,
    ):
        super().__init__()
        self.num_blocks = num_blocks
        self.use_ste = use_ste
        self.z_noise_std = z_noise_std
        self.use_checkpoint = use_checkpoint
        self.checkpoint_every = max(1, checkpoint_every)

        self.dwt = HaarDWT()
        self.iwt = HaarIWT()
        self.blocks = nn.ModuleList(
            [InvBlock(channels=12, growth_channels=growth_channels, clamp=clamp) for _ in range(num_blocks)]
        )

    def _run_block(self, idx: int, block: InvBlock, x1: torch.Tensor, x2: torch.Tensor, rev: bool):
        if self.training and self.use_checkpoint and (idx % self.checkpoint_every == 0):
            return checkpoint(block, x1, x2, rev, use_reentrant=False)
        return block(x1, x2, rev=rev)

    def encode_with_dwt(
        self, cover: torch.Tensor, secret: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Forward hiding pass returning (stego, cover_dwt, stego_dwt, z_dwt)."""
        cover_dwt = self.dwt(cover)
        secret_dwt = self.dwt(secret)

        x1, x2 = cover_dwt, secret_dwt
        for idx, block in enumerate(self.blocks):
            x1, x2 = self._run_block(idx, block, x1, x2, rev=False)

        stego_dwt, z_dwt = x1, x2
        stego = self.iwt(stego_dwt)
        return stego, cover_dwt, stego_dwt, z_dwt

    def encode(self, cover: torch.Tensor, secret: torch.Tensor) -> torch.Tensor:
        """Hides `secret` inside `cover` and returns clamped stego RGB image in [0, 1]."""
        stego, _, _, _ = self.encode_with_dwt(cover, secret)
        return torch.clamp(stego, 0.0, 1.0)

    def decode(self, stego: torch.Tensor, z: torch.Tensor | None = None, clamp: bool = True) -> torch.Tensor:
        """Reveals the hidden RGB secret image from a stego image in [0, 1]."""
        stego_dwt = self.dwt(stego)
        if z is None:
            z = torch.zeros_like(stego_dwt)

        x1, x2 = stego_dwt, z
        for idx, block in enumerate(reversed(self.blocks)):
            x1, x2 = self._run_block(idx, block, x1, x2, rev=True)

        revealed = self.iwt(x2)
        return torch.clamp(revealed, 0.0, 1.0) if clamp else revealed

    def forward(
        self, cover: torch.Tensor, secret: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """End-to-end training/eval forward pass.

        During training, returns unclamped (stego_raw, revealed_raw) so MSE/L1
        gradients never saturate at 0/1, while passing STE-quantized 8-bit stego
        into the reveal path. During eval, returns clamped [0, 1] tensors.
        """
        stego_raw, cover_dwt, stego_dwt, _ = self.encode_with_dwt(cover, secret)

        if self.training and self.use_ste:
            stego_for_reveal = ste_quantize_8bit(stego_raw)
        else:
            stego_for_reveal = torch.clamp(stego_raw, 0.0, 1.0)

        # Mix random Gaussian z and zero z during training so deterministic z=0
        # at inference/ONNX time is strictly in-distribution and invariant to z.
        if self.training and self.z_noise_std > 0.0:
            mask = (torch.rand(stego_dwt.size(0), 1, 1, 1, device=stego_dwt.device) < 0.5).to(stego_dwt.dtype)
            z_rev = torch.randn_like(stego_dwt) * self.z_noise_std * mask
        else:
            z_rev = torch.zeros_like(stego_dwt)

        revealed = self.decode(stego_for_reveal, z=z_rev, clamp=not self.training)
        stego = stego_raw if self.training else torch.clamp(stego_raw, 0.0, 1.0)
        return stego, revealed, cover_dwt, stego_dwt


class HiNetEncoderONNX(nn.Module):
    """Thin wrapper for clean ONNX export of HiNet encoding."""

    def __init__(self, hinet: HiNet):
        super().__init__()
        self.hinet = hinet

    def forward(self, cover: torch.Tensor, secret: torch.Tensor) -> torch.Tensor:
        return self.hinet.encode(cover, secret)


class HiNetDecoderONNX(nn.Module):
    """Thin wrapper for clean ONNX export of deterministic HiNet decoding."""

    def __init__(self, hinet: HiNet):
        super().__init__()
        self.hinet = hinet

    def forward(self, stego: torch.Tensor) -> torch.Tensor:
        return self.hinet.decode(stego)


# ---------------------------------------------------------------------------
# Losses: Guide (MSE + L1) + Low-Freq LL Wavelet + Reveal (MSE + L1 + SSIM) + YCbCr Chroma
# ---------------------------------------------------------------------------


def _gaussian_window(window_size: int = 11, sigma: float = 1.5, channels: int = 3, device="cpu") -> torch.Tensor:
    coords = torch.arange(window_size, dtype=torch.float32, device=device) - window_size // 2
    g = torch.exp(-(coords ** 2) / (2 * sigma ** 2))
    g = g / g.sum()
    w2d = (g[:, None] @ g[None, :]).unsqueeze(0).unsqueeze(0)
    return w2d.expand(channels, 1, window_size, window_size).contiguous()


def differentiable_ssim(x: torch.Tensor, y: torch.Tensor, window_size: int = 11) -> torch.Tensor:
    x, y = x.float(), y.float()
    ch = x.size(1)
    win = _gaussian_window(window_size, 1.5, ch, x.device)
    pad = window_size // 2
    mu_x = F.conv2d(x, win, padding=pad, groups=ch)
    mu_y = F.conv2d(y, win, padding=pad, groups=ch)
    mu_x2, mu_y2, mu_xy = mu_x * mu_x, mu_y * mu_y, mu_x * mu_y
    sig_x2 = F.conv2d(x * x, win, padding=pad, groups=ch) - mu_x2
    sig_y2 = F.conv2d(y * y, win, padding=pad, groups=ch) - mu_y2
    sig_xy = F.conv2d(x * y, win, padding=pad, groups=ch) - mu_xy
    c1, c2 = 0.01 ** 2, 0.03 ** 2
    ssim_map = ((2 * mu_xy + c1) * (2 * sig_xy + c2)) / ((mu_x2 + mu_y2 + c1) * (sig_x2 + sig_y2 + c2))
    return ssim_map.mean()


def rgb_to_cbcr(rgb: torch.Tensor) -> torch.Tensor:
    """Extracts BT.601 Cb and Cr chroma channels from RGB tensor in [0, 1]."""
    r, g, b = rgb[:, 0:1], rgb[:, 1:2], rgb[:, 2:3]
    cb = -0.168736 * r - 0.331264 * g + 0.500000 * b + 0.5
    cr = 0.500000 * r - 0.418688 * g - 0.081312 * b + 0.5
    return torch.cat((cb, cr), dim=1)


class HiNetLoss(nn.Module):
    """Combined HiNet loss for high-PSNR imperceptibility and vivid secret recovery."""

    def __init__(
        self,
        lambda_cover: float = 4.0,
        lambda_low_freq: float = 2.0,
        lambda_secret: float = 1.0,
        lambda_chroma: float = 0.25,
        ssim_weight: float = 0.1,
        l1_weight: float = 0.1,
    ):
        super().__init__()
        self.lambda_cover = lambda_cover
        self.lambda_low_freq = lambda_low_freq
        self.lambda_secret = lambda_secret
        self.lambda_chroma = lambda_chroma
        self.ssim_weight = ssim_weight
        self.l1_weight = l1_weight

    def forward(
        self,
        cover: torch.Tensor,
        stego: torch.Tensor,
        secret: torch.Tensor,
        revealed: torch.Tensor,
        cover_dwt: torch.Tensor,
        stego_dwt: torch.Tensor,
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        # Always compute losses in FP32 for exact numerical stability under AMP
        cover, stego = cover.float(), stego.float()
        secret, revealed = secret.float(), revealed.float()
        cover_dwt, stego_dwt = cover_dwt.float(), stego_dwt.float()

        c_mse = F.mse_loss(stego, cover)
        s_mse = F.mse_loss(revealed, secret)

        c_l1 = F.l1_loss(stego, cover)
        s_l1 = F.l1_loss(revealed, secret)

        # Low-frequency LL wavelet subband (first 3 channels of 12-ch Haar DWT)
        ll_mse = F.mse_loss(stego_dwt[:, :3], cover_dwt[:, :3])

        # Differentiable SSIM on secret (and cover) for structural sharpness
        s_ssim_loss = 1.0 - differentiable_ssim(revealed, secret)
        c_ssim_loss = 1.0 - differentiable_ssim(stego, cover)

        # YCbCr chroma preservation stops green-channel overload & preserves vivid colors
        chroma_loss = F.l1_loss(rgb_to_cbcr(stego), rgb_to_cbcr(cover)) + F.l1_loss(
            rgb_to_cbcr(revealed), rgb_to_cbcr(secret)
        )

        loss_cover = c_mse + self.l1_weight * c_l1 + self.ssim_weight * c_ssim_loss
        loss_secret = s_mse + self.l1_weight * s_l1 + self.ssim_weight * s_ssim_loss

        total = (
            self.lambda_cover * loss_cover
            + self.lambda_low_freq * ll_mse
            + self.lambda_secret * loss_secret
            + self.lambda_chroma * chroma_loss
        )

        metrics = {
            "total": total,
            "c_mse": c_mse,
            "s_mse": s_mse,
            "ll_mse": ll_mse,
            "chroma": chroma_loss,
        }
        return total, metrics
