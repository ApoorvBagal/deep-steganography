"""Upgraded Differentiable JPEG (DiffJPEG) + Dilated PreRevealDenoiser + HiNetJPEG.

Key engineering features:
  - Vectorized per-sample DiffJPEG (4:2:0 subsampling + 8x8 DCT + Annex K tables + +/-10% Q-jitter)
  - MBRS/PRIS Forward-Real PIL / Backward-DiffJPEG STE (eliminates sim-to-real libjpeg gap)
  - Dilated PreRevealDenoiser (48 ch, dilation 1-2-2-1 -> 17x17+ RF spanning 16x16 chroma macroblocks)
  - Returns z_dwt for explicit latent L2 regularization (prevents reverse-pass noise blowup under JPEG)
  - Cached SSIM Gaussian window in HiNetJPEGLoss
"""

from __future__ import annotations

import io
import math

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image

from hinet import HiNet, rgb_to_cbcr, ste_quantize_8bit

_LUMA_Q_TABLE = [
    [16, 11, 10, 16, 24, 40, 51, 61],
    [12, 12, 14, 19, 26, 58, 60, 55],
    [14, 13, 16, 24, 40, 57, 69, 56],
    [14, 17, 22, 29, 51, 87, 80, 62],
    [18, 22, 37, 56, 68, 109, 103, 77],
    [24, 35, 55, 64, 81, 104, 113, 92],
    [49, 64, 78, 87, 103, 121, 120, 101],
    [72, 92, 95, 98, 112, 100, 103, 99],
]

_CHROMA_Q_TABLE = [
    [17, 18, 24, 47, 99, 99, 99, 99],
    [18, 21, 26, 66, 99, 99, 99, 99],
    [24, 26, 56, 99, 99, 99, 99, 99],
    [47, 66, 99, 99, 99, 99, 99, 99],
    [99, 99, 99, 99, 99, 99, 99, 99],
    [99, 99, 99, 99, 99, 99, 99, 99],
    [99, 99, 99, 99, 99, 99, 99, 99],
    [99, 99, 99, 99, 99, 99, 99, 99],
]


def _make_dct_matrix(n: int = 8) -> torch.Tensor:
    mat = torch.zeros(n, n, dtype=torch.float32)
    for k in range(n):
        alpha = math.sqrt(1.0 / n) if k == 0 else math.sqrt(2.0 / n)
        for i in range(n):
            mat[k, i] = alpha * math.cos(math.pi * (2 * i + 1) * k / (2 * n))
    return mat


def _ste_round(x: torch.Tensor) -> torch.Tensor:
    return x + (torch.round(x) - x).detach()


def real_pil_jpeg_batch(
    stego_t: torch.Tensor,
    qualities: list[int | None],
    q_tables: tuple[torch.Tensor, torch.Tensor] | None = None,
) -> torch.Tensor:
    """Applies REAL libjpeg (PIL) per sample (None -> lossless 8-bit PNG quantization).

    When `q_tables=(q_luma, q_chroma)` of shape `(B, 1, 1, 8, 8)` are supplied, passes the
    exact per-sample (potentially jittered) 64-entry tables directly to `libjpeg` via `qtables=`,
    so forward `PIL` and backward `DiffJPEG` share identical quantization tables.
    """
    arrs = (stego_t.detach().cpu().clamp(0.0, 1.0).permute(0, 2, 3, 1).numpy() * 255.0).round().astype(np.uint8)
    ql_cpu = q_tables[0].detach().cpu().round().to(torch.int32) if q_tables is not None else None
    qc_cpu = q_tables[1].detach().cpu().round().to(torch.int32) if q_tables is not None else None

    out = []
    for i, (arr, q) in enumerate(zip(arrs, qualities)):
        if q is None:
            rec = arr
        else:
            buf = io.BytesIO()
            if ql_cpu is not None and qc_cpu is not None:
                ql_list = ql_cpu[i].reshape(-1).tolist()
                qc_list = qc_cpu[i].reshape(-1).tolist()
                Image.fromarray(arr).save(buf, format="JPEG", subsampling="4:2:0", qtables=[ql_list, qc_list])
            else:
                Image.fromarray(arr).save(buf, format="JPEG", quality=int(q), subsampling="4:2:0")
            buf.seek(0)
            rec = np.array(Image.open(buf).convert("RGB"), dtype=np.uint8, copy=True)
        out.append(torch.from_numpy(rec).permute(2, 0, 1).float() / 255.0)
    return torch.stack(out, dim=0).to(stego_t.device)


class DiffJPEG(nn.Module):
    """Vectorized per-sample Differentiable JPEG (4:2:0 + 8x8 DCT + STE + optional Q-table jitter)."""

    def __init__(self):
        super().__init__()
        self.register_buffer("dct_mat", _make_dct_matrix(8))
        self.register_buffer("luma_table", torch.tensor(_LUMA_Q_TABLE, dtype=torch.float32))
        self.register_buffer("chroma_table", torch.tensor(_CHROMA_Q_TABLE, dtype=torch.float32))

    def _quant_tables(self, base: torch.Tensor, qualities: torch.Tensor, jitter: float = 0.0) -> torch.Tensor:
        # qualities: (B,) float32 in [1, 100] -> returns integer-valued float32 (B, 1, 1, 8, 8) in [1, 255]
        q = qualities.clamp(1.0, 100.0).view(-1, 1, 1)
        scale = torch.where(q < 50.0, 5000.0 / q, 200.0 - 2.0 * q)
        qt = torch.clamp(torch.floor((base.unsqueeze(0) * scale + 50.0) / 100.0), 1.0, 255.0)
        if jitter > 0.0 and self.training:
            noise = 1.0 + (torch.rand_like(qt) * 2.0 - 1.0) * jitter
            qt = torch.clamp(torch.round(qt * noise), 1.0, 255.0)
        return qt.view(-1, 1, 1, 8, 8)

    def sample_quant_tables(
        self, qualities: float | torch.Tensor, jitter: float = 0.0, batch_size: int = 1
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if not isinstance(qualities, torch.Tensor):
            q_tensor = torch.full((batch_size,), float(qualities), device=self.luma_table.device, dtype=torch.float32)
        else:
            q_tensor = qualities.to(device=self.luma_table.device, dtype=torch.float32)
        q_luma = self._quant_tables(self.luma_table, q_tensor, jitter=jitter)
        q_chroma = self._quant_tables(self.chroma_table, q_tensor, jitter=jitter)
        return q_luma, q_chroma

    def _dct_quant_idct(self, ch: torch.Tensor, q_table: torch.Tensor) -> torch.Tensor:
        b, _, h, w = ch.shape
        blocks = (ch - 128.0).view(b, h // 8, 8, w // 8, 8).permute(0, 1, 3, 2, 4).contiguous()
        coeff = torch.matmul(torch.matmul(self.dct_mat, blocks), self.dct_mat.t())
        q_coeff = _ste_round(coeff / q_table) * q_table
        rec_blocks = torch.matmul(torch.matmul(self.dct_mat.t(), q_coeff), self.dct_mat)
        rec = rec_blocks.permute(0, 1, 3, 2, 4).contiguous().view(b, 1, h, w) + 128.0
        return torch.clamp(rec, 0.0, 255.0)

    def forward(
        self,
        rgb: torch.Tensor,
        qualities: float | torch.Tensor = 75.0,
        q_jitter: float = 0.0,
        q_tables: tuple[torch.Tensor, torch.Tensor] | None = None,
    ) -> torch.Tensor:
        x = torch.clamp(rgb.float(), 0.0, 1.0) * 255.0
        b, _, orig_h, orig_w = x.shape

        pad_h = (16 - orig_h % 16) % 16
        pad_w = (16 - orig_w % 16) % 16
        if pad_h or pad_w:
            x = F.pad(x, (0, pad_w, 0, pad_h), mode="reflect")

        r, g, b_ch = x[:, 0:1], x[:, 1:2], x[:, 2:3]
        y = 0.299 * r + 0.587 * g + 0.114 * b_ch
        cb = -0.168736 * r - 0.331264 * g + 0.5 * b_ch + 128.0
        cr = 0.5 * r - 0.418688 * g - 0.081312 * b_ch + 128.0

        cb_sub = F.avg_pool2d(cb, kernel_size=2, stride=2)
        cr_sub = F.avg_pool2d(cr, kernel_size=2, stride=2)

        if q_tables is not None:
            q_luma, q_chroma = q_tables
        else:
            q_luma, q_chroma = self.sample_quant_tables(qualities, jitter=q_jitter, batch_size=b)

        y_rec = self._dct_quant_idct(y, q_luma)
        cb_rec = self._dct_quant_idct(cb_sub, q_chroma)
        cr_rec = self._dct_quant_idct(cr_sub, q_chroma)

        cb_up = F.interpolate(cb_rec, size=y_rec.shape[-2:], mode="bilinear", align_corners=False) - 128.0
        cr_up = F.interpolate(cr_rec, size=y_rec.shape[-2:], mode="bilinear", align_corners=False) - 128.0

        r_out = y_rec + 1.402 * cr_up
        g_out = y_rec - 0.344136 * cb_up - 0.714136 * cr_up
        b_out = y_rec + 1.772 * cb_up

        out = torch.cat((r_out, g_out, b_out), dim=1) / 255.0
        if pad_h or pad_w:
            out = out[:, :, :orig_h, :orig_w]
        return ste_quantize_8bit(out)


class _DilatedResBlock(nn.Module):
    def __init__(self, channels: int, dilation: int = 1):
        super().__init__()
        self.conv1 = nn.Conv2d(channels, channels, 3, padding=dilation, dilation=dilation)
        self.conv2 = nn.Conv2d(channels, channels, 3, padding=dilation, dilation=dilation)
        self.act = nn.LeakyReLU(0.2, inplace=True)
        for m in (self.conv1, self.conv2):
            nn.init.kaiming_normal_(m.weight, a=0.2, mode="fan_in", nonlinearity="leaky_relu")
            nn.init.zeros_(m.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.conv2(self.act(self.conv1(x)))


class PreRevealDenoiser(nn.Module):
    """Dilated residual denoiser (RF >= 21x21, spans full 16x16 JPEG chroma macroblocks).

    Final layer is zero-initialized so warm-starting from lossless HiNet begins as identity.
    Avoids clamping during training so boundary gradients stay clean.
    """

    def __init__(self, channels: int = 48):
        super().__init__()
        self.head = nn.Conv2d(3, channels, 3, padding=1)
        self.act = nn.LeakyReLU(0.2, inplace=True)
        self.body = nn.Sequential(
            _DilatedResBlock(channels, dilation=1),  # +4 RF
            _DilatedResBlock(channels, dilation=2),  # +8 RF
            _DilatedResBlock(channels, dilation=2),  # +8 RF -> total RF = 23x23!
            _DilatedResBlock(channels, dilation=1),  # +4 RF -> 27x27
        )
        self.tail = nn.Conv2d(channels, 3, 1)

        nn.init.kaiming_normal_(self.head.weight, a=0.2, mode="fan_in", nonlinearity="leaky_relu")
        nn.init.zeros_(self.head.bias)
        nn.init.zeros_(self.tail.weight)
        nn.init.zeros_(self.tail.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        feat = self.body(self.act(self.head(x)))
        out = x + self.tail(feat)
        return out if self.training else torch.clamp(out, 0.0, 1.0)


class HiNetJPEG(nn.Module):
    """WhatsApp / JPEG-robust HiNet with Forward-Real PIL / Backward-DiffJPEG STE."""

    def __init__(
        self,
        num_blocks: int = 8,
        growth_channels: int = 24,
        clamp: float = 2.0,
        use_checkpoint: bool = True,
        checkpoint_every: int = 2,
        denoiser_channels: int = 48,
    ):
        super().__init__()
        self.hinet = HiNet(
            num_blocks=num_blocks,
            growth_channels=growth_channels,
            clamp=clamp,
            use_ste=False,
            z_noise_std=0.0,
            use_checkpoint=use_checkpoint,
            checkpoint_every=checkpoint_every,
        )
        self.pre_reveal = PreRevealDenoiser(channels=denoiser_channels)
        self.diff_jpeg = DiffJPEG()

    def load_lossless_hinet(self, state_dict: dict) -> None:
        self.hinet.load_state_dict(state_dict, strict=True)

    def encode(self, cover: torch.Tensor, secret: torch.Tensor) -> torch.Tensor:
        return self.hinet.encode(cover, secret)

    def decode(self, stego: torch.Tensor, clamp: bool = True) -> torch.Tensor:
        cleaned = self.pre_reveal(stego)
        return self.hinet.decode(cleaned, clamp=clamp)

    def forward(
        self,
        cover: torch.Tensor,
        secret: torch.Tensor,
        qualities: list[int | None] | None = None,
        use_real_pil_forward: bool = True,
        q_jitter: float = 0.10,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        stego_raw, cover_dwt, stego_dwt, z_dwt = self.hinet.encode_with_dwt(cover, secret)
        stego_8bit = ste_quantize_8bit(stego_raw)

        b = cover.size(0)
        if qualities is None:
            qualities = [75] * b

        # Per-sample mask: True where sample uses JPEG, False where sample uses lossless 8-bit PNG
        jpeg_mask = torch.tensor([q is not None for q in qualities], device=cover.device).view(b, 1, 1, 1)
        q_vals = torch.tensor([float(q) if q is not None else 95.0 for q in qualities], device=cover.device)

        # Sample per-image (potentially jittered) Q-tables ONCE and pass to BOTH DiffJPEG & real PIL libjpeg
        q_tables = self.diff_jpeg.sample_quant_tables(q_vals, jitter=q_jitter, batch_size=b)
        stego_sim = torch.where(jpeg_mask, self.diff_jpeg(stego_8bit, q_vals, q_tables=q_tables), stego_8bit)

        if use_real_pil_forward:
            # Forward = exact libjpeg (PIL) using the SAME jittered Q-tables; Backward = smooth DiffJPEG gradient
            stego_real = real_pil_jpeg_batch(stego_8bit, qualities, q_tables=q_tables)
            stego_ch = stego_sim + (stego_real - stego_sim).detach()
        else:
            stego_ch = stego_sim

        revealed = self.decode(stego_ch, clamp=not self.training)
        stego = stego_raw if self.training else torch.clamp(stego_raw, 0.0, 1.0)
        return stego, revealed, cover_dwt, stego_dwt, z_dwt


class HiNetJPEGLoss(nn.Module):
    """HiNet loss with cached SSIM Gaussian window + latent z_dwt L2 regularization."""

    def __init__(
        self,
        lambda_cover: float = 2.0,
        lambda_low_freq: float = 1.2,
        lambda_secret: float = 3.0,
        lambda_chroma: float = 0.35,
        lambda_z: float = 0.5,
        ssim_weight: float = 0.15,
        l1_weight: float = 0.15,
        window_size: int = 11,
    ):
        super().__init__()
        self.lambda_cover = lambda_cover
        self.lambda_low_freq = lambda_low_freq
        self.lambda_secret = lambda_secret
        self.lambda_chroma = lambda_chroma
        self.lambda_z = lambda_z
        self.ssim_weight = ssim_weight
        self.l1_weight = l1_weight
        self.pad = window_size // 2

        coords = torch.arange(window_size, dtype=torch.float32) - window_size // 2
        g = torch.exp(-(coords ** 2) / (2 * 1.5 ** 2))
        g = g / g.sum()
        win = (g[:, None] @ g[None, :]).unsqueeze(0).unsqueeze(0).expand(3, 1, window_size, window_size).contiguous()
        self.register_buffer("ssim_win", win)

    def _ssim(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        win = self.ssim_win
        mu_x = F.conv2d(x, win, padding=self.pad, groups=3)
        mu_y = F.conv2d(y, win, padding=self.pad, groups=3)
        mu_x2, mu_y2, mu_xy = mu_x * mu_x, mu_y * mu_y, mu_x * mu_y
        sig_x2 = (F.conv2d(x * x, win, padding=self.pad, groups=3) - mu_x2).clamp(min=0.0)
        sig_y2 = (F.conv2d(y * y, win, padding=self.pad, groups=3) - mu_y2).clamp(min=0.0)
        sig_xy = F.conv2d(x * y, win, padding=self.pad, groups=3) - mu_xy
        c1, c2 = 0.01 ** 2, 0.03 ** 2
        return (((2 * mu_xy + c1) * (2 * sig_xy + c2)) / ((mu_x2 + mu_y2 + c1) * (sig_x2 + sig_y2 + c2))).mean()

    def forward(
        self,
        cover: torch.Tensor,
        stego: torch.Tensor,
        secret: torch.Tensor,
        revealed: torch.Tensor,
        cover_dwt: torch.Tensor,
        stego_dwt: torch.Tensor,
        z_dwt: torch.Tensor | None = None,
    ):
        cover, stego = cover.float(), stego.float()
        secret, revealed = secret.float(), revealed.float()
        cover_dwt, stego_dwt = cover_dwt.float(), stego_dwt.float()

        c_mse, s_mse = F.mse_loss(stego, cover), F.mse_loss(revealed, secret)
        c_l1, s_l1 = F.l1_loss(stego, cover), F.l1_loss(revealed, secret)
        ll_mse = F.mse_loss(stego_dwt[:, :3], cover_dwt[:, :3])
        c_ssim = 1.0 - self._ssim(stego, cover)
        s_ssim = 1.0 - self._ssim(revealed, secret)
        chroma = F.l1_loss(rgb_to_cbcr(stego), rgb_to_cbcr(cover)) + F.l1_loss(
            rgb_to_cbcr(revealed), rgb_to_cbcr(secret)
        )
        z_loss = z_dwt.float().pow(2).mean() if z_dwt is not None else torch.zeros((), device=cover.device)

        total = (
            self.lambda_cover * (c_mse + self.l1_weight * c_l1 + self.ssim_weight * c_ssim)
            + self.lambda_low_freq * ll_mse
            + self.lambda_secret * (s_mse + self.l1_weight * s_l1 + self.ssim_weight * s_ssim)
            + self.lambda_chroma * chroma
            + self.lambda_z * z_loss
        )
        return total, c_mse, s_mse, ll_mse


class HiNetJPEGEncoderONNX(nn.Module):
    def __init__(self, model: HiNetJPEG):
        super().__init__()
        self.model = model

    def forward(self, cover: torch.Tensor, secret: torch.Tensor) -> torch.Tensor:
        return self.model.encode(cover, secret)


class HiNetJPEGDecoderONNX(nn.Module):
    def __init__(self, model: HiNetJPEG):
        super().__init__()
        self.model = model

    def forward(self, stego: torch.Tensor) -> torch.Tensor:
        return self.model.decode(stego)
