"""Verification tests for HiNet (DWT/IWT exactness, bijectivity, STE gradients, training smoke test)."""

import ast
import json
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from hinet import (  # noqa: E402
    HaarDWT,
    HaarIWT,
    HiNet,
    HiNetDecoderONNX,
    HiNetEncoderONNX,
    HiNetLoss,
    InvBlock,
    ste_quantize_8bit,
)


def test_dwt_iwt_exact_inverse():
    dwt, iwt = HaarDWT(), HaarIWT()
    for size in (64, 224, 256):
        x = torch.rand(2, 3, size, size)
        y = dwt(x)
        assert y.shape == (2, 12, size // 2, size // 2), f"Unexpected DWT shape: {y.shape}"
        x_rec = iwt(y)
        err = (x - x_rec).abs().max().item()
        assert err < 1e-6, f"DWT/IWT inverse error too large ({err}) for size {size}"
    print("[PASS] HaarDWT / HaarIWT exact inverse (< 1e-6)")


def test_invblock_exact_bijection():
    torch.manual_seed(0)
    block = InvBlock(channels=12, growth_channels=16, clamp=2.0)
    # Perturb conv5 away from zero to test non-trivial affine coupling
    for m in (block.phi, block.rho, block.eta):
        torch.nn.init.normal_(m.conv5.weight, std=0.05)
        torch.nn.init.normal_(m.conv5.bias, std=0.05)

    x1 = torch.randn(2, 12, 32, 32)
    x2 = torch.randn(2, 12, 32, 32)
    y1, y2 = block(x1, x2, rev=False)
    x1_rec, x2_rec = block(y1, y2, rev=True)

    err1 = (x1 - x1_rec).abs().max().item()
    err2 = (x2 - x2_rec).abs().max().item()
    assert err1 < 1e-5 and err2 < 1e-5, f"InvBlock inverse error too large: {err1}, {err2}"
    print(f"[PASS] InvBlock exact bijection (max err: {max(err1, err2):.2e})")


def test_zero_init_identity():
    model = HiNet(num_blocks=4, growth_channels=16)
    cover = torch.rand(2, 3, 64, 64)
    secret = torch.rand(2, 3, 64, 64)
    stego = model.encode(cover, secret)
    err = (stego - cover).abs().max().item()
    assert err < 1e-6, f"Zero-init HiNet should start as identity on cover, got max err {err}"
    print(f"[PASS] Zero-init identity property (max err: {err:.2e})")


def test_ste_quantize_8bit_and_grad():
    x = torch.linspace(-0.1, 1.1, 100, requires_grad=True)
    q = ste_quantize_8bit(x)
    # Check values are exact 8-bit multiples in [0, 1]
    assert q.min().item() >= 0.0 and q.max().item() <= 1.0
    scaled = q * 255.0
    assert (scaled - scaled.round()).abs().max().item() < 1e-5

    # Check gradient flows cleanly for in-range values
    q.sum().backward()
    assert x.grad is not None
    in_range = (x > 0.0) & (x < 1.0)
    assert torch.allclose(x.grad[in_range], torch.ones_like(x.grad[in_range]))
    print("[PASS] STE 8-bit quantization exact values & straight-through gradients")


def test_training_smoke_and_wrappers():
    torch.manual_seed(42)
    model = HiNet(num_blocks=4, growth_channels=16, use_ste=True)
    criterion = HiNetLoss()
    opt = torch.optim.AdamW(model.parameters(), lr=5e-4)

    cover = torch.rand(2, 3, 64, 64)
    secret = torch.rand(2, 3, 64, 64)

    losses = []
    model.train()
    for _ in range(3):
        opt.zero_grad(set_to_none=True)
        stego, revealed, cover_dwt, stego_dwt = model(cover, secret)
        loss, metrics = criterion(cover, stego, secret, revealed, cover_dwt, stego_dwt)
        assert torch.isfinite(loss), f"Non-finite loss: {loss}"
        loss.backward()
        grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        assert torch.isfinite(grad_norm) and grad_norm > 0, f"Invalid grad norm: {grad_norm}"
        opt.step()
        losses.append(loss.item())

    # Check ONNX wrapper shapes
    model.eval()
    with torch.no_grad():
        enc = HiNetEncoderONNX(model)
        dec = HiNetDecoderONNX(model)
        s_out = enc(cover[:1], secret[:1])
        r_out = dec(s_out)
        assert s_out.shape == (1, 3, 64, 64) and r_out.shape == (1, 3, 64, 64)

    # Report default 12-block param count
    full_model = HiNet(num_blocks=12, growth_channels=32)
    n_params = sum(p.numel() for p in full_model.parameters() if p.requires_grad)
    print(f"[PASS] Training smoke test (losses: {[round(x, 4) for x in losses]}) & ONNX wrappers")
    print(f"[INFO] Default HiNet (12 blocks, gc=32): {n_params:,} params (~{n_params * 4 / 1e6:.2f} MB FP32)")


def test_notebook_syntax():
    nb_path = ROOT / "notebooks" / "hinet_steganography_pytorch.ipynb"
    nb = json.loads(nb_path.read_text(encoding="utf-8"))
    code_cells = [c for c in nb["cells"] if c["cell_type"] == "code"]
    assert len(code_cells) >= 10
    for idx, cell in enumerate(code_cells):
        src = "".join(cell["source"])
        cleaned = "\n".join(line for line in src.splitlines() if not line.lstrip().startswith("!"))
        ast.parse(cleaned)
    print(f"[PASS] Notebook JSON & Python syntax valid ({len(code_cells)} code cells)")


if __name__ == "__main__":
    test_dwt_iwt_exact_inverse()
    test_invblock_exact_bijection()
    test_zero_init_identity()
    test_ste_quantize_8bit_and_grad()
    test_training_smoke_and_wrappers()
    test_notebook_syntax()
    print("\nALL HINET VERIFICATION TESTS PASSED!")
