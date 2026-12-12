"""Verification suite for upgraded WhatsApp-proof HiNetJPEG v2."""

import ast
import io
import json
import math
import sys
import tempfile
from pathlib import Path

import numpy as np
import onnx
import torch
from PIL import Image

try:
    import onnxruntime as ort
except ImportError:
    ort = None

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from diff_jpeg import (  # noqa: E402
    DiffJPEG,
    HiNetJPEG,
    HiNetJPEGDecoderONNX,
    HiNetJPEGEncoderONNX,
    HiNetJPEGLoss,
)


def test_vectorized_diff_jpeg_and_grads():
    torch.manual_seed(0)
    dj = DiffJPEG().train()
    x = torch.nn.functional.avg_pool2d(torch.rand(2, 3, 224, 224), 5, stride=1, padding=2)
    x = x.detach().requires_grad_(True)

    q_vec = torch.tensor([75.0, 60.0])
    y_diff = dj(x, qualities=q_vec, q_jitter=0.0)
    assert y_diff.shape == x.shape
    y_diff.sum().backward()
    assert x.grad is not None and x.grad.abs().sum().item() > 0

    # Compare sample 0 (Q=75) against real PIL JPEG Q=75 4:2:0
    arr = (x.detach()[0].permute(1, 2, 0).numpy() * 255.0).round().astype(np.uint8)
    buf = io.BytesIO()
    Image.fromarray(arr).save(buf, format="JPEG", quality=75, subsampling="4:2:0")
    buf.seek(0)
    pil_rec = np.asarray(Image.open(buf).convert("RGB"), dtype=np.float32) / 255.0
    diff_rec = y_diff.detach()[0].permute(1, 2, 0).numpy()
    mse = float(np.mean((pil_rec - diff_rec) ** 2))
    psnr = 10.0 * math.log10(1.0 / max(mse, 1e-10))
    assert psnr > 35.0, f"DiffJPEG diverges from PIL (PSNR={psnr:.2f} dB)"
    print(f"[PASS] Vectorized DiffJPEG vs PIL Q=75: {psnr:.2f} dB PSNR + non-zero STE grads")


def test_warm_start_forward_real_and_z_loss():
    model = HiNetJPEG(num_blocks=8, growth_channels=24, denoiser_channels=48)
    ckpt = ROOT / "checkpoints" / "hinet_stego_finetuned.pt"
    if ckpt.exists():
        model.load_lossless_hinet(torch.load(ckpt, map_location="cpu", weights_only=True))
        print(f"[PASS] Warm-start loaded cleanly from {ckpt.name}")

    small = HiNetJPEG(num_blocks=2, growth_channels=8, denoiser_channels=16, use_checkpoint=False)
    crit = HiNetJPEGLoss()
    opt = torch.optim.AdamW(small.parameters(), lr=2e-4)
    c, s = torch.rand(2, 3, 64, 64), torch.rand(2, 3, 64, 64)
    small.train()
    for step in range(2):
        opt.zero_grad(set_to_none=True)
        st, rev, cd, sd, zd = small(c, s, qualities=[70, None], use_real_pil_forward=True, q_jitter=0.10)
        loss, _, _, _ = crit(c, st, s, rev, cd, sd, zd)
        assert torch.isfinite(loss)
        loss.backward()
        if step == 1:
            assert small.pre_reveal.tail.weight.grad is not None
            assert small.pre_reveal.tail.weight.grad.abs().sum().item() > 0
        opt.step()

    # Verify q_jitter > 0 actually varies the forward PIL JPEG pass via shared qtables
    torch.manual_seed(11)
    _, rev_a, _, _, _ = small(c, s, qualities=[65, 65], use_real_pil_forward=True, q_jitter=0.25)
    torch.manual_seed(99)
    _, rev_b, _, _, _ = small(c, s, qualities=[65, 65], use_real_pil_forward=True, q_jitter=0.25)
    jitter_diff = (rev_a - rev_b).abs().max().item()
    assert jitter_diff > 0.0, "q_jitter had zero effect on real PIL forward pass!"

    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(
        f"[PASS] Forward-Real PIL / Backward-DiffJPEG + real PIL Q-jitter (diff={jitter_diff:.4f}) "
        f"| 8-block v2 params: {n_params:,} (~{n_params*4/1e6:.2f} MB FP32)"
    )


def test_dynamic_onnx_export():
    torch.manual_seed(7)
    small = HiNetJPEG(num_blocks=2, growth_channels=8, denoiser_channels=16, use_checkpoint=False)
    small.pre_reveal.tail.weight.data.normal_(0, 0.05)
    small.eval()
    dc, ds = torch.rand(1, 3, 224, 224), torch.rand(1, 3, 224, 224)

    with tempfile.TemporaryDirectory() as td:
        tmp_dir = Path(td)
        ep, dp = tmp_dir / "test_jpeg_v2_enc.onnx", tmp_dir / "test_jpeg_v2_dec.onnx"

        torch.onnx.export(
            HiNetJPEGEncoderONNX(small).eval(), (dc, ds), str(ep),
            input_names=["cover", "secret"], output_names=["stego"],
            dynamic_axes={"cover": {2: "height", 3: "width"}, "secret": {2: "height", 3: "width"}, "stego": {2: "height", 3: "width"}},
            opset_version=17, dynamo=False,
        )
        torch.onnx.export(
            HiNetJPEGDecoderONNX(small).eval(), (dc,), str(dp),
            input_names=["stego"], output_names=["revealed"],
            dynamic_axes={"stego": {2: "height", 3: "width"}, "revealed": {2: "height", 3: "width"}},
            opset_version=17, dynamo=False,
        )
        onnx.checker.check_model(onnx.load(str(ep)))
        onnx.checker.check_model(onnx.load(str(dp)))

        if ort is not None:
            enc_sess = ort.InferenceSession(str(ep), providers=["CPUExecutionProvider"])
            dec_sess = ort.InferenceSession(str(dp), providers=["CPUExecutionProvider"])
            tc = np.random.rand(1, 3, 128, 192).astype(np.float32)
            ts = np.random.rand(1, 3, 128, 192).astype(np.float32)
            st_ort = enc_sess.run(None, {"cover": tc, "secret": ts})[0]
            rv_ort = dec_sess.run(None, {"stego": st_ort})[0]
            with torch.no_grad():
                st_pt = small.encode(torch.from_numpy(tc), torch.from_numpy(ts)).numpy()
                rv_pt = small.decode(torch.from_numpy(st_ort)).numpy()
            assert np.max(np.abs(st_pt - st_ort)) < 1e-4
            assert np.max(np.abs(rv_pt - rv_ort)) < 1e-4

    print("[PASS] HiNetJPEG v2 dynamic-resolution ONNX export & numerical parity verified")


def test_notebook_syntax():
    nb_path = ROOT / "notebooks" / "hinet_whatsapp_jpeg_pytorch.ipynb"
    nb = json.loads(nb_path.read_text(encoding="utf-8"))
    code_cells = [c for c in nb["cells"] if c["cell_type"] == "code"]
    assert len(code_cells) >= 10
    for cell in code_cells:
        src = "".join(cell["source"])
        cleaned = "\n".join(line for line in src.splitlines() if not line.lstrip().startswith("!"))
        ast.parse(cleaned)
    print(f"[PASS] Notebook v2 JSON & Python syntax valid ({len(code_cells)} code cells)")


if __name__ == "__main__":
    test_vectorized_diff_jpeg_and_grads()
    test_warm_start_forward_real_and_z_loss()
    test_dynamic_onnx_export()
    test_notebook_syntax()
    print("\nALL WHATSAPP-PROOF HINET V2 TESTS PASSED!")
