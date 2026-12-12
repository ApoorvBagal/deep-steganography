"""Export trained HiNet or HiNetJPEG checkpoint (.pt) to dynamic-resolution ONNX models.

Usage:
    # Lossless PNG model:
    python scripts/export_onnx.py --checkpoint checkpoints/hinet_stego_finetuned.pt --arch lossless

    # WhatsApp / JPEG-proof model:
    python scripts/export_onnx.py --checkpoint checkpoints/hinet_jpeg_best.pt --arch jpeg
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from diff_jpeg import HiNetJPEG, HiNetJPEGDecoderONNX, HiNetJPEGEncoderONNX  # noqa: E402
from hinet import HiNet, HiNetDecoderONNX, HiNetEncoderONNX  # noqa: E402


def export_onnx(
    checkpoint: Path,
    out_dir: Path,
    arch: str = "lossless",
    num_blocks: int = 8,
    growth_channels: int = 24,
    denoiser_channels: int = 48,
    clamp: float = 2.0,
) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    state_dict = torch.load(checkpoint, map_location="cpu", weights_only=True)

    if arch == "jpeg":
        model = HiNetJPEG(
            num_blocks=num_blocks,
            growth_channels=growth_channels,
            clamp=clamp,
            use_checkpoint=False,
            denoiser_channels=denoiser_channels,
        )
        model.load_state_dict(state_dict)
        model.eval()
        enc_wrapper = HiNetJPEGEncoderONNX(model).eval()
        dec_wrapper = HiNetJPEGDecoderONNX(model).eval()
        enc_path = out_dir / "hinet_jpeg_encoder.onnx"
        dec_path = out_dir / "hinet_jpeg_decoder.onnx"
    else:
        model = HiNet(
            num_blocks=num_blocks,
            growth_channels=growth_channels,
            clamp=clamp,
            use_checkpoint=False,
        )
        model.load_state_dict(state_dict)
        model.eval()
        enc_wrapper = HiNetEncoderONNX(model).eval()
        dec_wrapper = HiNetDecoderONNX(model).eval()
        enc_path = out_dir / "hinet_encoder.onnx"
        dec_path = out_dir / "hinet_decoder.onnx"

    dummy_c = torch.rand(1, 3, 224, 224)
    dummy_s = torch.rand(1, 3, 224, 224)

    torch.onnx.export(
        enc_wrapper,
        (dummy_c, dummy_s),
        str(enc_path),
        input_names=["cover", "secret"],
        output_names=["stego"],
        dynamic_axes={
            "cover": {2: "height", 3: "width"},
            "secret": {2: "height", 3: "width"},
            "stego": {2: "height", 3: "width"},
        },
        opset_version=17,
        dynamo=False,
    )
    torch.onnx.export(
        dec_wrapper,
        (dummy_c,),
        str(dec_path),
        input_names=["stego"],
        output_names=["revealed"],
        dynamic_axes={
            "stego": {2: "height", 3: "width"},
            "revealed": {2: "height", 3: "width"},
        },
        opset_version=17,
        dynamo=False,
    )

    print(f"Exported dynamic-resolution encoder -> {enc_path} ({enc_path.stat().st_size / 1e6:.2f} MB)")
    print(f"Exported dynamic-resolution decoder -> {dec_path} ({dec_path.stat().st_size / 1e6:.2f} MB)")


def main() -> None:
    parser = argparse.ArgumentParser(description="Export HiNet / HiNetJPEG .pt checkpoint to dynamic ONNX.")
    parser.add_argument("--checkpoint", type=Path, required=True, help="Path to .pt checkpoint")
    parser.add_argument("--arch", choices=["lossless", "jpeg"], default="lossless")
    parser.add_argument("--out-dir", type=Path, default=ROOT / "web" / "models", help="Output directory")
    parser.add_argument("--num-blocks", type=int, default=8)
    parser.add_argument("--growth-channels", type=int, default=24)
    parser.add_argument("--denoiser-channels", type=int, default=48)
    args = parser.parse_args()
    export_onnx(
        args.checkpoint,
        args.out_dir,
        arch=args.arch,
        num_blocks=args.num_blocks,
        growth_channels=args.growth_channels,
        denoiser_channels=args.denoiser_channels,
    )


if __name__ == "__main__":
    main()
