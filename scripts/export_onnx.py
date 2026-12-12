"""Export trained HiNet checkpoint (.pt) to dynamic-resolution ONNX models for WebGPU / WASM.

Usage:
    python scripts/export_onnx.py --checkpoint path/to/hinet_stego_finetuned.pt --out-dir web/models

Supports any even (H, W) resolution at inference time (224x224, 512x512, 768x512, etc.).
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from hinet import HiNet, HiNetDecoderONNX, HiNetEncoderONNX  # noqa: E402


def export_onnx(
    checkpoint: Path,
    out_dir: Path,
    num_blocks: int = 8,
    growth_channels: int = 24,
    clamp: float = 2.0,
) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)

    model = HiNet(
        num_blocks=num_blocks,
        growth_channels=growth_channels,
        clamp=clamp,
        use_checkpoint=False,
    )
    state_dict = torch.load(checkpoint, map_location="cpu", weights_only=True)
    model.load_state_dict(state_dict)
    model.eval()

    dummy_c = torch.rand(1, 3, 224, 224)
    dummy_s = torch.rand(1, 3, 224, 224)

    enc_path = out_dir / "hinet_encoder.onnx"
    dec_path = out_dir / "hinet_decoder.onnx"

    torch.onnx.export(
        HiNetEncoderONNX(model),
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
        HiNetDecoderONNX(model),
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
    parser = argparse.ArgumentParser(description="Export HiNet .pt checkpoint to dynamic-resolution ONNX.")
    parser.add_argument("--checkpoint", type=Path, required=True, help="Path to hinet_stego_finetuned.pt")
    parser.add_argument("--out-dir", type=Path, default=ROOT / "web" / "models", help="Output directory")
    parser.add_argument("--num-blocks", type=int, default=8)
    parser.add_argument("--growth-channels", type=int, default=24)
    args = parser.parse_args()
    export_onnx(args.checkpoint, args.out_dir, args.num_blocks, args.growth_channels)


if __name__ == "__main__":
    main()
