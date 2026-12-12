# Deep Steganography (PyTorch → Client-Side WebGPU / ONNX)

End-to-end **image-in-image Deep Steganography** in PyTorch — hides a full 24-bit RGB secret image inside another RGB cover image (**24 bpp** capacity) with real **8-bit lossless PNG** round-trip survival.

---

## Current Status

- **SOTA HiNet (DWT + INN + STE) — Phase 1 Complete & Benchmarked:** `src/hinet.py`, `notebooks/hinet_steganography_pytorch.ipynb`, `tests/test_hinet.py`
  - **Model size (8 `InvBlock`s, `gc=24`):** `1,277,856` trainable parameters (~5.11 MB FP32 / ~2.55 MB FP16)
  - **Saved checkpoint (Colab / Drive):** `/content/drive/MyDrive/Deep_Steganography_main/hinet_pytorch/hinet_stego_finetuned.pt`
  - **Observed benchmark (121 untouched test pairs, 24.0 bpp, real 8-bit lossless PNG round-trip):**
    - Cover → Stego: **40.38 dB PSNR / 0.9722 SSIM** (visually indistinguishable, zero color tint on flat skies)
    - Secret → Revealed (Float Tensor): **38.10 dB PSNR / 0.9809 SSIM**
    - Secret → Revealed (Real 8-bit PNG): **36.62 dB PSNR / 0.9730 SSIM** (full vivid color, zero cover bleed-through)
  - **Key upgrades:** Exact Haar DWT/IWT frequency hiding, bounded invertible affine coupling blocks (`InvBlock` with zero-init `DenseBlock`), Straight-Through 8-bit PNG quantization (`STE`), low-frequency `LL` wavelet loss + YCbCr chroma + SSIM loss, synthetic gradient/pattern edge-case training mix, and one-click ONNX export cell.
- **Baseline CNN notebook:** `notebooks/deep_steganography_pytorch.ipynb` (`956,262` params, ~28.5+ dB cover / ~21+ dB revealed from 8-bit PNG)

---

## Architecture (`DeepSteganographyNet`)

Upgraded from Baluja's NeurIPS 2017 **Prep → Hide → Reveal** network:
1. **`PrepNet`:** Three parallel odd-kernel multi-scale branches (`3×3`, `5×5`, `7×7`), concatenated and fused.
2. **`HideNet` (Residual):** Concatenates `[cover, prep_features]` and predicts a bounded perturbation `delta = tanh(...) * 0.25`, outputting `stego = clamp(cover + delta, 0, 1)`.
3. **`RevealNet`:** Multi-scale decoder (`3×3`, `5×5`, `7×7`, depth 4) reconstructing the hidden RGB image from the 8-bit PNG stego image.
4. **Loss:** `MSE + 0.15 × (1 - SSIM)` weighted as `L_cover + 0.75 × L_secret`.

### Key Fixes Over the Original TF 1.x Notebook
- Connected all 3 multi-scale conv branches (the original repo accidentally dropped 2 of the 3 branches).
- Replaced deprecated `tf.compat.v1` / `Session` with clean PyTorch FP32 (`USE_AMP = False` avoids `GradScaler` skipped steps on this 956k-param model).
- Fixed broken ImageNet-normalized `uint8` casting that caused bogus 13.2 dB PSNR and accidental `8.0` bpp.
- Proper 85/15 leak-free split, parallel RAM image caching (`ThreadPoolExecutor`), and real lossless `.png` round-trip evaluation (instead of lossy `.jpg`).

---

## Next-Session Roadmap

### Phase 1: Quality & Color Upgrade — **Implemented (HiNet SOTA)**
1. **Haar DWT / IWT + Invertible Coupling Blocks (`HiNet`):** Implemented in `src/hinet.py` and `notebooks/hinet_steganography_pytorch.ipynb` (exact `< 1e-6` wavelet inverse and `< 4e-6` block bijection verified in `tests/test_hinet.py`).
2. **Straight-Through 8-Bit Quantization (`STE`):** Exact differentiable `round(x * 255) / 255` replaces Gaussian noise for vivid colors and sharp 8-bit PNG recovery.
3. **Low-Frequency Wavelet (`LL`) + `L1` + YCbCr Chroma + SSIM Loss:** Eliminates color tint on smooth skies/walls and prevents green-channel overload.
4. **Synthetic Edge-Case Data Mix:** On-the-fly smooth gradients (covers) and high-contrast geometric patterns (secrets) built into `StegoPairDataset`; ready to scale to DIV2K / COCO by pointing `DATA_DIR` to a larger folder.

### Phase 2: Zero-Compute Browser Web App (ONNX Runtime Web + WebGPU) — **Implemented**
Run encoding and decoding **100% locally inside the user's browser** — \$0 backend cost, free static hosting, and complete privacy (images never leave the device).

1. **Export ONNX Models (Colab Section 10):**
   - `hinet_encoder.onnx`: inputs `cover [1, 3, 224, 224]`, `secret [1, 3, 224, 224]` (float32 in `[0, 1]`) → output `stego [1, 3, 224, 224]` (~5.1 MB)
   - `hinet_decoder.onnx`: input `stego [1, 3, 224, 224]` → output `revealed [1, 3, 224, 224]` (~5.1 MB)
2. **Static Frontend (`web/index.html`, `web/styles.css`, `web/app.js`):**
   - Auto-loads `./models/hinet_encoder.onnx` & `./models/hinet_decoder.onnx` via `onnxruntime-web` (`webgpu` → `wasm` fallback), or lets you pick local `.onnx` files directly from your computer.
   - **Hide Tab:** Drag-and-drop Cover + Secret → run encoder → live Cover → Stego PSNR + interactive `1×–25×` residual map → download lossless `hinet_stego.png` or 1-click **Test PNG Round-Trip →**.
   - **Reveal Tab:** Upload lossless `stego.png` (exact 1:1 8-bit pixel read, no resampling) → reveal & download `hinet_revealed.png`.
3. **Run Locally or Deploy Free:**
   - Copy `hinet_encoder.onnx` & `hinet_decoder.onnx` into `web/models/`.
   - Local test: `cd web && python -m http.server 8000` → open `http://localhost:8000`.
   - Deploy free: push `web/` to **GitHub Pages**, **Vercel**, or **Cloudflare Pages**.

---

## Project Structure

```text
deep-steganography/
├── src/
│   └── hinet.py                               # Reusable HiNet (Haar DWT/IWT, InvBlock, STE, HiNetLoss, ONNX wrappers)
├── notebooks/
│   ├── hinet_steganography_pytorch.ipynb      # SOTA HiNet Colab training, 8-bit PNG eval & ONNX export
│   └── deep_steganography_pytorch.ipynb       # Baseline Baluja CNN training & eval
├── web/
│   ├── index.html                             # Client-side WebGPU / WASM browser app UI
│   ├── styles.css                             # Dark-mode responsive styling
│   ├── app.js                                 # ONNX Runtime Web inference, PSNR, residual & PNG round-trip
│   └── models/                                # Drop hinet_encoder.onnx & hinet_decoder.onnx here
├── tests/
│   └── test_hinet.py                          # Verification suite (DWT exactness, bijection, STE, smoke test)
├── requirements.txt
└── README.md                                  # Architecture & roadmap
```

## Quick Start (Training & Verification)

```bash
pip install -r requirements.txt
python tests/test_hinet.py
```
Open `notebooks/hinet_steganography_pytorch.ipynb` in Google Colab (T4/L4 GPU), set `DATA_DIR` to your image folder (Unsplash / DIV2K / COCO), and run all cells.
