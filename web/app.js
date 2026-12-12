/**
 * HiNet Deep Steganography — 100% Client-Side ONNX Runtime Web (WebGPU / WASM)
 *
 * Dynamic-resolution model contract (any even H, W):
 *   hinet_encoder.onnx: cover [1, 3, H, W], secret [1, 3, H, W] -> stego [1, 3, H, W]
 *   hinet_decoder.onnx: stego [1, 3, H, W] -> revealed [1, 3, H, W]
 * All tensors are float32 in [0.0, 1.0], NCHW RGB.
 */

const DEFAULT_ENCODER_URL = "./models/hinet_encoder.onnx";
const DEFAULT_DECODER_URL = "./models/hinet_decoder.onnx";

if (window.ort) {
  ort.env.wasm.wasmPaths = "https://cdn.jsdelivr.net/npm/onnxruntime-web@1.20.1/dist/";
}

// Application state
const state = {
  encoderSession: null,
  decoderSession: null,
  activeBackend: "initializing",
  coverImgObj: null,
  secretImgObj: null,
  coverImageData: null,
  secretImageData: null,
  targetW: 512,
  targetH: 512,
  stegoOutImageData: null,
  stegoPngBlob: null,
  revealedPngBlob: null,
  stegoInImageData: null,
  hasRevealed: false,
  busy: false,
};

// DOM references
const el = {
  backendBadge: document.getElementById("backend-badge"),
  modelBadge: document.getElementById("model-badge"),
  loaderBanner: document.getElementById("model-loader-banner"),
  toggleLoaderBtn: document.getElementById("toggle-loader-btn"),
  encoderFileInput: document.getElementById("encoder-file-input"),
  decoderFileInput: document.getElementById("decoder-file-input"),
  encFileLabel: document.getElementById("enc-file-label"),
  decFileLabel: document.getElementById("dec-file-label"),

  tabs: document.querySelectorAll(".tab"),
  panelHide: document.getElementById("panel-hide"),
  panelReveal: document.getElementById("panel-reveal"),

  resolutionSelect: document.getElementById("resolution-select"),
  aspectSelect: document.getElementById("aspect-select"),
  targetDimsLabel: document.getElementById("target-dims-label"),

  coverDropzone: document.getElementById("cover-dropzone"),
  coverInput: document.getElementById("cover-input"),
  coverPreview: document.getElementById("cover-preview"),
  coverPlaceholder: document.getElementById("cover-placeholder"),

  secretDropzone: document.getElementById("secret-dropzone"),
  secretInput: document.getElementById("secret-input"),
  secretPreview: document.getElementById("secret-preview"),
  secretPlaceholder: document.getElementById("secret-placeholder"),

  encodeBtn: document.getElementById("encode-btn"),
  encodeStatus: document.getElementById("encode-status"),
  encodeResults: document.getElementById("encode-results"),
  metricPsnr: document.getElementById("metric-psnr"),
  metricEncTime: document.getElementById("metric-enc-time"),
  stegoCanvas: document.getElementById("stego-canvas"),
  residualCanvas: document.getElementById("residual-canvas"),
  residualGain: document.getElementById("residual-gain"),
  gainLabel: document.getElementById("gain-label"),
  downloadStegoBtn: document.getElementById("download-stego-btn"),
  sendToRevealBtn: document.getElementById("send-to-reveal-btn"),

  stegoDropzone: document.getElementById("stego-dropzone"),
  stegoInput: document.getElementById("stego-input"),
  stegoInDims: document.getElementById("stego-in-dims"),
  stegoInPreview: document.getElementById("stego-in-preview"),
  stegoInPlaceholder: document.getElementById("stego-in-placeholder"),
  decodeBtn: document.getElementById("decode-btn"),
  decodeStatus: document.getElementById("decode-status"),
  metricDecTime: document.getElementById("metric-dec-time"),
  revealedCanvas: document.getElementById("revealed-canvas"),
  revealedPlaceholder: document.getElementById("revealed-placeholder"),
  downloadRevealedBtn: document.getElementById("download-revealed-btn"),
};

// ---------------------------------------------------------------------------
// ONNX Runtime Session Helpers (WebGPU -> WASM fallback)
// ---------------------------------------------------------------------------

async function hasWebGPU() {
  if (!("gpu" in navigator)) return false;
  try {
    const adapter = await navigator.gpu.requestAdapter();
    return Boolean(adapter);
  } catch {
    return false;
  }
}

async function createSession(source) {
  const webgpuAvailable = await hasWebGPU();
  if (webgpuAvailable) {
    try {
      const session = await ort.InferenceSession.create(source, {
        executionProviders: ["webgpu"],
        graphOptimizationLevel: "all",
      });
      return { session, backend: "WebGPU" };
    } catch (err) {
      console.warn("WebGPU session creation failed, falling back to WASM:", err);
    }
  }

  const session = await ort.InferenceSession.create(source, {
    executionProviders: ["wasm"],
    graphOptimizationLevel: "all",
  });
  return { session, backend: "WASM (CPU)" };
}

function setBadge(node, text, kind) {
  node.textContent = text;
  node.className = `badge badge-${kind}`;
}

function updateModelBadges() {
  const hasEnc = Boolean(state.encoderSession);
  const hasDec = Boolean(state.decoderSession);

  if (hasEnc && hasDec) {
    setBadge(el.modelBadge, "Ready ✓ · 100% Private", "ok");
    el.loaderBanner.classList.add("hidden");
  } else if (hasEnc || hasDec) {
    const which = hasEnc ? "Hide ready" : "Reveal ready";
    setBadge(el.modelBadge, which, "warn");
  } else {
    setBadge(el.modelBadge, "Models not loaded", "warn");
    el.loaderBanner.classList.remove("hidden");
  }

  updateButtonStates();
}

async function tryAutoLoadModels() {
  if (!window.ort) {
    setBadge(el.backendBadge, "ONNX Runtime failed to load", "err");
    setBadge(el.modelBadge, "Check internet / CDN", "err");
    return;
  }

  const webgpuOk = await hasWebGPU();
  setBadge(el.backendBadge, `Backend: ${webgpuOk ? "WebGPU" : "WASM (CPU)"}`, webgpuOk ? "ok" : "neutral");

  let anyFailed = false;

  try {
    const res = await fetch(DEFAULT_ENCODER_URL);
    if (!res.ok) throw new Error(`HTTP ${res.status}`);
    const buf = new Uint8Array(await res.arrayBuffer());
    const { session, backend } = await createSession(buf);
    state.encoderSession = session;
    state.activeBackend = backend;
    setBadge(el.backendBadge, `Backend: ${backend}`, backend === "WebGPU" ? "ok" : "neutral");
    el.encFileLabel.textContent = "Encoder loaded ✓";
  } catch (err) {
    console.info("Default encoder not found at ./models/hinet_encoder.onnx:", err.message);
    anyFailed = true;
  }

  try {
    const res = await fetch(DEFAULT_DECODER_URL);
    if (!res.ok) throw new Error(`HTTP ${res.status}`);
    const buf = new Uint8Array(await res.arrayBuffer());
    const { session, backend } = await createSession(buf);
    state.decoderSession = session;
    state.activeBackend = backend;
    setBadge(el.backendBadge, `Backend: ${backend}`, backend === "WebGPU" ? "ok" : "neutral");
    el.decFileLabel.textContent = "Decoder loaded ✓";
  } catch (err) {
    console.info("Default decoder not found at ./models/hinet_decoder.onnx:", err.message);
    anyFailed = true;
  }

  if (anyFailed) {
    el.loaderBanner.classList.remove("hidden");
  }
  updateModelBadges();
}

async function loadLocalModel(file, role) {
  if (!file) return;
  const label = role === "encoder" ? el.encFileLabel : el.decFileLabel;
  label.textContent = `Loading ${file.name}…`;
  try {
    const buf = new Uint8Array(await file.arrayBuffer());
    const { session, backend } = await createSession(buf);
    if (role === "encoder") {
      state.encoderSession = session;
    } else {
      state.decoderSession = session;
    }
    state.activeBackend = backend;
    setBadge(el.backendBadge, `Backend: ${backend}`, backend === "WebGPU" ? "ok" : "neutral");
    label.textContent = `${file.name} ✓`;
    updateModelBadges();
  } catch (err) {
    console.error(`Failed to load ${role} ONNX model:`, err);
    label.textContent = `Failed — retry ${role}.onnx`;
    setBadge(el.modelBadge, `Error loading ${role}`, "err");
  }
}

// ---------------------------------------------------------------------------
// Dynamic Resolution & Image <-> Tensor Preprocessing (Even W x H RGB NCHW)
// ---------------------------------------------------------------------------

function toEven(n) {
  return Math.max(2, Math.floor(n / 2) * 2);
}

function computeTargetDims() {
  const maxDim = Number(el.resolutionSelect.value);
  const mode = el.aspectSelect.value;

  let refImg = null;
  if (mode === "secret") refImg = state.secretImgObj || state.coverImgObj;
  else if (mode === "cover") refImg = state.coverImgObj || state.secretImgObj;

  if (!refImg || mode === "square") {
    return { w: toEven(maxDim), h: toEven(maxDim) };
  }

  const nw = refImg.naturalWidth;
  const nh = refImg.naturalHeight;
  const scale = maxDim / Math.max(nw, nh);
  return {
    w: toEven(Math.round(nw * scale)),
    h: toEven(Math.round(nh * scale)),
  };
}

function loadFileToImage(fileOrBlob) {
  return new Promise((resolve, reject) => {
    const url = URL.createObjectURL(fileOrBlob);
    const img = new Image();
    img.onload = () => {
      URL.revokeObjectURL(url);
      resolve(img);
    };
    img.onerror = (err) => {
      URL.revokeObjectURL(url);
      reject(err);
    };
    img.src = url;
  });
}

/**
 * Draws an image onto a canvas of size (w, h).
 * - exact=true: 1:1 bit-exact copy with smoothing off (for lossless stego PNG reveal).
 * - contain=true: fits entire image inside (w, h) with white letterbox (no cropping for documents).
 * - contain=false: aspect-preserving cover-crop (fills entire frame cleanly).
 */
function drawImageToCanvas(img, canvas, w, h, { exact = false, contain = false } = {}) {
  canvas.width = w;
  canvas.height = h;
  const ctx = canvas.getContext("2d", { willReadFrequently: true });

  if (exact) {
    ctx.clearRect(0, 0, w, h);
    ctx.imageSmoothingEnabled = false;
    ctx.drawImage(img, 0, 0, w, h, 0, 0, w, h);
    return ctx.getImageData(0, 0, w, h);
  }

  const srcW = img.naturalWidth;
  const srcH = img.naturalHeight;
  ctx.imageSmoothingEnabled = true;
  ctx.imageSmoothingQuality = "high";

  if (contain) {
    ctx.fillStyle = "#ffffff";
    ctx.fillRect(0, 0, w, h);
    const scale = Math.min(w / srcW, h / srcH);
    const dw = srcW * scale;
    const dh = srcH * scale;
    const dx = (w - dw) / 2;
    const dy = (h - dh) / 2;
    ctx.drawImage(img, 0, 0, srcW, srcH, dx, dy, dw, dh);
  } else {
    const scale = Math.max(w / srcW, h / srcH);
    const sw = w / scale;
    const sh = h / scale;
    const sx = (srcW - sw) / 2;
    const sy = (srcH - sh) / 2;
    ctx.drawImage(img, sx, sy, sw, sh, 0, 0, w, h);
  }

  return ctx.getImageData(0, 0, w, h);
}

function refreshHidePreviews() {
  const { w, h } = computeTargetDims();
  state.targetW = w;
  state.targetH = h;
  el.targetDimsLabel.textContent = `${w} × ${h} px`;

  const mode = el.aspectSelect.value;

  if (state.coverImgObj) {
    state.coverImageData = drawImageToCanvas(state.coverImgObj, el.coverPreview, w, h, {
      contain: false,
    });
    el.coverPreview.classList.remove("hidden");
    el.coverPlaceholder.classList.add("hidden");
  }

  if (state.secretImgObj) {
    // In "cover" mode, contain secret so document edges are never chopped off
    state.secretImageData = drawImageToCanvas(state.secretImgObj, el.secretPreview, w, h, {
      contain: mode === "cover",
    });
    el.secretPreview.classList.remove("hidden");
    el.secretPlaceholder.classList.add("hidden");
  }

  updateButtonStates();
}

function imageDataToTensor(imageData) {
  const { data, width, height } = imageData;
  const hw = width * height;
  const floatData = new Float32Array(3 * hw);

  for (let i = 0; i < hw; i++) {
    const p = i * 4;
    floatData[i] = data[p] / 255.0;
    floatData[hw + i] = data[p + 1] / 255.0;
    floatData[2 * hw + i] = data[p + 2] / 255.0;
  }

  return new ort.Tensor("float32", floatData, [1, 3, height, width]);
}

function tensorToImageData(tensor) {
  const [, , height, width] = tensor.dims;
  const data = tensor.data;
  const hw = width * height;
  const rgba = new Uint8ClampedArray(hw * 4);

  for (let i = 0; i < hw; i++) {
    const p = i * 4;
    const r = Math.min(1.0, Math.max(0.0, data[i]));
    const g = Math.min(1.0, Math.max(0.0, data[hw + i]));
    const b = Math.min(1.0, Math.max(0.0, data[2 * hw + i]));
    rgba[p] = Math.round(r * 255.0);
    rgba[p + 1] = Math.round(g * 255.0);
    rgba[p + 2] = Math.round(b * 255.0);
    rgba[p + 3] = 255;
  }

  return new ImageData(rgba, width, height);
}

function computePsnr(imgA, imgB) {
  const a = imgA.data;
  const b = imgB.data;
  const hw = imgA.width * imgA.height;
  let mseSum = 0;

  for (let i = 0; i < hw; i++) {
    const p = i * 4;
    const dr = a[p] - b[p];
    const dg = a[p + 1] - b[p + 1];
    const db = a[p + 2] - b[p + 2];
    mseSum += dr * dr + dg * dg + db * db;
  }

  const mse = mseSum / (hw * 3);
  if (mse < 1e-10) return Infinity;
  return 10.0 * Math.log10((255.0 * 255.0) / mse);
}

function renderResidual(coverImg, stegoImg, gain, canvas) {
  const { width, height } = coverImg;
  canvas.width = width;
  canvas.height = height;
  const a = coverImg.data;
  const b = stegoImg.data;
  const hw = width * height;
  const out = new Uint8ClampedArray(hw * 4);

  for (let i = 0; i < hw; i++) {
    const p = i * 4;
    out[p] = Math.min(255, Math.abs(a[p] - b[p]) * gain);
    out[p + 1] = Math.min(255, Math.abs(a[p + 1] - b[p + 1]) * gain);
    out[p + 2] = Math.min(255, Math.abs(a[p + 2] - b[p + 2]) * gain);
    out[p + 3] = 255;
  }

  canvas.getContext("2d").putImageData(new ImageData(out, width, height), 0, 0);
}

function canvasToPngBlob(canvas) {
  return new Promise((resolve, reject) => {
    canvas.toBlob((blob) => {
      if (blob) resolve(blob);
      else reject(new Error("Canvas toBlob returned null"));
    }, "image/png");
  });
}

function triggerDownload(blobOrDataUrl, filename) {
  const isBlob = blobOrDataUrl instanceof Blob;
  const url = isBlob ? URL.createObjectURL(blobOrDataUrl) : blobOrDataUrl;
  const a = document.createElement("a");
  a.href = url;
  a.download = filename;
  a.rel = "noopener";
  a.style.display = "none";
  document.body.appendChild(a);
  a.click();
  document.body.removeChild(a);
  if (isBlob) {
    setTimeout(() => URL.revokeObjectURL(url), 30000);
  }
}

function downloadCanvasSync(canvas, cachedBlob, filename) {
  if (cachedBlob) {
    triggerDownload(cachedBlob, filename);
    return;
  }
  // Synchronous fallback (preserves user-click gesture on all browsers)
  const dataUrl = canvas.toDataURL("image/png");
  triggerDownload(dataUrl, filename);
}

// ---------------------------------------------------------------------------
// Inference Workflows: Hide (Encode) & Reveal (Decode)
// ---------------------------------------------------------------------------

function updateButtonStates() {
  el.encodeBtn.disabled = state.busy || !state.encoderSession || !state.coverImageData || !state.secretImageData;
  el.decodeBtn.disabled = state.busy || !state.decoderSession || !state.stegoInImageData;
  el.downloadRevealedBtn.disabled = !state.hasRevealed;

  if (!state.encoderSession) {
    el.encodeStatus.textContent = "Still loading — please wait a second…";
  } else if (!state.coverImageData || !state.secretImageData) {
    el.encodeStatus.textContent = "Pick both photos above to get started.";
  } else if (!state.busy) {
    el.encodeStatus.textContent = "Ready! Tap the button to hide your secret photo.";
  }

  if (!state.decoderSession) {
    el.decodeStatus.textContent = "Still loading — please wait a second…";
  } else if (!state.stegoInImageData) {
    el.decodeStatus.textContent = "Upload the PNG sent to you to see what's inside.";
  } else if (!state.busy) {
    el.decodeStatus.textContent = "Ready! Tap Reveal to uncover the hidden photo.";
  }
}

function formatModelError(err, role) {
  const msg = String(err?.message || err);
  if (msg.includes("Got invalid dimensions") || msg.includes("Expected: 224")) {
    return `Your ${role}.onnx was exported with fixed 224×224 shape. Re-export with scripts/export_onnx.py for dynamic HD resolution, or set Max Resolution to 224 px.`;
  }
  return `Error: ${msg}`;
}

async function runEncode() {
  if (!state.encoderSession || !state.coverImageData || !state.secretImageData) return;

  state.busy = true;
  updateButtonStates();
  el.encodeStatus.textContent = "Hiding your secret photo… (takes ~1–3 seconds)";

  try {
    const coverTensor = imageDataToTensor(state.coverImageData);
    const secretTensor = imageDataToTensor(state.secretImageData);

    const t0 = performance.now();
    const outputs = await state.encoderSession.run({
      cover: coverTensor,
      secret: secretTensor,
    });
    const elapsed = performance.now() - t0;

    const stegoTensor = outputs.stego || Object.values(outputs)[0];
    const stegoImageData = tensorToImageData(stegoTensor);
    state.stegoOutImageData = stegoImageData;

    el.stegoCanvas.width = stegoImageData.width;
    el.stegoCanvas.height = stegoImageData.height;
    el.stegoCanvas.getContext("2d").putImageData(stegoImageData, 0, 0);
    state.stegoPngBlob = await canvasToPngBlob(el.stegoCanvas);
    renderResidual(state.coverImageData, stegoImageData, Number(el.residualGain.value), el.residualCanvas);

    const psnr = computePsnr(state.coverImageData, stegoImageData);
    el.metricPsnr.textContent = `Cover → Stego PSNR: ${Number.isFinite(psnr) ? psnr.toFixed(2) + " dB" : "∞"}`;
    el.metricEncTime.textContent = `${stegoImageData.width}×${stegoImageData.height} · ${elapsed.toFixed(0)} ms (${state.activeBackend})`;

    el.encodeResults.classList.remove("hidden");
    el.encodeStatus.textContent = "Done! Download the PNG below — your secret is safely hidden inside.";
  } catch (err) {
    console.error("Encoding failed:", err);
    el.encodeStatus.textContent = formatModelError(err, "hinet_encoder");
  } finally {
    state.busy = false;
    updateButtonStates();
  }
}

async function runDecode() {
  if (!state.decoderSession || !state.stegoInImageData) return;

  state.busy = true;
  updateButtonStates();
  el.decodeStatus.textContent = "Uncovering the hidden photo…";

  try {
    const stegoTensor = imageDataToTensor(state.stegoInImageData);

    const t0 = performance.now();
    const outputs = await state.decoderSession.run({
      stego: stegoTensor,
    });
    const elapsed = performance.now() - t0;

    const revealedTensor = outputs.revealed || Object.values(outputs)[0];
    const revealedImageData = tensorToImageData(revealedTensor);

    el.revealedCanvas.width = revealedImageData.width;
    el.revealedCanvas.height = revealedImageData.height;
    el.revealedCanvas.getContext("2d").putImageData(revealedImageData, 0, 0);
    state.revealedPngBlob = await canvasToPngBlob(el.revealedCanvas);
    el.revealedCanvas.classList.remove("hidden");
    el.revealedPlaceholder.classList.add("hidden");

    el.metricDecTime.textContent = `${revealedImageData.width}×${revealedImageData.height} · ${elapsed.toFixed(0)} ms (${state.activeBackend})`;
    el.metricDecTime.classList.remove("hidden");
    state.hasRevealed = true;
    el.decodeStatus.textContent = "Hidden photo revealed!";
  } catch (err) {
    console.error("Decoding failed:", err);
    el.decodeStatus.textContent = formatModelError(err, "hinet_decoder");
  } finally {
    state.busy = false;
    updateButtonStates();
  }
}

// ---------------------------------------------------------------------------
// UI Wiring: Tabs, Controls, Drag-and-Drop, Local Model Picker, Round-Trip
// ---------------------------------------------------------------------------

function switchTab(target) {
  el.tabs.forEach((btn) => {
    const active = btn.dataset.tab === target;
    btn.classList.toggle("active", active);
    btn.setAttribute("aria-selected", String(active));
  });
  el.panelHide.classList.toggle("hidden", target !== "hide");
  el.panelReveal.classList.toggle("hidden", target !== "reveal");
}

function wireDropzone(dropzoneEl, inputEl, onFile) {
  inputEl.addEventListener("change", () => {
    if (inputEl.files && inputEl.files[0]) onFile(inputEl.files[0]);
    inputEl.value = "";
  });

  ["dragenter", "dragover"].forEach((evt) => {
    dropzoneEl.addEventListener(evt, (e) => {
      e.preventDefault();
      dropzoneEl.classList.add("dragover");
    });
  });

  ["dragleave", "drop"].forEach((evt) => {
    dropzoneEl.addEventListener(evt, (e) => {
      e.preventDefault();
      dropzoneEl.classList.remove("dragover");
    });
  });

  dropzoneEl.addEventListener("drop", (e) => {
    const file = e.dataTransfer?.files?.[0];
    if (file) onFile(file);
  });
}

async function handleCoverFile(file) {
  state.coverImgObj = await loadFileToImage(file);
  refreshHidePreviews();
}

async function handleSecretFile(file) {
  state.secretImgObj = await loadFileToImage(file);
  refreshHidePreviews();
}

async function handleStegoFile(fileOrBlob) {
  const img = await loadFileToImage(fileOrBlob);
  // Preserve exact native dimensions (even-aligned for Haar DWT, bit-exact 1:1 read)
  const w = toEven(img.naturalWidth);
  const h = toEven(img.naturalHeight);
  state.stegoInImageData = drawImageToCanvas(img, el.stegoInPreview, w, h, { exact: true });
  el.stegoInDims.textContent = `${w} × ${h} px · Ready`;
  el.stegoInPreview.classList.remove("hidden");
  el.stegoInPlaceholder.classList.add("hidden");
  updateButtonStates();
}

el.tabs.forEach((btn) => btn.addEventListener("click", () => switchTab(btn.dataset.tab)));
el.toggleLoaderBtn.addEventListener("click", () => el.loaderBanner.classList.toggle("hidden"));

el.resolutionSelect.addEventListener("change", refreshHidePreviews);
el.aspectSelect.addEventListener("change", refreshHidePreviews);

el.encoderFileInput.addEventListener("change", (e) => loadLocalModel(e.target.files?.[0], "encoder"));
el.decoderFileInput.addEventListener("change", (e) => loadLocalModel(e.target.files?.[0], "decoder"));

wireDropzone(el.coverDropzone, el.coverInput, handleCoverFile);
wireDropzone(el.secretDropzone, el.secretInput, handleSecretFile);
wireDropzone(el.stegoDropzone, el.stegoInput, handleStegoFile);

el.encodeBtn.addEventListener("click", runEncode);
el.decodeBtn.addEventListener("click", runDecode);

el.residualGain.addEventListener("input", () => {
  const gain = Number(el.residualGain.value);
  el.gainLabel.textContent = `${gain}×`;
  if (state.coverImageData && state.stegoOutImageData) {
    renderResidual(state.coverImageData, state.stegoOutImageData, gain, el.residualCanvas);
  }
});

el.downloadStegoBtn.addEventListener("click", () => {
  downloadCanvasSync(el.stegoCanvas, state.stegoPngBlob, "hidden_photo.png");
});
el.downloadRevealedBtn.addEventListener("click", () => {
  downloadCanvasSync(el.revealedCanvas, state.revealedPngBlob, "revealed_photo.png");
});

el.sendToRevealBtn.addEventListener("click", async () => {
  // Real lossless 8-bit PNG round-trip: use exact PNG Blob -> reload -> decode
  const pngBlob = state.stegoPngBlob || (await canvasToPngBlob(el.stegoCanvas));
  await handleStegoFile(pngBlob);
  switchTab("reveal");
  if (state.decoderSession) {
    await runDecode();
  }
});

// Boot
tryAutoLoadModels();
