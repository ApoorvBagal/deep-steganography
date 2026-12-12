/**
 * HiNet Deep Steganography — Client-Side ONNX Runtime Web (WebGPU / WASM)
 *
 * Dynamic-resolution model contract (16x16 MCU aligned H, W for 4:2:0 JPEG + Haar DWT):
 *   encoder.onnx: cover [1, 3, H, W], secret [1, 3, H, W] -> stego [1, 3, H, W]
 *   decoder.onnx: stego [1, 3, H, W] -> revealed [1, 3, H, W]
 * All tensors are float32 in [0.0, 1.0], NCHW RGB.
 */

const JPEG_ENCODER_URL = "./models/hinet_jpeg_encoder.onnx";
const JPEG_DECODER_URL = "./models/hinet_jpeg_decoder.onnx";
const DEFAULT_ENCODER_URL = "./models/hinet_encoder.onnx";
const DEFAULT_DECODER_URL = "./models/hinet_decoder.onnx";

if (window.ort) {
  ort.env.wasm.wasmPaths = "https://cdn.jsdelivr.net/npm/onnxruntime-web@1.20.1/dist/";
}

const state = {
  encoderSession: null,
  decoderSession: null,
  activeBackend: "BOOT",
  modelProfile: "Custom",
  activeTab: "hide",
  activeView: "stego",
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

const el = {
  backendBadge: document.getElementById("backend-badge"),
  modelBadge: document.getElementById("model-badge"),
  modelBadgeText: document.getElementById("model-badge-text"),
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
  coverMeta: document.getElementById("cover-meta"),

  secretDropzone: document.getElementById("secret-dropzone"),
  secretInput: document.getElementById("secret-input"),
  secretPreview: document.getElementById("secret-preview"),
  secretPlaceholder: document.getElementById("secret-placeholder"),
  secretMeta: document.getElementById("secret-meta"),

  encodeBtn: document.getElementById("encode-btn"),
  encodeStatus: document.getElementById("encode-status"),
  encodeResults: document.getElementById("encode-results"),
  viewBtns: document.querySelectorAll(".view-btn"),
  stegoCanvas: document.getElementById("stego-canvas"),
  coverCompareCanvas: document.getElementById("cover-compare-canvas"),
  residualCanvas: document.getElementById("residual-canvas"),
  residualToolbar: document.getElementById("residual-toolbar"),
  residualGain: document.getElementById("residual-gain"),
  gainLabel: document.getElementById("gain-label"),

  metricPsnr: document.getElementById("metric-psnr"),
  metricDims: document.getElementById("metric-dims"),
  metricEncTime: document.getElementById("metric-enc-time"),
  metricProfile: document.getElementById("metric-profile"),
  shareGuidance: document.getElementById("share-guidance"),
  downloadStegoBtn: document.getElementById("download-stego-btn"),
  sendToRevealBtn: document.getElementById("send-to-reveal-btn"),
  testJpegRevealBtn: document.getElementById("test-jpeg-reveal-btn"),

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
      return { session, backend: "WEBGPU" };
    } catch (err) {
      console.warn("WebGPU session creation failed, falling back to WASM:", err);
    }
  }

  const session = await ort.InferenceSession.create(source, {
    executionProviders: ["wasm"],
    graphOptimizationLevel: "all",
  });
  return { session, backend: "WASM" };
}

function setStatusReadout(text, kind) {
  el.modelBadgeText.textContent = text;
  el.modelBadge.className = `status-readout status-${kind}`;
}

function syncShareGuidance() {
  const isJpeg = state.modelProfile === "JPEG-Proof";
  if (el.metricProfile) {
    el.metricProfile.textContent = isJpeg ? "Compression-Safe" : "Lossless PNG";
  }
  if (el.shareGuidance) {
    el.shareGuidance.classList.toggle("jpeg-ready", isJpeg);
    el.shareGuidance.textContent = isJpeg
      ? "Compression-safe mode active — survives standard messaging app compression, or send as a PNG file for best clarity."
      : "When sharing in messaging apps, send the downloaded PNG as a file/document (without compression) so the hidden photo stays intact.";
  }
}

function updateModelBadges() {
  const hasEnc = Boolean(state.encoderSession);
  const hasDec = Boolean(state.decoderSession);

  if (hasEnc && hasDec) {
    const tag = state.modelProfile === "JPEG-Proof" ? "Ready · Compression-Safe" : "Ready · Private";
    setStatusReadout(tag, "ok");
    el.loaderBanner.classList.add("hidden");
  } else if (hasEnc || hasDec) {
    setStatusReadout(hasEnc ? "Hide ready" : "Reveal ready", "warn");
  } else {
    setStatusReadout("Load models", "warn");
    el.loaderBanner.classList.remove("hidden");
  }

  syncShareGuidance();
  updateButtonStates();
}

async function tryAutoLoadModels() {
  if (!window.ort) {
    el.backendBadge.textContent = "OFFLINE";
    setStatusReadout("ORT LOAD ERROR", "err");
    return;
  }

  const webgpuOk = await hasWebGPU();
  el.backendBadge.textContent = webgpuOk ? "WEBGPU" : "WASM";

  let anyFailed = false;

  async function fetchModelPair(encUrl, decUrl) {
    const [encRes, decRes] = await Promise.all([fetch(encUrl), fetch(decUrl)]);
    if (!encRes.ok || !decRes.ok) {
      throw new Error(`HTTP ${encRes.status}/${decRes.status}`);
    }
    const [encBuf, decBuf] = await Promise.all([encRes.arrayBuffer(), decRes.arrayBuffer()]);
    return [new Uint8Array(encBuf), new Uint8Array(decBuf)];
  }

  let loadedVariant = null;
  let encBuf = null;
  let decBuf = null;

  try {
    [encBuf, decBuf] = await fetchModelPair(JPEG_ENCODER_URL, JPEG_DECODER_URL);
    loadedVariant = "JPEG-Proof";
  } catch {
    try {
      [encBuf, decBuf] = await fetchModelPair(DEFAULT_ENCODER_URL, DEFAULT_DECODER_URL);
      loadedVariant = "Lossless";
    } catch (err) {
      console.info("No default ONNX model pair found in ./models/:", err.message);
      anyFailed = true;
    }
  }

  if (!anyFailed && encBuf && decBuf) {
    try {
      const encLoaded = await createSession(encBuf);
      const decLoaded = await createSession(decBuf);
      state.encoderSession = encLoaded.session;
      state.decoderSession = decLoaded.session;
      state.activeBackend = decLoaded.backend;
      state.modelProfile = loadedVariant;
      el.backendBadge.textContent = decLoaded.backend;
      el.encFileLabel.textContent = `${loadedVariant} Enc ✓`;
      el.decFileLabel.textContent = `${loadedVariant} Dec ✓`;
    } catch (err) {
      console.error("Failed to initialize ONNX sessions:", err);
      anyFailed = true;
    }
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
    if (file.name.toLowerCase().includes("jpeg")) {
      state.modelProfile = "JPEG-Proof";
    } else if (state.encoderSession && state.decoderSession && state.modelProfile !== "JPEG-Proof") {
      state.modelProfile = "Lossless";
    }
    el.backendBadge.textContent = backend;
    label.textContent = `${file.name} ✓`;
    updateModelBadges();
  } catch (err) {
    console.error(`Failed to load ${role} ONNX model:`, err);
    label.textContent = `Retry ${role}.onnx`;
    setStatusReadout(`INVALID ${role.toUpperCase()}`, "err");
  }
}

// ---------------------------------------------------------------------------
// Dynamic Resolution & Image <-> Tensor Preprocessing
// ---------------------------------------------------------------------------

function toEven(n) {
  return Math.max(2, Math.floor(n / 2) * 2);
}

function toMultipleOf16(n) {
  return Math.max(16, Math.round(n / 16) * 16);
}

function computeTargetDims() {
  const maxDim = Number(el.resolutionSelect.value);
  const mode = el.aspectSelect.value;

  let refImg = null;
  if (mode === "secret") refImg = state.secretImgObj || state.coverImgObj;
  else if (mode === "cover") refImg = state.coverImgObj || state.secretImgObj;

  if (!refImg || mode === "square") {
    return { w: toMultipleOf16(maxDim), h: toMultipleOf16(maxDim) };
  }

  const nw = refImg.naturalWidth;
  const nh = refImg.naturalHeight;
  const scale = maxDim / Math.max(nw, nh);
  return {
    w: toMultipleOf16(nw * scale),
    h: toMultipleOf16(nh * scale),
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

function formatShortFormat(fileOrBlob) {
  const type = (fileOrBlob?.type || "").toLowerCase();
  if (type.includes("png")) return "PNG";
  if (type.includes("jpeg") || type.includes("jpg")) return "JPEG";
  if (type.includes("webp")) return "WEBP";
  const name = fileOrBlob?.name || "";
  const ext = name.includes(".") ? name.split(".").pop().toUpperCase() : "IMG";
  return ext.slice(0, 4);
}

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

function canvasToBlob(canvas, mimeType = "image/png", quality) {
  return new Promise((resolve, reject) => {
    canvas.toBlob(
      (blob) => {
        if (blob) resolve(blob);
        else reject(new Error(`Canvas toBlob (${mimeType}) returned null`));
      },
      mimeType,
      quality
    );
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
  triggerDownload(canvas.toDataURL("image/png"), filename);
}

// ---------------------------------------------------------------------------
// Output View Switcher (Stego | Original Cover | ResidualDiff)
// ---------------------------------------------------------------------------

function setOutputView(view) {
  state.activeView = view;
  el.viewBtns.forEach((btn) => {
    btn.classList.toggle("active", btn.dataset.view === view);
  });
  el.stegoCanvas.classList.toggle("hidden", view !== "stego");
  el.coverCompareCanvas.classList.toggle("hidden", view !== "cover");
  el.residualCanvas.classList.toggle("hidden", view !== "residual");
  el.residualToolbar.classList.toggle("hidden", view !== "residual");
}

// ---------------------------------------------------------------------------
// Inference Workflows: Embed (Encode) & Extract (Decode)
// ---------------------------------------------------------------------------

function updateButtonStates() {
  el.encodeBtn.disabled = state.busy || !state.encoderSession || !state.coverImageData || !state.secretImageData;
  el.decodeBtn.disabled = state.busy || !state.decoderSession || !state.stegoInImageData;
  el.downloadRevealedBtn.disabled = !state.hasRevealed;

  if (!state.encoderSession) {
    el.encodeStatus.textContent = "Loading… please wait a moment.";
  } else if (!state.coverImageData || !state.secretImageData) {
    el.encodeStatus.textContent = "Pick both photos above to start.";
  } else if (!state.busy) {
    el.encodeStatus.textContent = "Ready! Click to hide your secret photo.";
  }

  if (!state.decoderSession) {
    el.decodeStatus.textContent = "Loading… please wait a moment.";
  } else if (!state.stegoInImageData) {
    el.decodeStatus.textContent = "Upload a photo to see what's hidden inside.";
  } else if (!state.busy) {
    el.decodeStatus.textContent = "Ready! Click to reveal the hidden photo.";
  }
}

function formatModelError(err, role) {
  const msg = String(err?.message || err);
  if (msg.includes("Got invalid dimensions") || msg.includes("Expected: 224")) {
    return `${role}.onnx has fixed 224×224 dimensions. Re-export with scripts/export_onnx.py or select 224 px.`;
  }
  return `Inference error: ${msg}`;
}

async function runEncode() {
  if (!state.encoderSession || !state.coverImageData || !state.secretImageData) return;

  state.busy = true;
  updateButtonStates();
  el.encodeStatus.textContent = "Hiding your secret photo…";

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

    // Populate Stego, Cover-Compare, and Residual canvases at identical pixel coords
    el.stegoCanvas.width = stegoImageData.width;
    el.stegoCanvas.height = stegoImageData.height;
    el.stegoCanvas.getContext("2d").putImageData(stegoImageData, 0, 0);

    el.coverCompareCanvas.width = state.coverImageData.width;
    el.coverCompareCanvas.height = state.coverImageData.height;
    el.coverCompareCanvas.getContext("2d").putImageData(state.coverImageData, 0, 0);

    state.stegoPngBlob = await canvasToBlob(el.stegoCanvas, "image/png");
    renderResidual(state.coverImageData, stegoImageData, Number(el.residualGain.value), el.residualCanvas);

    const psnr = computePsnr(state.coverImageData, stegoImageData);
    el.metricPsnr.textContent = Number.isFinite(psnr) ? `${psnr.toFixed(2)} dB` : "∞ dB";
    el.metricDims.textContent = `${stegoImageData.width} × ${stegoImageData.height}`;
    el.metricEncTime.textContent = `${elapsed.toFixed(0)} ms · ${state.activeBackend}`;
    syncShareGuidance();

    setOutputView("stego");
    el.encodeResults.classList.remove("hidden");
    el.encodeStatus.textContent = "Done! Your secret photo is hidden inside.";
  } catch (err) {
    console.error("Encoding failed:", err);
    el.encodeStatus.textContent = formatModelError(err, "encoder");
  } finally {
    state.busy = false;
    updateButtonStates();
  }
}

async function runDecode() {
  if (!state.decoderSession || !state.stegoInImageData) return;

  state.busy = true;
  updateButtonStates();
  el.decodeStatus.textContent = "Revealing the hidden photo…";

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
    state.revealedPngBlob = await canvasToBlob(el.revealedCanvas, "image/png");
    el.revealedCanvas.classList.remove("hidden");
    el.revealedPlaceholder.classList.add("hidden");

    el.metricDecTime.textContent = `${revealedImageData.width}×${revealedImageData.height} · ${elapsed.toFixed(0)} ms · ${state.activeBackend}`;
    state.hasRevealed = true;
    el.decodeStatus.textContent = "Hidden photo revealed!";
  } catch (err) {
    console.error("Decoding failed:", err);
    el.decodeStatus.textContent = formatModelError(err, "decoder");
  } finally {
    state.busy = false;
    updateButtonStates();
  }
}

// ---------------------------------------------------------------------------
// UI Wiring: Tabs, Dropzones, Clipboard Paste, Round-Trip Verifiers
// ---------------------------------------------------------------------------

function switchTab(target) {
  state.activeTab = target;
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
  const img = await loadFileToImage(file);
  state.coverImgObj = img;
  el.coverMeta.textContent = `${img.naturalWidth}×${img.naturalHeight} · ${formatShortFormat(file)}`;
  refreshHidePreviews();
}

async function handleSecretFile(file) {
  const img = await loadFileToImage(file);
  state.secretImgObj = img;
  el.secretMeta.textContent = `${img.naturalWidth}×${img.naturalHeight} · ${formatShortFormat(file)}`;
  refreshHidePreviews();
}

async function handleStegoFile(fileOrBlob, sourceTag = null) {
  const img = await loadFileToImage(fileOrBlob);
  const w = toEven(img.naturalWidth);
  const h = toEven(img.naturalHeight);
  state.stegoInImageData = drawImageToCanvas(img, el.stegoInPreview, w, h, { exact: true });
  const tag = sourceTag || formatShortFormat(fileOrBlob);
  el.stegoInDims.textContent = `${w}×${h} · ${tag}`;
  el.stegoInPreview.classList.remove("hidden");
  el.stegoInPlaceholder.classList.add("hidden");
  updateButtonStates();
}

el.tabs.forEach((btn) => btn.addEventListener("click", () => switchTab(btn.dataset.tab)));
el.viewBtns.forEach((btn) => btn.addEventListener("click", () => setOutputView(btn.dataset.view)));
el.toggleLoaderBtn.addEventListener("click", () => el.loaderBanner.classList.toggle("hidden"));

el.resolutionSelect.addEventListener("change", refreshHidePreviews);
el.aspectSelect.addEventListener("change", refreshHidePreviews);

el.encoderFileInput.addEventListener("change", (e) => loadLocalModel(e.target.files?.[0], "encoder"));
el.decoderFileInput.addEventListener("change", (e) => loadLocalModel(e.target.files?.[0], "decoder"));

wireDropzone(el.coverDropzone, el.coverInput, handleCoverFile);
wireDropzone(el.secretDropzone, el.secretInput, handleSecretFile);
wireDropzone(el.stegoDropzone, el.stegoInput, handleStegoFile);

window.addEventListener("paste", (e) => {
  const items = e.clipboardData?.items;
  if (!items) return;
  for (const item of items) {
    if (item.type.startsWith("image/")) {
      const file = item.getAsFile();
      if (!file) continue;
      if (state.activeTab === "reveal") {
        handleStegoFile(file, "CLIPBOARD");
      } else if (!state.coverImgObj) {
        handleCoverFile(file);
      } else {
        handleSecretFile(file);
      }
      break;
    }
  }
});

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
  downloadCanvasSync(el.stegoCanvas, state.stegoPngBlob, "stego_output.png");
});
el.downloadRevealedBtn.addEventListener("click", () => {
  downloadCanvasSync(el.revealedCanvas, state.revealedPngBlob, "extracted_secret.png");
});

el.sendToRevealBtn.addEventListener("click", async () => {
  const pngBlob = state.stegoPngBlob || (await canvasToBlob(el.stegoCanvas, "image/png"));
  await handleStegoFile(pngBlob, "PNG VERIFY");
  switchTab("reveal");
  if (state.decoderSession) {
    await runDecode();
  }
});

el.testJpegRevealBtn.addEventListener("click", async () => {
  const jpegBlob = await canvasToBlob(el.stegoCanvas, "image/jpeg", 0.75);
  const kb = (jpegBlob.size / 1024).toFixed(0);
  await handleStegoFile(jpegBlob, `JPEG Q75 · ${kb}KB`);
  switchTab("reveal");
  if (state.decoderSession) {
    await runDecode();
  }
});

// Boot
tryAutoLoadModels();
