// Dedicated Web Worker for Chrome Extension ONNX Inference
// Keeps heavy WASM/FFT work completely off the extension main thread so popup.html never freezes.

importScripts('lib/ort.all.min.js', 'dsp.js');

const REPO_MODELS = 'https://raw.githubusercontent.com/atiohaidar/music_remover/main/web/models/';
const KIM = { kind: 'complex', nFft: 7680, dimF: 3072, frames: 256 };

const SEPARATORS = {
  spleeter: {
    file: 'spleeter_vocal_mask.onnx',
    remoteUrl: REPO_MODELS + 'spleeter_vocal_mask.onnx',
    approxBytes: 39300000,
    shape: { kind: 'mask', nFft: 4096, dimF: 1024, frames: 256, frameStep: 64, lookahead: 6 },
  },
  mdxlite: {
    file: 'mdx9482_live.onnx',
    remoteUrl: REPO_MODELS + 'mdx9482_live.onnx',
    approxBytes: 14900000,
    shape: {
      kind: 'complex', nFft: 6144, dimF: 2048, frames: 256, frameStep: 32, lookahead: 6, compensate: 1.035,
    },
  },
  kimvocal_fp16: {
    file: 'Kim_Vocal_2_fp16.onnx',
    remoteUrl: REPO_MODELS + 'Kim_Vocal_2_fp16.onnx',
    approxBytes: 33400000,
    shape: { ...KIM, compensate: 1.009 },
  },
  kimvocal: {
    file: 'Kim_Vocal_2.onnx',
    remoteUrl: 'https://huggingface.co/seanghay/uvr_models/resolve/main/Kim_Vocal_2.onnx',
    approxBytes: 66760000,
    shape: { ...KIM, compensate: 1.009 },
  },
  vocft: {
    file: 'UVR-MDX-NET-Voc_FT.onnx',
    remoteUrl: 'https://huggingface.co/aaatmy/uvr-mdx-net-onnx/resolve/main/UVR-MDX-NET-Voc_FT.onnx',
    approxBytes: 66760000,
    shape: { ...KIM, compensate: 1.021 },
  },
};

const sessions = {};
let activeEngine = 'spleeter';
let activeBackendMode = 'wasm';
let separator = null;
let autoMode = false;
let delaySec = 1;
let slowHops = 0;
let activeProvider = 'wasm';
let baseExtensionUrl = '';

// ===================== GTCRN State =====================
const N_FFT_512 = 512;
const fft512 = new FFT(N_FFT_512);
const GTCRN_HOP = 256;
const GTCRN_BINS = 257;
const gtcrnInFrame = new Float32Array(N_FFT_512);
const gtcrnOla = new Float32Array(N_FFT_512);
const gtcrnSqrtHann = new Float32Array(N_FFT_512);
for (let i = 0; i < N_FFT_512; i++) {
  gtcrnSqrtHann[i] = Math.sqrt(0.5 * (1.0 - Math.cos((2.0 * Math.PI * i) / N_FFT_512)));
}
const gtcrnFftRe = new Float32Array(N_FFT_512);
const gtcrnFftIm = new Float32Array(N_FFT_512);
const gtcrnMixData = new Float32Array(GTCRN_BINS * 2);
let convCache = null;
let traCache = null;
let interCache = null;
let gtcrnQuietHops = 0;

function disposeTensor(t) {
  if (t && typeof t.dispose === 'function') {
    try { t.dispose(); } catch (_) { }
  }
}

function resetGtcrnCaches() {
  disposeTensor(convCache);
  disposeTensor(traCache);
  disposeTensor(interCache);
  convCache = new ort.Tensor('float32', new Float32Array(2 * 1 * 16 * 16 * 33), [2, 1, 16, 16, 33]);
  traCache = new ort.Tensor('float32', new Float32Array(2 * 3 * 1 * 1 * 16), [2, 3, 1, 1, 16]);
  interCache = new ort.Tensor('float32', new Float32Array(2 * 1 * 33 * 16), [2, 1, 33, 16]);
  gtcrnInFrame.fill(0);
  gtcrnOla.fill(0);
  gtcrnQuietHops = 0;
}

// ===================== Model Loader =====================
async function resolveModelSource(engineKey) {
  const model = SEPARATORS[engineKey];
  const localPath = `models/${model ? model.file : 'gtcrn_simple.onnx'}`;
  const localUrl = baseExtensionUrl + localPath;

  try {
    const res = await fetch(localUrl, { method: 'HEAD' });
    if (res.ok) return localUrl;
  } catch (_) { }

  if (!model) {
    throw new Error(`Model file missing: ${localPath}`);
  }
  const { remoteUrl, approxBytes } = model;

  const cache = await caches.open('music-remover-onnx-v1');
  const cachedResp = await cache.match(remoteUrl);
  if (cachedResp) {
    return new Uint8Array(await cachedResp.arrayBuffer());
  }

  const sizeLabel = `~${Math.round(approxBytes / 1e6)} MB`;
  self.postMessage({ type: 'STATUS', avgInferenceMs: 0, statusText: `Downloading model (${sizeLabel}) 0%...` });
  const resp = await fetch(remoteUrl);
  if (!resp.ok) {
    throw new Error(`Gagal download model (${resp.status}).`);
  }

  const total = Number(resp.headers.get('content-length')) || approxBytes;
  const reader = resp.body.getReader();
  const chunks = [];
  let received = 0;
  let lastPct = -1;

  while (true) {
    const { done, value } = await reader.read();
    if (done) break;
    chunks.push(value);
    received += value.length;
    const pct = Math.min(99, Math.round((received / total) * 100));
    if (pct !== lastPct) {
      lastPct = pct;
      self.postMessage({
        type: 'STATUS',
        avgInferenceMs: 0,
        statusText: `Downloading model (${sizeLabel}) ${pct}%...`,
      });
    }
  }

  const fullBuf = new Uint8Array(received);
  let offset = 0;
  for (const c of chunks) {
    fullBuf.set(c, offset);
    offset += c.length;
  }

  try {
    await cache.put(remoteUrl, new Response(fullBuf.buffer, {
      headers: { 'Content-Type': 'application/octet-stream' },
    }));
  } catch (_) { }

  return fullBuf;
}

async function getSession(engineKey, backendMode) {
  const cacheKey = `${engineKey}:${backendMode}`;
  if (sessions[cacheKey]) {
    activeProvider = sessions[cacheKey].provider;
    return sessions[cacheKey].sess;
  }

  ort.env.wasm.wasmPaths = baseExtensionUrl + 'lib/';
  const maxThreads = self.crossOriginIsolated ? Math.min(4, navigator.hardwareConcurrency || 4) : 1;
  const modelSource = await resolveModelSource(engineKey);

  // Try requested provider list; for WASM try multi-thread then fall back to 1 thread
  const attempts = backendMode === 'webgpu'
    ? [
      { ep: 'webgpu', threads: 1 },
      { ep: 'wasm', threads: maxThreads },
      { ep: 'wasm', threads: 1 },
    ]
    : [
      { ep: 'wasm', threads: maxThreads },
      { ep: 'wasm', threads: 1 },
    ];

  for (const { ep, threads } of attempts) {
    try {
      ort.env.wasm.numThreads = threads;
      if (ep === 'webgpu' && ort.env.webgpu) {
        ort.env.webgpu.powerPreference = 'high-performance';
      }
      const sess = await ort.InferenceSession.create(modelSource, {
        executionProviders: [ep],
        graphOptimizationLevel: 'all',
        enableCpuMemArena: true,
        enableMemPattern: true,
      });
      const label = ep === 'wasm' && threads > 1 ? `wasm-${threads}t` : ep;
      sessions[cacheKey] = { sess, provider: label };
      activeProvider = label;
      return sess;
    } catch (_) { }
  }
  throw new Error(`Failed to initialize ONNX session for ${engineKey}`);
}

// ===================== Inference =====================
let infSum = 0;
let infCount = 0;

async function processGtcrnHop(hop256) {
  const t0 = performance.now();
  const sess = sessions[`gtcrn:${activeBackendMode}`].sess;

  // The output lags one hop behind the input
  const dry = gtcrnInFrame.slice(GTCRN_HOP);
  gtcrnInFrame.copyWithin(0, GTCRN_HOP);
  gtcrnInFrame.set(hop256, GTCRN_HOP);

  gtcrnQuietHops = hop256.every((x) => Math.abs(x) < SILENCE_PEAK) ? gtcrnQuietHops + 1 : 0;
  if (gtcrnQuietHops > 4) {
    gtcrnOla.fill(0);
    return { wet: [new Float32Array(GTCRN_HOP)], dry: [dry] };
  }

  for (let i = 0; i < N_FFT_512; i++) {
    gtcrnFftRe[i] = gtcrnInFrame[i] * gtcrnSqrtHann[i];
    gtcrnFftIm[i] = 0;
  }
  fft512.transform(gtcrnFftRe, gtcrnFftIm);

  for (let k = 0; k < GTCRN_BINS; k++) {
    gtcrnMixData[2 * k] = gtcrnFftRe[k];
    gtcrnMixData[2 * k + 1] = gtcrnFftIm[k];
  }
  const mixTensor = new ort.Tensor('float32', gtcrnMixData, [1, GTCRN_BINS, 1, 2]);
  const previous = [convCache, traCache, interCache];
  const results = await sess.run({
    mix: mixTensor,
    conv_cache: convCache,
    tra_cache: traCache,
    inter_cache: interCache,
  });

  convCache = results.conv_cache_out;
  traCache = results.tra_cache_out;
  interCache = results.inter_cache_out;
  const enhData = results.enh.data;

  for (let k = 0; k < GTCRN_BINS; k++) {
    gtcrnFftRe[k] = enhData[2 * k];
    gtcrnFftIm[k] = enhData[2 * k + 1];
  }
  for (let k = 1; k < N_FFT_512 / 2; k++) {
    gtcrnFftRe[N_FFT_512 - k] = gtcrnFftRe[k];
    gtcrnFftIm[N_FFT_512 - k] = -gtcrnFftIm[k];
  }
  [mixTensor, ...previous, results.enh].forEach(disposeTensor);

  fft512.transform(gtcrnFftIm, gtcrnFftRe);
  for (let i = 0; i < N_FFT_512; i++) {
    gtcrnOla[i] += (gtcrnFftRe[i] / N_FFT_512) * gtcrnSqrtHann[i];
  }
  const outHop = gtcrnOla.slice(0, GTCRN_HOP);
  gtcrnOla.copyWithin(0, GTCRN_HOP);
  gtcrnOla.fill(0, GTCRN_HOP);

  infSum += performance.now() - t0;
  infCount++;
  if (infCount >= 25) {
    self.postMessage({ type: 'STATS', avgInferenceMs: infSum / infCount });
    infSum = 0;
    infCount = 0;
  }
  return { wet: [outHop], dry: [dry] };
}

async function runSeparator(input, dims) {
  const { sess } = sessions[`${activeEngine}:${activeBackendMode}`];
  const tensor = new ort.Tensor('float32', input, dims);
  const results = await sess.run({ [sess.inputNames[0]]: tensor });
  const out = results[sess.outputNames[0]];
  const data = out.data;
  disposeTensor(tensor);
  disposeTensor(out);
  return data;
}

async function openSeparator(engine) {
  activeEngine = engine;
  await getSession(engine, activeBackendMode);
  separator = new StreamSeparator(SEPARATORS[engine].shape, delaySec);
  slowHops = 0;
  // The first run compiles shaders and allocates memory: do it before audio starts
  await runSeparator(separator.input, separator.inputDims);
}

// Automatic mode: the cleaner model when this machine's GPU runs it with plenty of room,
// otherwise the light one.
const AUTO_MAX_LOAD = 0.4;

async function openAutomatic() {
  try {
    const gpu = activeBackendMode === 'webgpu' && navigator.gpu && await navigator.gpu.requestAdapter();
    if (gpu) {
      await openSeparator('mdxlite');
      if (activeProvider === 'webgpu') {
        let ms = 0;
        for (let i = 0; i < 3; i++) {
          const t0 = performance.now();
          await runSeparator(separator.input, separator.inputDims);
          ms += (performance.now() - t0) / 3;
        }
        if (ms / 1000 < AUTO_MAX_LOAD * (separator.hopSamples / 44100)) return;
      }
    }
    await openSeparator('spleeter');
  } catch (err) {
    if (activeBackendMode === 'wasm') throw err;
    activeBackendMode = 'wasm'; // the GPU failed: the light model runs fine without it
    await openSeparator('spleeter');
  }
}

async function processSeparatorHop([left, right]) {
  const t0 = performance.now();
  const out = await separator.push(left, right, runSeparator);
  const ms = performance.now() - t0;
  self.postMessage({ type: 'STATS', avgInferenceMs: ms, engine: activeEngine });
  if (autoMode && activeEngine === 'mdxlite' && !out.silent) {
    // Something else is using the GPU now: step down. Both models share hop and latency.
    slowHops = ms / 1000 > 0.85 * (separator.hopSamples / 44100) ? slowHops + 1 : 0;
    if (slowHops >= 3) await openSeparator('spleeter');
  }
  return out;
}

self.onmessage = async (e) => {
  const msg = e.data;
  try {
    if (msg.type === 'INIT') {
      baseExtensionUrl = msg.baseExtensionUrl;
      activeEngine = msg.engine;
      // GTCRN runs 60 tiny steps a second: on a GPU the round trips cost far more than the maths
      activeBackendMode = activeEngine === 'gtcrn' ? 'wasm' : msg.backendMode;
      infSum = 0;
      infCount = 0;

      delaySec = msg.delaySec;
      autoMode = activeEngine === 'auto';
      if (activeEngine === 'gtcrn') {
        await getSession(activeEngine, activeBackendMode);
        resetGtcrnCaches();
      } else {
        await (autoMode ? openAutomatic() : openSeparator(activeEngine));
      }

      self.postMessage({
        type: 'INIT_DONE',
        provider: activeProvider,
        engine: activeEngine,
        hopSamples: activeEngine === 'gtcrn' ? GTCRN_HOP : separator.hopSamples,
      });
    } else if (msg.type === 'HOP') {
      const { wet, dry } = activeEngine === 'gtcrn'
        ? await processGtcrnHop(msg.channels[0])
        : await processSeparatorHop(msg.channels);
      self.postMessage({ type: 'ENHANCED_HOP', wet, dry }, [...wet, ...dry].map((x) => x.buffer));
    }
  } catch (err) {
    self.postMessage({ type: 'ERROR', error: err.message || String(err) });
  }
};
