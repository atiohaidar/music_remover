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
    shape: { kind: 'mask', nFft: 4096, dimF: 1024, frames: 256, frameStep: 64, lookahead: 4 },
  },
  mdxlite: {
    file: 'mdx9703_live.onnx',
    remoteUrl: REPO_MODELS + 'mdx9703_live.onnx',
    approxBytes: 14900000,
    shape: {
      kind: 'complex', nFft: 6144, dimF: 2048, frames: 256, frameStep: 32, lookahead: 4, compensate: 1.035,
    },
  },
  kimvocal_fp16: {
    file: 'Kim_Vocal_2_live.onnx',
    remoteUrl: REPO_MODELS + 'Kim_Vocal_2_live.onnx',
    approxBytes: 33400000,
    shape: { ...KIM, frameStep: 32, lookahead: 4, compensate: 1.009 },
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

// Speech-only engines: one tiny step per hop, on the CPU
const LIVE = {
  file: 'dpdfnet2_live.onnx',
  remoteUrl: REPO_MODELS + 'dpdfnet2_live.onnx',
  approxBytes: 10700000,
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

// ===================== Live speech (DPDFNet, 48 kHz) =====================
const LIVE_HOP = 480;
const LIVE_N = 960;
const LIVE_BINS = 481;
const LIVE_LAG = LIVE_HOP + 1920; // one hop of overlap-add plus the model's own look-ahead
const liveFft = new FFT(LIVE_N);
const liveWindow = Float32Array.from({ length: LIVE_N }, (_, i) =>
  Math.sin((Math.PI / 2) * Math.sin((Math.PI * (i + 0.5)) / LIVE_N) ** 2));
const liveHistory = new Float32Array(LIVE_LAG + LIVE_HOP);
const liveOla = new Float32Array(LIVE_N);
const liveRe = new Float32Array(LIVE_N);
const liveIm = new Float32Array(LIVE_N);
const liveSpec = new Float32Array(LIVE_BINS * 2);
let liveState = null;
let liveQuietHops = 0;

async function resetLive() {
  const { sess } = sessions['live:wasm'];
  const out = await sess.run({
    spec: new ort.Tensor('float32', liveSpec.fill(0), [1, 1, LIVE_BINS, 2]),
    state_in: new ort.Tensor('float32', new Float32Array(56436), [56436]),
  });
  liveState = out.state_init;
  liveHistory.fill(0);
  liveOla.fill(0);
  liveQuietHops = 0;
}

async function processLiveHop(hop) {
  const t0 = performance.now();
  liveHistory.copyWithin(0, LIVE_HOP);
  liveHistory.set(hop, LIVE_LAG);
  const dry = liveHistory.slice(0, LIVE_HOP);

  liveQuietHops = hop.every((x) => Math.abs(x) < SILENCE_PEAK) ? liveQuietHops + 1 : 0;
  if (liveQuietHops > 12) {
    liveOla.fill(0);
    countStep(performance.now() - t0); // keeps the status and the service worker alive
    return { wet: [new Float32Array(LIVE_HOP)], dry: [dry] };
  }

  const from = liveHistory.length - LIVE_N;
  for (let i = 0; i < LIVE_N; i++) {
    liveRe[i] = liveHistory[from + i] * liveWindow[i];
    liveIm[i] = 0;
  }
  liveFft.transform(liveRe, liveIm);
  for (let k = 0; k < LIVE_BINS; k++) {
    liveSpec[2 * k] = liveRe[k];
    liveSpec[2 * k + 1] = liveIm[k];
  }
  const { sess } = sessions['live:wasm'];
  const out = await sess.run({
    spec: new ort.Tensor('float32', liveSpec, [1, 1, LIVE_BINS, 2]),
    state_in: liveState,
  }, ['spec_e', 'state_out']);
  liveState = out.state_out;
  const e = out.spec_e.data;
  for (let k = 0; k < LIVE_BINS; k++) {
    liveRe[k] = e[2 * k];
    liveIm[k] = e[2 * k + 1];
    if (k > 0 && k < LIVE_N / 2) {
      liveRe[LIVE_N - k] = liveRe[k];
      liveIm[LIVE_N - k] = -liveIm[k];
    }
  }
  liveFft.transform(liveIm, liveRe);
  for (let i = 0; i < LIVE_N; i++) liveOla[i] += (liveRe[i] / LIVE_N) * liveWindow[i];
  const wet = liveOla.slice(0, LIVE_HOP);
  liveOla.copyWithin(0, LIVE_HOP);
  liveOla.fill(0, LIVE_HOP);
  countStep(performance.now() - t0);
  return { wet: [wet], dry: [dry] };
}

// ===================== Model Loader =====================
async function resolveModelSource(engineKey) {
  const model = engineKey === 'live' ? LIVE : SEPARATORS[engineKey];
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

function countStep(ms) {
  infSum += ms;
  infCount++;
  if (infCount >= 25) {
    self.postMessage({ type: 'STATS', avgInferenceMs: infSum / infCount, engine: activeEngine });
    infSum = 0;
    infCount = 0;
  }
}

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
    countStep(performance.now() - t0); // keeps the status and the service worker alive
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

  countStep(performance.now() - t0);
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
const AUTO_MAX_LOAD = 0.5;
// Longer hops waste less work, so a GPU that is too slow at the short delay may manage this one
const AUTO_ROOMY_DELAY = 1.4;
// Kim Vocal 2 costs about three times as much: only try it (and download it) with this much room
const AUTO_BEST_LOAD = 0.15;
const LIGHTER = { kimvocal_fp16: 'mdxlite', mdxlite: 'spleeter' };

// Share of real time the open model needs, averaged over a few runs
async function measureLoad() {
  let ms = 0;
  for (let i = 0; i < 3; i++) {
    const t0 = performance.now();
    await runSeparator(separator.input, separator.inputDims);
    ms += (performance.now() - t0) / 3;
  }
  return ms / 1000 / (separator.hopSamples / 44100);
}

async function openAutomatic() {
  const asked = delaySec;
  try {
    const gpu = activeBackendMode === 'webgpu' && navigator.gpu && await navigator.gpu.requestAdapter();
    if (gpu) {
      for (const delay of asked < AUTO_ROOMY_DELAY ? [asked, AUTO_ROOMY_DELAY] : [asked]) {
        delaySec = delay;
        await openSeparator('mdxlite');
        if (activeProvider !== 'webgpu') break;
        const load = await measureLoad();
        if (load < AUTO_BEST_LOAD) {
          delaySec = Math.max(asked, AUTO_ROOMY_DELAY);
          try {
            await openSeparator('kimvocal_fp16');
            if (activeProvider === 'webgpu' && await measureLoad() < AUTO_MAX_LOAD) return;
          } catch (_) { } // a failed download or too little memory: the model above still works
          delaySec = delay;
          await openSeparator('mdxlite');
        }
        if (load < AUTO_MAX_LOAD) return;
      }
    }
    delaySec = asked;
    await openSeparator('spleeter');
  } catch (err) {
    delaySec = asked;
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
  if (autoMode && LIGHTER[activeEngine] && !out.silent) {
    // Something else is using the GPU now: step down. These models share hop and latency.
    slowHops = ms / 1000 > 0.85 * (separator.hopSamples / 44100) ? slowHops + 1 : 0;
    if (slowHops >= 3) await openSeparator(LIGHTER[activeEngine]);
  }
  return out;
}

self.onmessage = async (e) => {
  const msg = e.data;
  try {
    if (msg.type === 'INIT') {
      baseExtensionUrl = msg.baseExtensionUrl;
      activeEngine = msg.engine;
      // Speech engines run 60 to 100 tiny steps a second: on a GPU the round trips cost far
      // more than the maths
      const speechOnly = activeEngine === 'gtcrn' || activeEngine === 'live';
      activeBackendMode = speechOnly ? 'wasm' : msg.backendMode;
      infSum = 0;
      infCount = 0;

      delaySec = msg.delaySec;
      autoMode = activeEngine === 'auto';
      if (activeEngine === 'gtcrn') {
        await getSession(activeEngine, activeBackendMode);
        resetGtcrnCaches();
      } else if (activeEngine === 'live') {
        await getSession(activeEngine, activeBackendMode);
        await resetLive();
      } else {
        await (autoMode ? openAutomatic() : openSeparator(activeEngine));
      }

      self.postMessage({
        type: 'INIT_DONE',
        provider: activeProvider,
        engine: activeEngine,
        // What the player needs to know: how hops look and how far output trails input
        format: {
          gtcrn: { modelRate: 16000, hopSamples: GTCRN_HOP, lagSamples: GTCRN_HOP, stepwise: true },
          live: { modelRate: 48000, hopSamples: LIVE_HOP, lagSamples: LIVE_LAG, stepwise: true },
        }[activeEngine] || {
          modelRate: 44100, hopSamples: separator.hopSamples, lagSamples: separator.lagSamples, stepwise: false,
        },
      });
    } else if (msg.type === 'HOP') {
      const step = { gtcrn: processGtcrnHop, live: processLiveHop }[activeEngine];
      const { wet, dry } = await (step ? step(msg.channels[0]) : processSeparatorHop(msg.channels));
      self.postMessage({ type: 'ENHANCED_HOP', wet, dry }, [...wet, ...dry].map((x) => x.buffer));
    }
  } catch (err) {
    self.postMessage({ type: 'ERROR', error: err.message || String(err) });
  }
};
