const toggleBtn = document.getElementById('toggleBtn');
const engineSelect = document.getElementById('engineSelect');
const backendSelect = document.getElementById('backendSelect');
const delayControl = document.getElementById('delayControl');
const delaySlider = document.getElementById('delaySlider');
const delayVal = document.getElementById('delayVal');
const strengthSlider = document.getElementById('strengthSlider');
const strengthVal = document.getElementById('strengthVal');
const syncToggle = document.getElementById('syncToggle');
const statusBox = document.getElementById('statusBox');

let currentActive = false;
let initializedFromState = false;

const REPO_MODELS = 'https://raw.githubusercontent.com/atiohaidar/music_remover/main/web/models/';
const EXT_MODEL_SOURCES = {
  spleeter: { file: 'spleeter_vocal_mask.onnx', remoteUrl: REPO_MODELS + 'spleeter_vocal_mask.onnx' },
  mdxlite: { file: 'mdx9703_live.onnx', remoteUrl: REPO_MODELS + 'mdx9703_live.onnx' },
  kimvocal_fp16: { file: 'Kim_Vocal_2_live.onnx', remoteUrl: REPO_MODELS + 'Kim_Vocal_2_live.onnx' },
  kimvocal: {
    file: 'Kim_Vocal_2.onnx',
    remoteUrl: 'https://huggingface.co/seanghay/uvr_models/resolve/main/Kim_Vocal_2.onnx',
  },
  vocft: {
    file: 'UVR-MDX-NET-Voc_FT.onnx',
    remoteUrl: 'https://huggingface.co/aaatmy/uvr-mdx-net-onnx/resolve/main/UVR-MDX-NET-Voc_FT.onnx',
  },
  live: { file: 'dpdfnet2_live.onnx', remoteUrl: REPO_MODELS + 'dpdfnet2_live.onnx' },
  gtcrn: { file: 'gtcrn_simple.onnx', remoteUrl: null },
};
// Longer delay = fewer model runs per second. Each engine starts at a sensible one.
const DEFAULT_DELAY = { auto: 0.65, spleeter: 0.65, mdxlite: 0.65, kimvocal_fp16: 1.4 };
// Speech-only engines work in tiny steps on the CPU: no delay or GPU to choose
const STEPWISE = ['live', 'gtcrn'];
const AUTO_CHOICE = { spleeter: 'Ringan', mdxlite: 'Seimbang' };

for (const opt of engineSelect.options) {
  opt.dataset.baseLabel = opt.textContent;
}

async function refreshExtensionModelLabels() {
  let cache = null;
  if ('caches' in window) {
    try {
      cache = await caches.open('music-remover-onnx-v1');
    } catch (_) { }
  }
  for (const opt of engineSelect.options) {
    const src = EXT_MODEL_SOURCES[opt.value];
    if (!src) continue;
    let ready = false;
    try {
      const localResp = await fetch(chrome.runtime.getURL(`models/${src.file}`), { method: 'HEAD' });
      if (localResp.ok) ready = true;
    } catch (_) { }
    if (!ready && cache && src.remoteUrl) {
      try {
        const hit = await cache.match(src.remoteUrl);
        if (hit) ready = true;
      } catch (_) { }
    }
    opt.textContent = ready ? `${opt.dataset.baseLabel} · ✓` : opt.dataset.baseLabel;
  }
}

function updateDelayVisibility() {
  const stepwise = STEPWISE.includes(engineSelect.value);
  delayControl.style.display = stepwise ? 'none' : 'block';
  backendSelect.parentElement.style.display = stepwise ? 'none' : 'block';
}

function render(state, syncInputs = false) {
  currentActive = !!state.active;
  if (syncInputs || currentActive || !initializedFromState) {
    if (state.engine) engineSelect.value = state.engine;
    if (state.backendMode) backendSelect.value = state.backendMode;
    if (state.delaySec) {
      delaySlider.value = state.delaySec;
      delayVal.textContent = `${Number(state.delaySec).toFixed(2)} s`;
    }
    const pct = Math.round((state.strength ?? 1.0) * 100);
    strengthSlider.value = pct;
    strengthVal.textContent = `${pct}%`;
    syncToggle.checked = state.syncVideo !== false;
    initializedFromState = true;
  }

  engineSelect.disabled = currentActive;
  backendSelect.disabled = currentActive;
  delaySlider.disabled = currentActive;
  updateDelayVisibility();

  if (state.error) {
    statusBox.className = 'status error';
    statusBox.textContent = `Error: ${state.error}`;
  } else if (currentActive) {
    statusBox.className = 'status';
    const chosen = state.engine === 'auto' ? AUTO_CHOICE[state.runningEngine] : '';
    const prov = (chosen ? ` · ${chosen}` : '') + (state.provider ? ` [${state.provider.toUpperCase()}]` : '');
    const defaultWait = STEPWISE.includes(state.engine)
      ? ' · Processing...'
      : ` · Buffering ~${Number(state.delaySec).toFixed(2)}s...`;
    let timing = state.statusText && state.statusText !== 'Active'
      ? ` · ${state.statusText}`
      : defaultWait;
    if (state.avgInferenceMs > 0) {
      timing = STEPWISE.includes(state.engine)
        ? ` · ${state.avgInferenceMs.toFixed(1)} ms / ${Math.round(state.hopSec * 1000)} ms`
        : ` · ${(state.avgInferenceMs / 1000).toFixed(2)} s / ${state.hopSec.toFixed(1)} s audio`;
    }
    if (state.latencyMs > 0) timing += ` · delay ${(state.latencyMs / 1000).toFixed(2)} s`;
    if (state.overloaded) {
      timing += ' · Laptop tidak terkejar: naikkan delay atau pilih model lebih ringan.';
    }
    statusBox.textContent = `Active${prov}${timing}`;
  } else {
    statusBox.className = 'status';
    statusBox.textContent = 'Idle — pilih model dan klik Start.';
  }

  toggleBtn.textContent = currentActive ? 'Stop' : 'Start on This Tab';
  toggleBtn.className = currentActive ? 'stop' : 'start';
}

async function refreshStatus(syncInputs = false) {
  const resp = await chrome.runtime.sendMessage({ type: 'GET_STATUS' });
  if (resp?.ok) render(resp.state, syncInputs);
}

engineSelect.addEventListener('change', () => {
  updateDelayVisibility();
  const delaySec = DEFAULT_DELAY[engineSelect.value] ?? 5.0;
  delaySlider.value = delaySec;
  delayVal.textContent = `${delaySec.toFixed(2)} s`;
  chrome.runtime.sendMessage({ type: 'SET_CONFIG', engine: engineSelect.value, delaySec }).catch(() => { });
});

backendSelect.addEventListener('change', () => {
  chrome.runtime.sendMessage({ type: 'SET_CONFIG', backendMode: backendSelect.value }).catch(() => { });
});

delaySlider.addEventListener('input', () => {
  delayVal.textContent = `${Number(delaySlider.value).toFixed(2)} s`;
  chrome.runtime.sendMessage({ type: 'SET_CONFIG', delaySec: Number(delaySlider.value) }).catch(() => { });
});

syncToggle.addEventListener('change', () => {
  chrome.runtime.sendMessage({ type: 'SET_SYNC_VIDEO', syncVideo: syncToggle.checked }).catch(() => { });
});

strengthSlider.addEventListener('input', async () => {
  const pct = Number(strengthSlider.value);
  strengthVal.textContent = `${pct}%`;
  await chrome.runtime.sendMessage({
    type: 'SET_STRENGTH',
    strength: pct / 100,
  });
});

toggleBtn.addEventListener('click', async () => {
  toggleBtn.disabled = true;
  if (!currentActive) {
    statusBox.className = 'status';
    statusBox.textContent = 'Menyiapkan model & memulai capture...';
  }
  try {
    if (currentActive) {
      const resp = await chrome.runtime.sendMessage({ type: 'STOP_CAPTURE' });
      if (resp?.ok) render(resp.state);
    } else {
      const [tab] = await chrome.tabs.query({ active: true, currentWindow: true });
      const engine = engineSelect.value;
      const backendMode = backendSelect.value;
      const delaySec = Number(delaySlider.value);
      const strength = Number(strengthSlider.value) / 100;

      const resp = await chrome.runtime.sendMessage({
        type: 'START_CAPTURE',
        tabId: tab.id,
        engine,
        backendMode,
        delaySec,
        strength,
      });
      if (resp?.ok) {
        render(resp.state);
        refreshExtensionModelLabels();
      } else {
        render({ active: false, engine, backendMode, delaySec, strength, error: resp?.error || 'Failed to start' });
      }
    }
  } finally {
    toggleBtn.disabled = false;
  }
});

refreshExtensionModelLabels();
refreshStatus(true);
setInterval(() => {
  if (currentActive) refreshStatus(false);
}, 1000);
