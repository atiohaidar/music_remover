// Injected into the page. Phones have no tabCapture, so the sound is taken from the <video> itself:
//   video -> worklet -> speakers
// One 44.1 kHz context serves every engine and stays for good, because a video can only be
// tapped once, and passing sound between two contexts drops samples.
(() => {
  if (window.__musicRemoverMobile) return;
  window.__musicRemoverMobile = true;

  const status = { active: false, loading: false, text: '', error: '', load: 0, latencyMs: 0 };
  const taps = new WeakMap(); // video -> its MediaElementAudioSourceNode
  let ctx = null;
  let run = null; // everything that belongs to the current start
  let starting = 0;

  const media = () => [...document.querySelectorAll('video, audio')].filter((m) => m.currentSrc || m.srcObject);
  const pick = () => media().sort((a, b) => (!b.paused - !a.paused)
    || b.offsetWidth * b.offsetHeight - a.offsetWidth * a.offsetHeight)[0] || null;

  // Tapping a file from another site without its permission gives silence for good, so ask first
  function whyNot(el) {
    if (el.mediaKeys) return 'Video ini berproteksi (DRM), suaranya tidak bisa diproses.';
    if (/^https?:/.test(el.currentSrc) && new URL(el.currentSrc).origin !== location.origin && !el.crossOrigin) {
      return 'Situs ini menyimpan videonya di alamat lain dan memblokir suaranya diambil.';
    }
    return '';
  }

  function tap(el) {
    let node = taps.get(el);
    if (!node) {
      try {
        node = ctx.createMediaElementSource(el);
      } catch (_) {
        throw new Error('Suara video ini sudah dipakai oleh halamannya sendiri. Muat ulang halaman lalu coba lagi.');
      }
      taps.set(el, node);
      node.connect(ctx.destination);
    }
    return node;
  }

  // Browsers only let sound start after a touch on the page itself
  function wake() {
    if (ctx?.state === 'suspended') ctx.resume().catch(() => { });
  }
  for (const type of ['pointerup', 'touchend', 'keydown']) window.addEventListener(type, wake, { capture: true, passive: true });

  function openEngine() {
    return new Promise((resolve, reject) => {
      const frame = document.createElement('iframe');
      frame.style.cssText = 'position:fixed;width:1px;height:1px;left:-9px;top:-9px;border:0;opacity:0;pointer-events:none';
      frame.src = chrome.runtime.getURL('engine.html');
      const timer = setTimeout(() => { frame.remove(); reject(new Error('Halaman ini memblokir mesinnya.')); }, 10000);
      frame.onload = () => {
        clearTimeout(timer);
        const { port1, port2 } = new MessageChannel();
        frame.contentWindow.postMessage('music-remover-port', new URL(frame.src).origin, [port2]);
        resolve({ frame, port: port1 });
      };
      (document.body || document.documentElement).append(frame);
    });
  }

  function initEngine(port, options) {
    return new Promise((resolve, reject) => {
      port.onmessage = ({ data }) => {
        if (data.type === 'INIT_DONE') resolve(data.format);
        else if (data.type === 'STATUS') status.text = data.statusText;
        else if (data.type === 'ERROR') reject(new Error(data.error));
      };
      port.postMessage({ type: 'INIT', backendMode: 'wasm', ...options });
    });
  }

  function follow(mine) {
    const el = pick();
    if (!el || el === mine.el || whyNot(el)) return;
    const node = tap(el); // throws before anything is changed
    release(mine);
    mine.el = el;
    node.disconnect();
    node.connect(mine.node);
  }

  function release(mine) {
    if (!mine.el) return;
    const node = taps.get(mine.el);
    node.disconnect();
    node.connect(ctx.destination); // the original sound comes back
    mine.el = null;
  }

  async function start({ engine, delaySec, strength, syncVideo }) {
    stop();
    const turn = ++starting;
    Object.assign(status, { loading: true, error: '', text: 'Menyiapkan model...' });
    const mine = { el: null };
    try {
      const el = pick();
      if (!el) throw new Error('Tidak ada video di halaman ini. Putar videonya dulu.');
      const problem = whyNot(el);
      if (problem) throw new Error(problem);

      Object.assign(mine, await openEngine());
      const format = await initEngine(mine.port, { engine, delaySec });
      if (turn !== starting) { close(mine); return; }

      ctx ||= new AudioContext({ latencyHint: 'balanced', sampleRate: 44100 });
      await ctx.audioWorklet.addModule(chrome.runtime.getURL('processor.worklet.js'));
      if (turn !== starting) { close(mine); return; }
      mine.node = new AudioWorkletNode(ctx, 'music-remover-worklet-processor', {
        numberOfInputs: 1, numberOfOutputs: 1, outputChannelCount: [2], processorOptions: { ...format, strength },
      });
      mine.node.connect(ctx.destination);
      mine.syncVideo = syncVideo;
      connect(mine, format);
      follow(mine);
      run = mine;
      wake();
      mine.timer = setInterval(() => {
        try { follow(mine); } catch (err) { status.error = err.message; }
      }, 1000);
      Object.assign(status, { active: true, loading: false, text: '', load: 0 });
    } catch (err) {
      if (mine.port) close(mine);
      if (turn === starting) Object.assign(status, { active: false, loading: false, error: err.message || String(err) });
    }
  }

  function connect(mine, format) {
    const queue = [];
    const hopMs = (1000 * format.hopSamples) / format.modelRate;
    let busy = false;
    let sentAt = 0;
    const next = () => {
      if (busy || !queue.length) return;
      busy = true;
      sentAt = performance.now();
      const channels = queue.shift();
      mine.port.postMessage({ type: 'HOP', channels }, channels.map((x) => x.buffer));
    };
    mine.port.onmessage = ({ data }) => {
      if (data.type === 'ENHANCED_HOP') {
        busy = false;
        const load = (performance.now() - sentAt) / hopMs;
        status.load += (status.load ? 0.1 : 1) * (load - status.load);
        mine.node.port.postMessage(data, [...data.wet, ...data.dry].map((x) => x.buffer));
        next();
      } else if (data.type === 'ERROR') {
        busy = false;
        status.error = data.error;
        next();
      }
    };
    mine.node.port.onmessage = ({ data }) => {
      if (data.type === 'LATENCY') {
        const route = (ctx.outputLatency || ctx.baseLatency || 0) + 0.02;
        status.latencyMs = Math.round((data.seconds + route) * 1000);
        window.__musicRemoverSetVideoDelay?.(mine.syncVideo ? status.latencyMs : 0);
      } else if (data.type === 'INPUT_HOP') {
        while (queue.length >= (format.stepwise ? 8 : 2)) { // never let a backlog grow
          queue.shift();
          mine.node.port.postMessage({ type: 'DROPPED' });
        }
        queue.push(data.channels);
        next();
      }
    };
  }

  function close(mine) {
    clearInterval(mine.timer);
    if (ctx) release(mine);
    mine.port.onmessage = null;
    mine.port.close();
    mine.frame.remove();
    if (mine.node) {
      mine.node.port.onmessage = null;
      mine.node.disconnect();
    }
  }

  function stop() {
    starting++;
    if (run) close(run);
    run = null;
    window.__musicRemoverSetVideoDelay?.(0);
    Object.assign(status, { active: false, loading: false, text: '', error: '', latencyMs: 0 });
  }

  chrome.runtime.onMessage.addListener((msg, _sender, reply) => {
    if (msg.type === 'MOBILE_START') start(msg);
    else if (msg.type === 'MOBILE_STOP') stop();
    else if (msg.type === 'MOBILE_SET' && run) {
      run.node.port.postMessage({ type: 'SET_STRENGTH', strength: msg.strength });
      run.syncVideo = msg.syncVideo;
      window.__musicRemoverSetVideoDelay?.(msg.syncVideo ? status.latencyMs : 0);
    } else if (!msg.type?.startsWith('MOBILE_')) return;
    const waiting = run && ctx.state === 'suspended';
    reply({ ...status, waiting: !!waiting, hasMedia: media().length > 0 });
  });
})();
