// Injected into the tab. The separated sound arrives late, so the picture waits for it: recent
// video frames are kept on the GPU and shown on a canvas right above the video.
(() => {
  if (window.__musicRemoverVideoDelay) return;
  window.__musicRemoverVideoDelay = true;

  const MIN_DELAY_MS = 90; // below this nobody notices
  const MIN_FRAME_GAP_MS = 28; // about 30 pictures a second is enough, and halves the memory at 60
  const MAX_HEIGHT = 720;

  let delayMs = 0;
  let video = null;
  let canvas = null;
  let context = null;
  let frames = []; // { at, bitmap }, oldest first
  let lastGrab = 0;
  let session = 0; // stale callbacks compare against this
  let scan = 0;

  const largestVideo = () => [...document.querySelectorAll('video')]
    .filter((v) => v.readyState >= 2 && !v.mediaKeys && v.offsetWidth * v.offsetHeight > 20000)
    .sort((a, b) => b.offsetWidth * b.offsetHeight - a.offsetWidth * a.offsetHeight)[0] || null;

  function detach() {
    session++;
    frames.forEach((f) => f.bitmap.close());
    frames = [];
    canvas?.remove();
    canvas = null;
    video = null;
  }

  function attach(target) {
    detach();
    video = target;
    canvas = document.createElement('canvas');
    canvas.dataset.musicRemover = 'delayed-picture';
    canvas.style.cssText = 'position:absolute;pointer-events:none;margin:0;display:none';
    context = canvas.getContext('bitmaprenderer');
    video.after(canvas);
    const mine = session;
    video.requestVideoFrameCallback((now, meta) => grab(mine, now, meta));
    requestAnimationFrame(() => show(mine));
  }

  async function grab(mine, now, meta) {
    if (mine !== session) return;
    video.requestVideoFrameCallback((n, m) => grab(mine, n, m));
    const at = meta.expectedDisplayTime || now;
    if (at - lastGrab < MIN_FRAME_GAP_MS && at >= lastGrab) return;
    lastGrab = at;
    try {
      const scale = Math.min(1, MAX_HEIGHT / video.videoHeight);
      const bitmap = await createImageBitmap(video, {
        resizeWidth: Math.round(video.videoWidth * scale),
        resizeHeight: Math.round(video.videoHeight * scale),
        resizeQuality: 'medium',
      });
      if (mine === session) frames.push({ at, bitmap });
      else bitmap.close();
    } catch (_) { } // no picture yet
  }

  function show(mine) {
    if (mine !== session) return;
    requestAnimationFrame(() => show(mine));
    const due = performance.now() - delayMs;
    let next = null;
    while (frames.length && frames[0].at <= due) {
      next?.bitmap.close();
      next = frames.shift();
    }
    if (!next) return;
    context.transferFromImageBitmap(next.bitmap);
    place();
  }

  function place() {
    const s = getComputedStyle(video);
    Object.assign(canvas.style, {
      display: 'block',
      left: `${video.offsetLeft}px`,
      top: `${video.offsetTop}px`,
      width: `${video.offsetWidth}px`,
      height: `${video.offsetHeight}px`,
      objectFit: s.objectFit,
      objectPosition: s.objectPosition,
      transform: s.transform,
      transformOrigin: s.transformOrigin,
      borderRadius: s.borderRadius,
      zIndex: s.zIndex,
    });
  }

  function update() {
    if (delayMs < MIN_DELAY_MS) {
      detach();
      return;
    }
    const target = largestVideo();
    if (target !== video || (canvas && !canvas.isConnected)) {
      if (target) attach(target);
      else detach();
    }
  }

  function setDelay(ms) {
    delayMs = ms;
    clearInterval(scan);
    if (delayMs >= MIN_DELAY_MS) scan = setInterval(update, 1000); // players swap their <video>
    update();
  }

  window.__musicRemoverSetVideoDelay = setDelay; // the mobile extension runs in this same world
  chrome.runtime.onMessage.addListener((msg) => {
    if (msg.type === 'VIDEO_DELAY') setDelay(msg.ms);
  });
})();
