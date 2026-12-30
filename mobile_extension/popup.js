const $ = (id) => document.getElementById(id);
let tab = null;
let live = null; // last status from the page

const settings = () => ({ engine: $('engine').value, strength: $('strength').value / 100, syncVideo: $('sync').checked });
const send = (msg) => chrome.tabs.sendMessage(tab.id, msg).catch(() => null);

function show(s) {
  live = s;
  const on = !!(s?.active || s?.loading);
  $('toggle').textContent = on ? 'Berhenti' : 'Mulai';
  $('engine').disabled = on;
  let text = 'Putar videonya dulu, lalu ketuk Mulai.';
  if (s?.error) text = s.error;
  else if (s?.loading) text = s.text;
  else if (s?.active && s.waiting) text = 'Siap. Ketuk layar halaman sekali supaya filternya mulai. Sebelum itu suaranya masih asli.';
  else if (s?.active && s.paused) text = 'Siap. Putar videonya.';
  else if (s?.active && s.muted) text = 'Videonya sedang dibisukan. Nyalakan suaranya di pemutar video.';
  else if (s?.active && s.quiet) text = 'Tidak ada suara yang masuk dari video ini. Muat ulang halamannya, lalu coba lagi.';
  else if (s?.active) {
    text = `Jalan · beban ${Math.round(s.load * 100)}%`;
    if (s.latencyMs) text += ` · delay ${(s.latencyMs / 1000).toFixed(1)} detik`;
    if (s.load > 0.95) text = `HP tidak sanggup (beban ${Math.round(s.load * 100)}%), suara akan putus-putus. Coba mode lain.`;
    if (s.note) text += ` · ${s.note}`;
  }
  $('status').textContent = text;
  $('status').className = s?.error ? 'error' : '';
}

function change() {
  $('strengthVal').textContent = `${$('strength').value}%`;
  chrome.storage.local.set({ mobile: settings() });
  if (live?.active) send({ type: 'MOBILE_SET', ...settings() });
}

$('toggle').onclick = async () => {
  if (live?.active || live?.loading) return show(await send({ type: 'MOBILE_STOP' }));
  try {
    const target = { tabId: tab.id };
    await chrome.scripting.executeScript({ target, files: ['video-delay.js', 'mobile.js'] });
    // The light model runs with a longer delay here than on a laptop: a phone needs the room
    show(await send({ type: 'MOBILE_START', delaySec: 1.4, ...settings() }));
  } catch (_) {
    show({ error: 'Halaman ini tidak mengizinkan extension. Buka halaman videonya dulu.' });
  }
};
$('report').onclick = async () => {
  const text = JSON.stringify((await send({ type: 'MOBILE_REPORT' })) || { error: 'extension belum jalan di halaman ini' }, null, 1);
  await navigator.clipboard.writeText(text).then(() => { $('report').textContent = 'Tersalin. Tempel ke chat.'; }, () => { $('status').textContent = text; });
};
for (const id of ['engine', 'strength', 'sync']) $(id).oninput = change;

(async () => {
  const { mobile } = await chrome.storage.local.get('mobile');
  if (mobile) {
    $('engine').value = mobile.engine;
    $('strength').value = Math.round(mobile.strength * 100);
    $('strengthVal').textContent = `${$('strength').value}%`;
    $('sync').checked = mobile.syncVideo;
  }
  const wanted = Number(new URLSearchParams(location.search).get('tab')); // for tests
  tab = wanted ? await chrome.tabs.get(wanted) : (await chrome.tabs.query({ active: true, currentWindow: true }))[0];
  const poll = async () => { const s = await send({ type: 'MOBILE_STATUS' }); if (s) show(s); };
  poll();
  setInterval(poll, 700);
})();
