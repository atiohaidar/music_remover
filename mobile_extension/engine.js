// Lives in a hidden frame inside the page. A page may not start this extension's worker itself,
// but an extension frame may. It only passes messages between the page's port and the worker.
window.addEventListener('message', (e) => {
  if (e.source !== window.parent || e.data !== 'music-remover-port' || !e.ports[0]) return;
  const port = e.ports[0];
  const worker = new Worker('worker.js');
  const buffers = (m) => [...(m.wet || []), ...(m.dry || []), ...(m.channels || [])].map((x) => x.buffer);
  worker.onmessage = ({ data }) => port.postMessage(data, buffers(data));
  worker.onerror = (err) => port.postMessage({ type: 'ERROR', error: err.message || 'Mesin gagal dimuat' });
  port.onmessage = ({ data }) => {
    if (data.type === 'INIT') data.baseExtensionUrl = chrome.runtime.getURL('');
    worker.postMessage(data, buffers(data));
  };
}, { once: true });
