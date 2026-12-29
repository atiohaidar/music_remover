// Automatic mode of worker.js with a fake onnxruntime whose speed the test sets.
const test = require('node:test');
const assert = require('node:assert');
const fs = require('node:fs');
const path = require('node:path');
const vm = require('node:vm');

const EXT = path.join(__dirname, '..', 'chrome_extension');

// msFor(frames) is how long one run of the clean model takes, kimFor the same for the best one
async function start(msFor, kimFor = () => 9999, delaySec = 0.65) {
  let clock = 0;
  let reply;
  const self = { postMessage: (d) => { if (d.type !== 'STATS') reply(d); } };
  const session = (file) => ({
    inputNames: ['in'],
    outputNames: ['out'],
    run: async (feeds) => {
      const { data, dims } = feeds.in;
      if (file.includes('mdx')) clock += msFor(dims[3]);
      if (file.includes('Kim')) clock += kimFor(dims[3]);
      return { out: { data: new Float32Array(data.length), dims, dispose() { } } };
    },
    release: async () => { },
  });
  const ctx = {
    self,
    ort: {
      Tensor: class { constructor(type, data, dims) { Object.assign(this, { data, dims }); } dispose() { } },
      env: { wasm: {}, webgpu: {} },
      InferenceSession: { create: async (file) => session(String(file)) },
    },
    importScripts() { },
    fetch: async () => ({ ok: true }),
    navigator: { gpu: { requestAdapter: async () => ({}) } },
    performance: { now: () => clock },
    console,
  };
  vm.createContext(ctx);
  for (const f of ['dsp.js', 'worker.js']) vm.runInContext(fs.readFileSync(path.join(EXT, f), 'utf8'), ctx);
  const done = await new Promise((ok) => {
    reply = ok;
    self.onmessage({ data: { type: 'INIT', baseExtensionUrl: 'x/', engine: 'auto', backendMode: 'webgpu', delaySec } });
  });
  assert.strictEqual(done.type, 'INIT_DONE', done.error);
  return { engine: done.engine, hop: done.format.hopSamples / 1024 };
}

test('a fast GPU gets the clean model at the short delay', async () => {
  assert.deepStrictEqual(await start(() => 100), { engine: 'mdxlite', hop: 22 });
});

test('a GPU with lots of room gets the best model', async () => {
  assert.deepStrictEqual(await start(() => 50, () => 300), { engine: 'kimvocal_fp16', hop: 54 });
});

test('the clean model comes back when the best one is too slow or fails', async () => {
  assert.deepStrictEqual(await start(() => 50, () => 900), { engine: 'mdxlite', hop: 22 });
  assert.deepStrictEqual(await start(() => 50, () => { throw new Error('out of memory'); }), { engine: 'mdxlite', hop: 22 });
});

test('a middling GPU keeps the clean model with a longer delay', async () => {
  // 300 ms for 0.51 s of audio is too much, 500 ms for 1.25 s is fine
  assert.deepStrictEqual(await start((frames) => (frames > 32 ? 500 : 300)), { engine: 'mdxlite', hop: 54 });
});

test('a slow GPU gets the light model at the delay that was asked for', async () => {
  assert.deepStrictEqual(await start((frames) => frames * 50), { engine: 'spleeter', hop: 22 });
});
