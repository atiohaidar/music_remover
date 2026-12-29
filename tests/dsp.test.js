// node --test tests/*.test.js
const test = require('node:test');
const assert = require('node:assert');
const { FFT, StreamSeparator } = require('../chrome_extension/dsp.js');

const noise = (n, seed = 1) => {
  let s = seed;
  return Float32Array.from({ length: n }, () => ((s = (s * 16807) % 2147483647) / 2147483647 - 0.5));
};
const maxDiff = (a, b) => a.reduce((m, x, i) => Math.max(m, Math.abs(x - b[i])), 0);

for (const n of [60, 512]) {
  test(`FFT ${n} matches the DFT definition`, () => {
    const re = noise(n, 3), im = noise(n, 5), r = re.slice(), i = im.slice();
    new FFT(n).transform(r, i);
    for (let k = 0; k < n; k++) {
      let a = 0, b = 0;
      for (let t = 0; t < n; t++) {
        const w = (-2 * Math.PI * k * t) / n;
        a += re[t] * Math.cos(w) - im[t] * Math.sin(w);
        b += re[t] * Math.sin(w) + im[t] * Math.cos(w);
      }
      assert.ok(Math.abs(a - r[k]) < 1e-3 && Math.abs(b - i[k]) < 1e-3, `bin ${k}`);
    }
  });
}

for (const n of [4096, 6144, 7680]) {
  test(`FFT ${n} round trip`, () => {
    const re = noise(n, 7), im = noise(n, 9), r = re.slice(), i = im.slice();
    const fft = new FFT(n);
    fft.transform(r, i);
    fft.transform(i, r);
    assert.ok(maxDiff(r.map((x) => x / n), re) < 1e-5);
    assert.ok(maxDiff(i.map((x) => x / n), im) < 1e-5);
  });
}

const CONFIGS = {
  mask: { kind: 'mask', nFft: 4096, dimF: 1024, frames: 128 },
  complex6144: { kind: 'complex', nFft: 6144, dimF: 3073, frames: 256 },
  complex7680: { kind: 'complex', nFft: 7680, dimF: 3841, frames: 256 },
};
for (const [name, cfg] of Object.entries(CONFIGS)) {
  test(`${name}: a pass-through model returns the stereo input, in step with dry`, async () => {
    const sep = new StreamSeparator(cfg, 1.5);
    const n = sep.hopSamples, hops = 4;
    const L = noise(n * hops, 11), R = noise(n * hops, 13);
    const run = async (x) => (cfg.kind === 'mask' ? new Float32Array(x.length).fill(1) : x);
    const latency = (sep.lookahead + 2) * 1024;
    for (let h = 0; h < hops; h++) {
      const o = await sep.push(L.slice(h * n, (h + 1) * n), R.slice(h * n, (h + 1) * n), run);
      assert.ok(maxDiff(o.wet[0], o.dry[0]) < 1e-4, `left hop ${h}: ${maxDiff(o.wet[0], o.dry[0])}`);
      assert.ok(maxDiff(o.wet[1], o.dry[1]) < 1e-4, `right hop ${h}`);
      if (h > 0) assert.ok(maxDiff(o.dry[0], L.slice(h * n - latency, (h + 1) * n - latency)) === 0);
    }
  });
}

test('silence never runs the model', async () => {
  const sep = new StreamSeparator(CONFIGS.mask, 2);
  const z = new Float32Array(sep.hopSamples);
  const o = await sep.push(z, z, async () => assert.fail('model ran on silence'));
  assert.ok(o.silent && o.wet[0].every((x) => x === 0));
});
