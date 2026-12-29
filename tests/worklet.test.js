// node --test tests/*.test.js
const test = require('node:test');
const assert = require('node:assert');
const fs = require('node:fs');
const vm = require('node:vm');

const SOURCE = fs.readFileSync(`${__dirname}/../chrome_extension/processor.worklet.js`, 'utf8');

function load(sampleRate, options) {
  let Processor;
  class Base { constructor() { this.port = { sent: [], postMessage(m) { this.sent.push(m); } }; } }
  vm.runInNewContext(SOURCE, {
    sampleRate, AudioWorkletProcessor: Base, registerProcessor: (_, P) => { Processor = P; },
    Float32Array, Math,
  });
  return new Processor({ processorOptions: options });
}

// Plays `seconds` of audio; the fake worker answers each hop after delayBlocks(hopIndex) blocks.
function play(node, signal, seconds, sampleRate, delayBlocks, wetGain = 0) {
  const out = [[], []];
  const due = [];
  let hop = 0;
  for (let b = 0; b < (seconds * sampleRate) / 128; b++) {
    while (due.length && due[0].at <= b) node.port.onmessage({ data: due.shift().msg });
    const input = signal(b);
    const o = [new Float32Array(128), new Float32Array(128)];
    node.process([input], [o]);
    o.forEach((x, c) => out[c].push(...x));
    for (const m of node.port.sent.splice(0)) {
      if (m.type === 'LATENCY') node.latency = m.seconds;
      if (m.type !== 'INPUT_HOP') continue;
      const dry = m.channels.filter((c) => c.length).map((c) => c.slice());
      due.push({ at: b + delayBlocks(hop++), msg: { type: 'ENHANCED_HOP', wet: dry.map((c) => c.map((x) => x * wetGain)), dry } });
    }
  }
  return out;
}

const SR = 44100;
const SEPARATOR = { stepwise: false, modelRate: SR, hopSamples: 32768, lagSamples: 0 };
const tone = (c) => (b) => c.map((f) => Float32Array.from({ length: 128 }, (_, i) => 0.5 * Math.sin((2 * Math.PI * f * (b * 128 + i)) / SR)));

test('stereo stays intact and gapless with uneven inference times', () => {
  const node = load(SR, { ...SEPARATOR, strength: 0 });
  const out = play(node, tone([300, 500]), 6, SR, (h) => (h % 2 ? 50 : 10));
  const start = out[0].findIndex((x) => x !== 0);
  const lag = start - 1; // the tone's first sample is 0
  assert.ok(Math.abs(node.latency * SR - lag) < 200, `reported ${node.latency * SR}, real ${lag}`);
  for (const [c, f] of [[0, 300], [1, 500]]) {
    for (let i = start + 300; i < out[0].length; i++) {
      const want = 0.5 * Math.sin((2 * Math.PI * f * (i - lag)) / SR);
      assert.ok(Math.abs(out[c][i] - want) < 1e-4, `channel ${c} sample ${i}`);
    }
  }
});

test('after a late hop the safety margin grows until playback is gapless again', () => {
  const node = load(SR, { ...SEPARATOR, strength: 0 });
  const out = play(node, tone([300, 300]), 12, SR, (h) => (h % 2 ? 110 : 10))[0];
  const zeroRun = (x) => {
    let run = 0, longest = 0;
    for (const v of x) { run = v === 0 ? run + 1 : 0; longest = Math.max(longest, run); }
    return longest;
  };
  assert.ok(zeroRun(out.slice(SR)) > 1000, 'the late hop is audible once');
  assert.ok(zeroRun(out.slice(SR * 6)) < 4, 'and then never again');
});

test('strength 100% plays only the separated audio', () => {
  const node = load(SR, { ...SEPARATOR, strength: 1 });
  assert.ok(play(node, tone([300, 300]), 3, SR, () => 5)[0].every((x) => x === 0));
});

test('a paused tab (no input channels) drains and then stays quiet', () => {
  const node = load(SR, { ...SEPARATOR, strength: 0 });
  const t = tone([300, 300]);
  const out = play(node, (b) => (b < 344 ? t(b) : []), 5, SR, () => 5)[0];
  assert.ok(Math.max(...out.slice(SR * 1.5, SR * 1.7)) > 0.4);
  assert.ok(out.slice(SR * 3).every((x) => x === 0));
});

test('48 kHz stepwise speech path passes audio straight through within 60 ms', () => {
  const node = load(48000, { stepwise: true, modelRate: 48000, hopSamples: 480, lagSamples: 0, strength: 0 });
  const wave = (b) => [Float32Array.from({ length: 128 }, (_, i) => 0.5 * Math.sin((2 * Math.PI * 300 * (b * 128 + i)) / 48000))];
  const out = play(node, wave, 2, 48000, () => 2)[0];
  const lag = Math.round(node.latency * 48000);
  assert.ok(lag < 48000 * 0.06, `latency ${lag}`);
  let worst = 0;
  for (let i = 20000; i < out.length; i++) worst = Math.max(worst, Math.abs(out[i] - 0.5 * Math.sin((2 * Math.PI * 300 * (i - lag)) / 48000)));
  assert.ok(worst < 0.03, `error ${worst}`);
});

test('48 kHz engine in a 44.1 kHz context keeps tone, level and timing', () => {
  const node = load(SR, { stepwise: true, modelRate: 48000, hopSamples: 480, lagSamples: 0, strength: 0 });
  const wave = (b) => [Float32Array.from({ length: 128 }, (_, i) => 0.5 * Math.sin((2 * Math.PI * 1000 * (b * 128 + i)) / SR))];
  const out = play(node, wave, 4, SR, () => 2)[0];
  const lag = node.latency * SR;
  assert.ok(lag < SR * 0.06, `latency ${lag}`);
  let best = 1;
  for (let d = -20; d <= 20; d += 0.25) {
    let worst = 0;
    for (let i = 20000; i < out.length; i++) worst = Math.max(worst, Math.abs(out[i] - 0.5 * Math.sin((2 * Math.PI * 1000 * (i - lag + d)) / SR)));
    best = Math.min(best, worst);
  }
  assert.ok(best < 0.02, `error ${best}`); // any skipped sample over 4 s would show here
});

test('gtcrn path resamples 48 kHz without drifting', () => {
  const node = load(48000, { stepwise: true, modelRate: 16000, hopSamples: 256, lagSamples: 256, strength: 0 });
  const out = play(node, (b) => [Float32Array.from({ length: 128 }, (_, i) => 0.5 * Math.sin((2 * Math.PI * 300 * (b * 128 + i)) / 48000))], 4, 48000, () => 2)[0];
  const tail = out.slice(48000);
  let gap = 0;
  let longest = 0;
  for (const x of tail) { gap = Math.abs(x) < 1e-6 ? gap + 1 : 0; longest = Math.max(longest, gap); }
  assert.ok(longest < 4, `gap of ${longest} samples`);
  assert.ok(tail.some((x) => x > 0.45));
});
