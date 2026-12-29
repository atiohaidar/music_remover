// Signal processing shared by the worker: a mixed-radix FFT and a streaming stereo separator.
// No browser APIs in here, so it also runs under Node for tests.

// ===================== Mixed-radix FFT (Stockham, radix 2/3/4/5) =====================
class FFT {
  constructor(n) {
    this.n = n;
    this.stages = [];
    let rest = n;
    for (const r of [4, 2, 3, 5]) {
      while (rest % r === 0) {
        this.stages.push(r);
        rest /= r;
      }
    }
    if (rest !== 1) throw new Error(`Unsupported FFT size ${n}`);
    this.cos = new Float64Array(n);
    this.sin = new Float64Array(n);
    for (let i = 0; i < n; i++) {
      this.cos[i] = Math.cos((2 * Math.PI * i) / n);
      this.sin[i] = -Math.sin((2 * Math.PI * i) / n);
    }
    this.tmpRe = new Float32Array(n);
    this.tmpIm = new Float32Array(n);
  }

  // In place, unscaled. The inverse is transform(im, re).
  transform(re, im) {
    const { cos, sin } = this;
    let xr = re, xi = im, yr = this.tmpRe, yi = this.tmpIm;
    let len = this.n;
    let s = 1;
    for (const r of this.stages) {
      const m = len / r;
      for (let p = 0; p < m; p++) {
        const t = p * s;
        const c1 = cos[t], s1 = sin[t];
        const inBase = s * p;
        const outBase = s * r * p;
        const jump = s * m;
        if (r === 4) {
          const c2 = cos[2 * t], s2 = sin[2 * t], c3 = cos[3 * t], s3 = sin[3 * t];
          for (let q = 0; q < s; q++) {
            const i0 = inBase + q, i1 = i0 + jump, i2 = i1 + jump, i3 = i2 + jump;
            const ar = xr[i0] + xr[i2], ai = xi[i0] + xi[i2];
            const br = xr[i0] - xr[i2], bi = xi[i0] - xi[i2];
            const cr = xr[i1] + xr[i3], ci = xi[i1] + xi[i3];
            const dr = xi[i1] - xi[i3], di = xr[i3] - xr[i1]; // -i * (x1 - x3)
            const o0 = outBase + q, o1 = o0 + s, o2 = o1 + s, o3 = o2 + s;
            yr[o0] = ar + cr; yi[o0] = ai + ci;
            const e1r = br + dr, e1i = bi + di;
            const e2r = ar - cr, e2i = ai - ci;
            const e3r = br - dr, e3i = bi - di;
            yr[o1] = e1r * c1 - e1i * s1; yi[o1] = e1r * s1 + e1i * c1;
            yr[o2] = e2r * c2 - e2i * s2; yi[o2] = e2r * s2 + e2i * c2;
            yr[o3] = e3r * c3 - e3i * s3; yi[o3] = e3r * s3 + e3i * c3;
          }
        } else if (r === 2) {
          for (let q = 0; q < s; q++) {
            const i0 = inBase + q, i1 = i0 + jump;
            const o0 = outBase + q, o1 = o0 + s;
            const dr = xr[i0] - xr[i1], di = xi[i0] - xi[i1];
            yr[o0] = xr[i0] + xr[i1]; yi[o0] = xi[i0] + xi[i1];
            yr[o1] = dr * c1 - di * s1; yi[o1] = dr * s1 + di * c1;
          }
        } else {
          // Radix 3 and 5: direct small DFT
          const step = this.n / r;
          for (let q = 0; q < s; q++) {
            for (let k = 0; k < r; k++) {
              let sr = 0, si = 0;
              for (let j = 0; j < r; j++) {
                const w = ((j * k) % r) * step;
                const a = xr[inBase + q + j * jump], b = xi[inBase + q + j * jump];
                sr += a * cos[w] - b * sin[w];
                si += a * sin[w] + b * cos[w];
              }
              const o = outBase + q + k * s;
              const tk = k * t;
              yr[o] = sr * cos[tk] - si * sin[tk];
              yi[o] = sr * sin[tk] + si * cos[tk];
            }
          }
        }
      }
      len = m;
      s *= r;
      let swap = xr; xr = yr; yr = swap;
      swap = xi; xi = yi; yi = swap;
    }
    if (xr !== re) {
      re.set(xr);
      im.set(xi);
    }
  }
}

// ===================== Streaming stereo separator =====================
// Every push of `hopSamples` new stereo samples returns `hopSamples` of separated audio plus
// the original audio for exactly the same moment, so dry/wet mixing never echoes.
//
// config: {
//   kind: 'mask' | 'complex',   what the model returns
//   nFft, dimF, frames,         model geometry (STFT hop is always 1024)
//   compensate,                 output gain for MDX models
//   lookahead,                  frames the model sees after the emitted part
//   frameStep,                  set when the model accepts any multiple of this many frames:
//                               the window then shrinks to what the delay needs, up to `frames`
// }
const STFT_HOP = 1024;
const FADE_FRAMES = 2; // crossfade between consecutive windows
const PAST_FRAMES = 4; // least context before the emitted part
const SILENCE_PEAK = 1e-4; // -80 dBFS

// While someone is singing or talking, this much of the original stays in, to fill the small holes
// models cut into the voice. The light mask model gets none: enough to help it is also
// enough to hear the music come back with every word.
const VOICE_FLOOR = { mask: 0, complex: 0.02 };

// Frames where the voice is below 10% of the mix are leakage and are turned down to this gain;
// from 30% up they are left alone.
const GATE_GAIN = 0.1;

class StreamSeparator {
  constructor(config, delaySec, sampleRate = 44100) {
    Object.assign(this, { compensate: 1, lookahead: 12 }, config);
    const { nFft, lookahead } = this;
    const around = lookahead + FADE_FRAMES + PAST_FRAMES;
    const wanted = Math.round((delaySec * sampleRate) / STFT_HOP) - lookahead - FADE_FRAMES;
    this.hopFrames = Math.max(12, Math.min(this.frames - around, wanted));
    if (this.frameStep) {
      this.frames = Math.ceil((this.hopFrames + around) / this.frameStep) * this.frameStep;
    }
    const { frames } = this;
    this.hopSamples = this.hopFrames * STFT_HOP;
    this.lagSamples = (lookahead + FADE_FRAMES) * STFT_HOP; // output trails input by this much
    this.bins = nFft / 2 + 1;
    this.fft = new FFT(nFft);
    this.re = new Float32Array(nFft);
    this.im = new Float32Array(nFft);
    this.window = new Float32Array(nFft);
    for (let i = 0; i < nFft; i++) this.window[i] = 0.5 - 0.5 * Math.cos((2 * Math.PI * i) / nFft);

    // Spectrogram history, frame-major: [Lre, Lim, Rre, Rim] per frame
    this.spec = [0, 1, 2, 3].map(() => new Float32Array(frames * this.bins));
    this.edgeFrames = Math.ceil(nFft / 2 / STFT_HOP); // frames that saw padding, redone next time
    this.histLen = (this.hopFrames + lookahead + FADE_FRAMES + 2 * this.edgeFrames + 2) * STFT_HOP + nFft;
    this.hist = [new Float32Array(this.histLen), new Float32Array(this.histLen)];

    this.synthLen = (this.hopFrames + FADE_FRAMES) * STFT_HOP;
    this.fadeLen = FADE_FRAMES * STFT_HOP;
    this.tail = [new Float32Array(this.fadeLen), new Float32Array(this.fadeLen)];
    this.input = new Float32Array((this.kind === 'mask' ? 2 : 4) * this.dimF * frames);
    this.inputDims = this.kind === 'mask' ? [1, 2, frames, this.dimF] : [1, 4, this.dimF, frames];
  }

  // run: async (Float32Array input, dims) => Float32Array output. Not called when nothing is audible.
  async push(left, right, run) {
    this._append(left, right);
    this._analyse();

    const start = this.histLen - this.lookahead * STFT_HOP - this.synthLen;
    const silent = this._isSilent(start, start + this.synthLen);
    let wet;
    if (silent) {
      wet = [new Float32Array(this.synthLen), new Float32Array(this.synthLen)];
    } else {
      this._fillInput();
      wet = this._synthesise(await run(this.input, this.inputDims));
    }

    const out = { wet: [], dry: [], silent };
    for (let c = 0; c < 2; c++) {
      const w = wet[c];
      const tail = this.tail[c];
      for (let i = 0; i < this.fadeLen; i++) {
        const g = (i + 0.5) / this.fadeLen;
        w[i] = w[i] * g + tail[i] * (1 - g);
      }
      tail.set(w.subarray(this.hopSamples));
      out.wet.push(w.slice(0, this.hopSamples));
      out.dry.push(this.hist[c].slice(start, start + this.hopSamples));
    }
    return out;
  }

  _append(left, right) {
    const n = this.hopSamples;
    [left, right].forEach((x, c) => {
      this.hist[c].copyWithin(0, n);
      this.hist[c].set(x, this.histLen - n);
    });
  }

  _isSilent(from, to) {
    for (const h of this.hist) {
      for (let i = from; i < to; i++) {
        if (h[i] > SILENCE_PEAK || h[i] < -SILENCE_PEAK) return false;
      }
    }
    return true;
  }

  // Frame f is centred on sample (f - frames + 1) * STFT_HOP counted from the newest sample.
  _analyse() {
    const { nFft, bins, frames, re, im, window, histLen } = this;
    const [L, R] = this.hist;
    const [lr, li, rr, ri] = this.spec;
    for (const s of this.spec) s.copyWithin(0, this.hopFrames * bins);
    const first = Math.max(0, frames - this.hopFrames - this.edgeFrames);
    for (let f = first; f < frames; f++) {
      const begin = histLen + (f - frames + 1) * STFT_HOP - nFft / 2;
      for (let i = 0; i < nFft; i++) {
        const p = begin + i;
        const inside = p >= 0 && p < histLen;
        re[i] = inside ? L[p] * window[i] : 0;
        im[i] = inside ? R[p] * window[i] : 0;
      }
      // One complex FFT carries both real channels
      this.fft.transform(re, im);
      const o = f * bins;
      for (let k = 0; k < bins; k++) {
        const m = k === 0 ? 0 : nFft - k;
        lr[o + k] = 0.5 * (re[k] + re[m]);
        li[o + k] = 0.5 * (im[k] - im[m]);
        rr[o + k] = 0.5 * (im[k] + im[m]);
        ri[o + k] = 0.5 * (re[m] - re[k]);
      }
    }
  }

  _fillInput() {
    const { bins, dimF, frames, input } = this;
    if (this.kind === 'mask') {
      for (let c = 0; c < 2; c++) {
        const a = this.spec[2 * c], b = this.spec[2 * c + 1];
        for (let f = 0; f < frames; f++) {
          const src = f * bins, dst = (c * frames + f) * dimF;
          for (let k = 0; k < dimF; k++) {
            const x = a[src + k], y = b[src + k];
            input[dst + k] = Math.sqrt(x * x + y * y);
          }
        }
      }
    } else {
      for (let c = 0; c < 4; c++) {
        const a = this.spec[c], base = c * dimF * frames;
        for (let f = 0; f < frames; f++) {
          const src = f * bins;
          for (let k = 0; k < dimF; k++) input[base + k * frames + f] = a[src + k];
        }
      }
    }
  }

  // How much of frame f is voice, 0 to 1, judged over its neighbours so it never flickers.
  _measureVoice(output) {
    const { bins, dimF, frames } = this;
    const [lr, li, rr, ri] = this.spec;
    const plane = dimF * frames;
    const raw = new Float32Array(frames);
    for (let f = 0; f < frames; f++) {
      let mix = 1e-9, voice = 0;
      const src = f * bins;
      for (let k = 4; k < dimF; k++) {
        const el = lr[src + k] ** 2 + li[src + k] ** 2;
        const er = rr[src + k] ** 2 + ri[src + k] ** 2;
        mix += el + er;
        if (this.kind === 'mask') {
          voice += el * output[f * dimF + k] ** 2 + er * output[(frames + f) * dimF + k] ** 2;
        } else {
          const i = k * frames + f;
          voice += output[i] ** 2 + output[plane + i] ** 2 + output[2 * plane + i] ** 2 + output[3 * plane + i] ** 2;
        }
      }
      raw[f] = Math.sqrt(voice / mix);
    }
    // Below 5% of the mix it is leakage, above 25% it is clearly a voice
    const level = raw.map((_, f) => {
      let sum = 0, n = 0;
      for (let j = Math.max(0, f - 2); j <= Math.min(frames - 1, f + 2); j++) { sum += raw[j]; n++; }
      return sum / n;
    });
    this.voice = level.map((x) => Math.max(0, Math.min(1, (x - 0.05) / 0.2)));
    this.gate = level.map((x) => {
      const t = Math.max(0, Math.min(1, (x - 0.1) / 0.2));
      return GATE_GAIN + (1 - GATE_GAIN) * t * t * (3 - 2 * t);
    });
  }

  // Writes the separated spectrum of frame f into re/im as L + iR, ready for the inverse FFT.
  _loadFrame(output, f) {
    const { bins, dimF, frames, nFft, re, im } = this;
    const [lr, li, rr, ri] = this.spec;
    const src = f * bins;
    const isMask = this.kind === 'mask';
    const voice = this.voice[f], gate = this.gate[f];
    const floor = VOICE_FLOOR[this.kind] * voice;
    // The model's mask is v^2 / (v^2 + a^2). With a voice present v / (v + a) is gentler and
    // closer to the real voice; without one the harder mask keeps the music out.
    const soften = (m) => {
      const v = Math.sqrt(Math.max(0, m)), a = Math.sqrt(Math.max(0, 1 - m));
      const g = m + voice * (v / (v + a) - m);
      return g + floor * (1 - g);
    };
    let topL = 0, topR = 0;
    if (isMask) {
      // The model stops at 11 kHz: carry its decision just below that upwards
      const n = 128;
      for (let k = dimF - n; k < dimF; k++) {
        topL += output[f * dimF + k] / n;
        topR += output[(frames + f) * dimF + k] / n;
      }
      topL = soften(topL);
      topR = soften(topR);
    }
    for (let k = 0; k < bins; k++) {
      let a = 0, b = 0, c = 0, d = 0;
      if (isMask) {
        const gl = k < dimF ? soften(output[f * dimF + k]) : topL;
        const gr = k < dimF ? soften(output[(frames + f) * dimF + k]) : topR;
        a = lr[src + k] * gl; b = li[src + k] * gl;
        c = rr[src + k] * gr; d = ri[src + k] * gr;
      } else if (k < dimF) {
        const plane = dimF * frames, i = k * frames + f;
        // compensate is applied to the whole frame later, so take it out of the original here
        const keep = 1 - floor, add = floor / this.compensate;
        a = keep * output[i] + add * lr[src + k];
        b = keep * output[plane + i] + add * li[src + k];
        c = keep * output[2 * plane + i] + add * rr[src + k];
        d = keep * output[3 * plane + i] + add * ri[src + k];
      }
      a *= gate; b *= gate; c *= gate; d *= gate;
      if (k === 0 || k === nFft / 2) {
        re[k] = a;
        im[k] = c;
      } else {
        re[k] = a - d; im[k] = b + c;
        re[nFft - k] = a + d; im[nFft - k] = c - b;
      }
    }
  }

  _synthesise(output) {
    const { nFft, frames, re, im, window, synthLen } = this;
    this._measureVoice(output);
    const wet = [new Float32Array(synthLen), new Float32Array(synthLen)];
    const norm = new Float32Array(synthLen);
    // Newest sample sits at synthLen + lookahead * hop in this buffer's coordinates
    const end = synthLen + this.lookahead * STFT_HOP;
    const scale = this.compensate / nFft;
    for (let f = 0; f < frames; f++) {
      const begin = end + (f - frames + 1) * STFT_HOP - nFft / 2;
      if (begin + nFft <= 0 || begin >= synthLen) continue;
      this._loadFrame(output, f);
      this.fft.transform(im, re);
      const from = Math.max(0, -begin), to = Math.min(nFft, synthLen - begin);
      for (let i = from; i < to; i++) {
        const w = window[i];
        wet[0][begin + i] += re[i] * w;
        wet[1][begin + i] += im[i] * w;
        norm[begin + i] += w * w;
      }
    }
    for (let i = 0; i < synthLen; i++) {
      const g = norm[i] > 1e-8 ? scale / norm[i] : 0;
      wet[0][i] *= g;
      wet[1][i] *= g;
    }
    return wet;
  }
}

if (typeof module !== 'undefined') module.exports = { FFT, StreamSeparator, STFT_HOP };
