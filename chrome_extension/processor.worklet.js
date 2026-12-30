// AudioWorkletProcessor running on the real-time Web Audio thread.
// It only collects input into hops and plays back what the worker returns.
//   - separators: 44.1 kHz stereo, hops of a second or so
//   - stepwise speech engines: mono at the model's own rate, hops of 10 to 16 ms
// The worker returns every hop twice, separated ("wet") and original ("dry") for the same
// moment, so Filter Strength mixes them without echo.

class Ring {
  constructor(size) {
    this.size = size;
    this.data = [0, 1, 2, 3].map(() => new Float32Array(size)); // wetL, wetR, dryL, dryR
    this.read = 0;
    this.count = 0;
  }

  push(channels) {
    const n = channels[0].length;
    const drop = Math.max(0, this.count + n - this.size);
    this.skip(drop);
    let w = (this.read + this.count) % this.size;
    for (let i = 0; i < n; i++) {
      for (let c = 0; c < 4; c++) this.data[c][w] = channels[c][i];
      if (++w === this.size) w = 0;
    }
    this.count += n;
  }

  skip(n) {
    this.read = (this.read + n) % this.size;
    this.count -= n;
  }
}

// Cubic resampler for close rates (44.1 to 48 kHz and back), keeps its phase between calls
class Cubic {
  constructor(step) {
    this.step = step; // input samples per output sample
    this.pos = 0;
    this.h = [0, 0, 0, 0];
  }

  push(x, emit) {
    const h = this.h;
    h[0] = h[1]; h[1] = h[2]; h[2] = h[3]; h[3] = x;
    for (; this.pos < 1; this.pos += this.step) {
      const t = this.pos, [a, b, c, d] = h;
      emit(b + 0.5 * t * (c - a + t * (2 * a - 5 * b + 4 * c - d + t * (3 * (b - c) + d - a))));
    }
    this.pos -= 1;
  }
}

class MusicRemoverWorkletProcessor extends AudioWorkletProcessor {
  constructor(options) {
    super();
    const opts = options?.processorOptions || {};
    this.stepwise = !!opts.stepwise;
    this.strength = opts.strength ?? 1.0;
    this.hopSamples = opts.hopSamples;

    const hopOut = this.stepwise ? Math.round((this.hopSamples * sampleRate) / opts.modelRate) : this.hopSamples;
    // Safety margin for uneven inference times, on top of the first hop
    this.marginSamples = Math.round(sampleRate * (opts.marginSec ?? (this.stepwise ? 0.03 : 0.15)));
    this.maxMargin = Math.round(sampleRate * 0.6);
    this.ring = new Ring(hopOut * 3 + this.maxMargin * 2);
    // Latency bookkeeping, in context samples
    this.hopOut = hopOut;
    this.lag = (opts.lagSamples * sampleRate) / (opts.modelRate || sampleRate);
    this.captured = 0;
    this.returned = 0;
    this.reported = -1;
    this.playing = false;
    this.waited = 0;
    this.gain = 0; // short fades around gaps, no clicks

    this.inBuf = this._newHop();
    this.inPos = 0;

    if (this.stepwise) {
      this.ratio = sampleRate / opts.modelRate;
      // 2nd-order Butterworth low-pass at 7.5 kHz against aliasing when going down to 16 kHz
      this.lowpass = this.ratio > 1.01;
      const k = Math.tan((Math.PI * 7500) / sampleRate);
      const norm = 1.0 / (1.0 + Math.SQRT2 * k + k * k);
      this.b0 = k * k * norm;
      this.b1 = 2.0 * this.b0;
      this.a1 = 2.0 * (k * k - 1.0) * norm;
      this.a2 = (1.0 - Math.SQRT2 * k + k * k) * norm;
      this.x1 = 0; this.x2 = 0; this.y1 = 0; this.y2 = 0;
      this.inPhase = 0;
      this.upPhase = 0;
      this.last = [0, 0];
      if (this.ratio < 0.99) { // the phone runs a 48 kHz engine in a 44.1 kHz context
        this.up = new Cubic(this.ratio);
        this.down = [new Cubic(1 / this.ratio), new Cubic(1 / this.ratio)];
        this.lag += 4;
      }
    }

    this.port.onmessage = ({ data }) => {
      if (data.type === 'ENHANCED_HOP') {
        const { wet, dry } = data;
        if (this.stepwise) {
          const [w, d] = this._upsample([wet[0], dry[0]]);
          this.ring.push([w, w, d, d]);
          this.returned += w.length;
        } else {
          this.ring.push([...wet, ...dry]);
          this.returned += wet[0].length;
        }
      } else if (data.type === 'DROPPED') {
        this.returned += this.hopOut;
      } else if (data.type === 'SET_STRENGTH') {
        this.strength = data.strength;
      }
    };
  }

  _newHop() {
    return [new Float32Array(this.hopSamples), new Float32Array(this.stepwise ? 0 : this.hopSamples)];
  }

  // Linear interpolation that keeps its phase from hop to hop
  _upsample(channels) {
    if (this.down) {
      return channels.map((x, c) => {
        const y = [];
        for (const v of x) this.down[c].push(v, (o) => y.push(o));
        return Float32Array.from(y);
      });
    }
    const n = channels[0].length;
    const step = 1 / this.ratio;
    const count = Math.ceil((n - this.upPhase) / step);
    const out = channels.map((x, c) => {
      const y = new Float32Array(count);
      for (let i = 0; i < count; i++) {
        const p = this.upPhase + i * step;
        const j = Math.min(n - 1, Math.floor(p));
        const a = j === 0 ? this.last[c] : x[j - 1];
        y[i] = a + (x[j] - a) * (p - j);
      }
      return y;
    });
    this.upPhase += count * step - n;
    channels.forEach((x, c) => { this.last[c] = x[n - 1]; });
    return out;
  }

  _capture(left, right, i) {
    let l = left ? left[i] : 0;
    const r = right ? right[i] : l;
    if (this.stepwise) {
      const x = 0.5 * (l + r);
      l = !this.lowpass ? x : this.b0 * (x + this.x2) + this.b1 * this.x1 - this.a1 * this.y1 - this.a2 * this.y2;
      this.x2 = this.x1; this.x1 = x;
      this.y2 = this.y1; this.y1 = l;
      if (this.up) {
        this.up.push(x, (o) => this._store(o));
        return;
      }
      this.inPhase += 1;
      if (this.inPhase < this.ratio) return;
      this.inPhase -= this.ratio;
    } else {
      this.inBuf[1][this.inPos] = r;
    }
    this._store(l);
  }

  _store(l) {
    this.inBuf[0][this.inPos] = l;
    if (++this.inPos === this.hopSamples) {
      this.port.postMessage({ type: 'INPUT_HOP', channels: this.inBuf }, this.inBuf.map((x) => x.buffer));
      this.inBuf = this._newHop();
      this.inPos = 0;
    }
  }

  process(inputs, outputs) {
    // No input channels means the tab is paused: that is silence, and time keeps running
    const [left, right] = inputs[0] || [];
    const [outL, outR] = outputs[0];
    const n = outL.length;
    for (let i = 0; i < n; i++) this._capture(left, right, i);
    this.captured += n;

    const { ring } = this;
    if (!this.playing && ring.count > 0) {
      this.waited += n;
      if (this.waited >= this.marginSamples) this.playing = true;
    }
    const wet = this.strength;
    const [wetL, wetR, dryL, dryR] = ring.data;
    for (let i = 0; i < n; i++) {
      if (!this.playing || ring.count === 0) {
        if (this.playing) {
          this.playing = false; // ran dry: collect a new margin before going on
          this.waited = 0;
          this.marginSamples = Math.min(this.maxMargin, Math.round(this.marginSamples * 1.5));
          this.gain = 0;
        }
        outL[i] = 0;
        if (outR) outR[i] = 0;
        continue;
      }
      const p = ring.read;
      const fadeOut = Math.min(1, ring.count / 256);
      this.gain = Math.min(1, this.gain + 1 / 256);
      const g = this.gain * fadeOut;
      const l = g * (wet * wetL[p] + (1 - wet) * dryL[p]);
      const r = g * (wet * wetR[p] + (1 - wet) * dryR[p]);
      outL[i] = Math.max(-1, Math.min(1, l));
      if (outR) outR[i] = Math.max(-1, Math.min(1, r));
      ring.skip(1);
    }
    if (this.playing) this._reportLatency();
    return true;
  }

  // Tells the page how far playback trails the tab, so the picture can wait for it
  _reportLatency() {
    const behind = this.captured - (this.returned - this.ring.count) + this.lag;
    if (Math.abs(behind - this.reported) < sampleRate * 0.008) return;
    this.reported = behind;
    this.port.postMessage({ type: 'LATENCY', seconds: behind / sampleRate });
  }
}

registerProcessor('music-remover-worklet-processor', MusicRemoverWorkletProcessor);
