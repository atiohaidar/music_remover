#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <vector>

namespace mr {

constexpr double kPi = 3.14159265358979323846;

/**
 * 512-point Radix-2 FFT (used by GTCRN 16 kHz STFT/iSTFT and as sub-transform for MDX-Net).
 */
class FFT512 {
public:
    static constexpr int N = 512;

    FFT512() {
        constexpr int bits = 9;
        for (int i = 0; i < N; ++i) {
            uint16_t rev = 0;
            for (int j = 0; j < bits; ++j) {
                if ((i >> j) & 1) {
                    rev |= static_cast<uint16_t>(1u << (bits - 1 - j));
                }
            }
            bit_rev_[i] = rev;
        }
        for (int i = 0; i < N / 2; ++i) {
            double a = (-2.0 * kPi * i) / N;
            cos_[i] = static_cast<float>(std::cos(a));
            sin_[i] = static_cast<float>(std::sin(a));
        }
    }

    const std::array<uint16_t, N> &bit_rev() const { return bit_rev_; }

    void transform_in_place(float *re, float *im, bool inverse) const {
        for (int size = 2; size <= N; size <<= 1) {
            int half = size >> 1;
            int step = N / size;
            for (int i = 0; i < N; i += size) {
                for (int j = 0; j < half; ++j) {
                    int k = j * step;
                    float c = cos_[k];
                    float s = inverse ? -sin_[k] : sin_[k];
                    int idx1 = i + j;
                    int idx2 = idx1 + half;
                    float t_re = re[idx2] * c - im[idx2] * s;
                    float t_im = re[idx2] * s + im[idx2] * c;
                    re[idx2] = re[idx1] - t_re;
                    im[idx2] = im[idx1] - t_im;
                    re[idx1] += t_re;
                    im[idx1] += t_im;
                }
            }
        }
        if (inverse) {
            constexpr float inv = 1.0f / static_cast<float>(N);
            for (int i = 0; i < N; ++i) {
                re[i] *= inv;
                im[i] *= inv;
            }
        }
    }

private:
    std::array<uint16_t, N> bit_rev_{};
    std::array<float, N / 2> cos_{};
    std::array<float, N / 2> sin_{};
};

/**
 * 7680-point Mixed-Radix FFT (15 x 512) matching Kim_Vocal_2 / UVR-MDX-NET-Voc_FT STFT/iSTFT.
 */
class FFT7680 {
public:
    static constexpr int N = 7680;
    static constexpr int R = 15;
    static constexpr int M = 512;

    FFT7680() {
        for (int n1 = 0; n1 < R; ++n1) {
            for (int k2 = 0; k2 < M; ++k2) {
                double a = (-2.0 * kPi * n1 * k2) / N;
                tw_re_[n1 * M + k2] = static_cast<float>(std::cos(a));
                tw_im_[n1 * M + k2] = static_cast<float>(std::sin(a));
            }
        }
        for (int k1 = 0; k1 < R; ++k1) {
            for (int n1 = 0; n1 < R; ++n1) {
                double a = (-2.0 * kPi * k1 * n1) / R;
                w15_re_[k1 * R + n1] = static_cast<float>(std::cos(a));
                w15_im_[k1 * R + n1] = static_cast<float>(std::sin(a));
            }
        }
    }

    void transform(const float *in_re, const float *in_im, float *out_re, float *out_im, bool inverse) const {
        const float sgn = inverse ? -1.0f : 1.0f;
        const auto &br = fft512_.bit_rev();

        std::array<float, R * M> sub_re{};
        std::array<float, R * M> sub_im{};
        std::array<float, M> tmp_re{};
        std::array<float, M> tmp_im{};

        for (int n1 = 0; n1 < R; ++n1) {
            for (int n2 = 0; n2 < M; ++n2) {
                int r = br[n2];
                int src_idx = n1 + R * r;
                tmp_re[n2] = in_re[src_idx];
                tmp_im[n2] = in_im ? in_im[src_idx] : 0.0f;
            }
            fft512_.transform_in_place(tmp_re.data(), tmp_im.data(), inverse);

            int row_off = n1 * M;
            for (int k2 = 0; k2 < M; ++k2) {
                float tw_r = tw_re_[row_off + k2];
                float tw_i = sgn * tw_im_[row_off + k2];
                float r_val = tmp_re[k2];
                float i_val = tmp_im[k2];
                sub_re[row_off + k2] = r_val * tw_r - i_val * tw_i;
                sub_im[row_off + k2] = r_val * tw_i + i_val * tw_r;
            }
        }

        const float scale = inverse ? (1.0f / static_cast<float>(R)) : 1.0f;
        for (int k1 = 0; k1 < R; ++k1) {
            int w_off = k1 * R;
            for (int k2 = 0; k2 < M; ++k2) {
                float sum_re = 0.0f;
                float sum_im = 0.0f;
                for (int n1 = 0; n1 < R; ++n1) {
                    int sub_idx = n1 * M + k2;
                    float w_r = w15_re_[w_off + n1];
                    float w_i = sgn * w15_im_[w_off + n1];
                    float x_r = sub_re[sub_idx];
                    float x_i = sub_im[sub_idx];
                    sum_re += x_r * w_r - x_i * w_i;
                    sum_im += x_r * w_i + x_i * w_r;
                }
                int out_idx = k1 * M + k2;
                out_re[out_idx] = sum_re * scale;
                if (out_im) {
                    out_im[out_idx] = sum_im * scale;
                }
            }
        }
    }

private:
    FFT512 fft512_;
    std::array<float, R * M> tw_re_{};
    std::array<float, R * M> tw_im_{};
    std::array<float, R * R> w15_re_{};
    std::array<float, R * R> w15_im_{};
};

/**
 * Simple stateful linear resampler for converting between OBS sample rate (48000 / 44100 Hz)
 * and model sample rate (16000 Hz for GTCRN, 44100 Hz for MDX-Net).
 */
class LinearResampler {
public:
    void configure(uint32_t in_rate, uint32_t out_rate) {
        if (in_rate_ != in_rate || out_rate_ != out_rate) {
            in_rate_ = in_rate;
            out_rate_ = out_rate;
            reset();
        }
    }

    void reset() {
        phase_ = 0.0;
        prev_sample_ = 0.0f;
        has_prev_ = false;
    }

    void process(const float *in, size_t in_frames, std::vector<float> &out) {
        out.clear();
        if (in_frames == 0) return;

        if (in_rate_ == out_rate_) {
            out.assign(in, in + in_frames);
            prev_sample_ = in[in_frames - 1];
            has_prev_ = true;
            return;
        }

        const double step = static_cast<double>(in_rate_) / static_cast<double>(out_rate_);
        const size_t est_out = static_cast<size_t>(std::ceil(in_frames / step)) + 4;
        out.reserve(est_out);

        while (phase_ < static_cast<double>(in_frames)) {
            int64_t idx = static_cast<int64_t>(std::floor(phase_));
            double frac = phase_ - static_cast<double>(idx);

            float s0 = (idx < 0) ? (has_prev_ ? prev_sample_ : in[0]) : in[idx];
            float s1 = (idx + 1 < static_cast<int64_t>(in_frames)) ? in[idx + 1] : in[in_frames - 1];

            out.push_back(static_cast<float>(s0 + (s1 - s0) * frac));
            phase_ += step;
        }

        phase_ -= static_cast<double>(in_frames);
        prev_sample_ = in[in_frames - 1];
        has_prev_ = true;
    }

private:
    uint32_t in_rate_ = 48000;
    uint32_t out_rate_ = 48000;
    double phase_ = 0.0;
    float prev_sample_ = 0.0f;
    bool has_prev_ = false;
};

/**
 * Fixed-capacity planar PCM ring buffer for real-time audio delay lines & thread decoupling.
 */
class AudioRingBuffer {
public:
    explicit AudioRingBuffer(size_t capacity_frames = 48000 * 10)
        : capacity_(capacity_frames), buf_l_(capacity_frames, 0.0f), buf_r_(capacity_frames, 0.0f) {}

    void resize(size_t new_capacity) {
        capacity_ = std::max<size_t>(new_capacity, 4096);
        buf_l_.assign(capacity_, 0.0f);
        buf_r_.assign(capacity_, 0.0f);
        clear();
    }

    void clear() {
        read_pos_ = 0;
        write_pos_ = 0;
        size_ = 0;
    }

    size_t size() const { return size_; }
    size_t capacity() const { return capacity_; }

    void push_silence(size_t frames) {
        for (size_t i = 0; i < frames; ++i) {
            push_one(0.0f, 0.0f);
        }
    }

    void push(const float *l, const float *r, size_t frames) {
        for (size_t i = 0; i < frames; ++i) {
            push_one(l ? l[i] : 0.0f, r ? r[i] : (l ? l[i] : 0.0f));
        }
    }

    size_t pop(float *out_l, float *out_r, size_t frames) {
        size_t n = std::min(frames, size_);
        for (size_t i = 0; i < n; ++i) {
            if (out_l) out_l[i] = buf_l_[read_pos_];
            if (out_r) out_r[i] = buf_r_[read_pos_];
            read_pos_ = (read_pos_ + 1) % capacity_;
        }
        size_ -= n;
        // Zero-fill any underrun
        for (size_t i = n; i < frames; ++i) {
            if (out_l) out_l[i] = 0.0f;
            if (out_r) out_r[i] = 0.0f;
        }
        return n;
    }

    void discard(size_t frames) {
        size_t n = std::min(frames, size_);
        read_pos_ = (read_pos_ + n) % capacity_;
        size_ -= n;
    }

private:
    void push_one(float l, float r) {
        if (size_ == capacity_) {
            // Overwrite oldest sample on overflow
            read_pos_ = (read_pos_ + 1) % capacity_;
            --size_;
        }
        buf_l_[write_pos_] = l;
        buf_r_[write_pos_] = r;
        write_pos_ = (write_pos_ + 1) % capacity_;
        ++size_;
    }

    size_t capacity_;
    std::vector<float> buf_l_;
    std::vector<float> buf_r_;
    size_t read_pos_ = 0;
    size_t write_pos_ = 0;
    size_t size_ = 0;
};

} // namespace mr
