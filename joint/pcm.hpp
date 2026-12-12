// Phase-locked oscillator renderer with a single bounded gain per note.
// No per-frame phase, additive "detail" channel, or fitted residual audio.
#include <array>
#include <fftw3.h>
#include <memory>

constexpr int W = 2048, H = 40;
using Phase = std::array<float, H>;
struct Tone {
    int lo = 0;
    float l = 0, r = 0;
    vector<float> y;
    Phase phase{};
};
struct PCM {
    float *out;
    const float *ref, *level, *timbre, *pan, *timing;
    int sr, n, T;
    float tune, decay;
    fftwf_plan fwd, inv;
    float scratch[W + 2];
    vector<float> fixed;
    vector<double> frame_loss;
    vector<double> scale;
    double total = 0, energy = 0, err = 0, sp = 0;
    int proposals = 0, accepted = 0, changed = 0;
    static constexpr double PI = 3.14159265358979323846;
    PCM(const float *target, float *y, const float *settings, const float *amps, const float *bank,
        const float *balance, const float *times, int frames)
        : out(y), ref(target), level(amps), timbre(bank), pan(balance), timing(times),
          sr(int(settings[0])), n(int(settings[1])), T(frames), tune(settings[2]),
          decay(settings[3]) {
        fwd = fftwf_plan_dft_r2c_1d(W, scratch, (fftwf_complex *)scratch, FFTW_ESTIMATE);
        inv = fftwf_plan_dft_c2r_1d(W, (fftwf_complex *)scratch, scratch, FFTW_ESTIMATE);
        if (!ref)
            return;
        fixed.resize(2 * ((n + W - 1) / W) * (W / 2 + 1));
        for (int t = 0; t < n; t += W) {
            double vol = level[min(T - 1, int((t + .5 * W) * 25 / sr))];
            scale.push_back(1. / (max(1e-14, vol * vol) * 2 * sr / 25.));
            for (int c = 0; c < 2; c++) {
                for (int i = 0; i < W; i++)
                    scratch[i] = i + t < n ? ref[2 * (i + t) + c] : 0.f;
                fftwf_execute(fwd);
                float *dst = &fixed[(2 * (t / W) + c) * (W / 2 + 1)];
                for (int j = 0; j <= W / 2; j++)
                    dst[j] = sqrtf(scratch[2 * j] * scratch[2 * j] +
                                   scratch[2 * j + 1] * scratch[2 * j + 1]);
            }
        }
        for (long i = 0; i < 2L * n; i++)
            energy += double(ref[i]) * ref[i];
    }
    ~PCM() {
        fftwf_destroy_plan(fwd);
        fftwf_destroy_plan(inv);
    }
    Tone tone(const Note &z, int j, float amplitude, const float *saved = nullptr) {
        // Fold a window of the signal onto one period. Only the harmonic
        // angles survive. Amplitudes come from the section model.
        Tone a;
        int s = clamp(int(round(timing[2 * j] * sr)), 0, n),
            e = clamp(int(round(timing[2 * j + 1] * sr)), s, n);
        a.lo = s;
        int end = min(n, e + int(sr * decay * 3.5));
        if (end <= s)
            return a;
        int part = z.part, p = z.pitch;
        double hz = 440 * exp2((p - 69 + tune / 100.) / 12.);
        double step = W * hz / sr;
        int hmax = min(H, int(.465 * sr / hz));
        if (saved)
            copy(saved, saved + H, a.phase.begin());
        else {
            fill(scratch, scratch + W + 2, 0.f);
            int upto = e;
            for (int i = s; i < upto; i++) {
                double q = (i - s) * step;
                int t = int(q);
                float x = (ref[2 * i] + ref[2 * i + 1]) * .5f;
                scratch[t & (W - 1)] += x * (1 - (q - t));
                scratch[(t + 1) & (W - 1)] += x * (q - t);
            }
            fftwf_execute(fwd);
            for (int h = 1; h <= hmax; h++) {
                float angle = atan2f(scratch[2 * h + 1], scratch[2 * h]);
                // A fixed alphabet of 32 possible phase angles per partial.
                a.phase[h - 1] = round(angle * 16 / PI) * (PI / 16);
            }
        }
        float table[2][W + 1];
        for (int attack = 0; attack < 2; attack++) {
            fill(scratch, scratch + W + 2, 0.f);
            const float *shape = timbre + ((part * 128 + p) * 2 + attack) * H;
            for (int h = 1; h <= hmax; h++) {
                float amp = shape[h - 1] * .70710678f;
                scratch[2 * h] = amp * cosf(a.phase[h - 1]);
                scratch[2 * h + 1] = amp * sinf(a.phase[h - 1]);
            }
            fftwf_execute(inv);
            copy(scratch, scratch + W, table[attack]);
            table[attack][W] = scratch[0];
        }
        a.l = sqrtf(1 - pan[part]);
        a.r = sqrtf(1 + pan[part]);
        a.y.resize(end - s);
        bool plucked = part == 7 || part == 14 || part == 15 || part == 18;
        // Interpolate the slow dynamics, attack and tail at 4 ms intervals.
        const int stride = max(1, sr / 250);
        auto gains = [&](int i) {
            float t = (i - s) / float(sr);
            float vol = level[min(T - 1, int(double(i) * 25 / sr))];
            float gate = min(1.f, t / (plucked ? .006f : .029f));
            gate *= expf(-max(0, i - e) / (decay * sr) - (plucked ? 1.38f * t : 0.f));
            float alpha = expf(-t / .072f);
            float base = vol * amplitude * gate;
            return pair<float, float>(base * alpha, base * (1 - alpha));
        };
        auto left = gains(s);
        for (int t = s; t < end; t += stride) {
            auto right = gains(t + stride);
            float g0 = left.first, g1 = left.second;
            float b0 = (right.first - g0) / stride, b1 = (right.second - g1) / stride;
            for (int i = t; i < min(end, t + stride); i++) {
                double q = (i - s) * step;
                int u = int(q);
                float f = q - u;
                u &= W - 1;
                a.y[i - s] = g0 * (table[0][u] + f * (table[0][u + 1] - table[0][u])) +
                             g1 * (table[1][u] + f * (table[1][u + 1] - table[1][u]));
                g0 += b0;
                g1 += b1;
            }
            left = right;
        }
        return a;
    }
    void apply(const Tone &a, float sign) {
        float l = sign * a.l, r = sign * a.r;
        for (int i = 0; i < int(a.y.size()); i++) {
            out[2 * (a.lo + i)] += l * a.y[i];
            out[2 * (a.lo + i) + 1] += r * a.y[i];
        }
    }
    double frame(int b, double *wave = nullptr, double *spec = nullptr) {
        int start = b * W, len = min(W, n - start);
        double time_loss = 0, mag_loss = 0;
        for (int c = 0; c < 2; c++) {
            float u = 0, v = 0;
            for (int i = 0; i < len; i++) {
                int k = 2 * (start + i) + c;
                scratch[i] = out[k];
                float z = ref[k] - out[k];
                u += z * z;
            }
            fill(scratch + len, scratch + W, 0.f);
            fftwf_execute(fwd);
            const float *base = &fixed[(2 * b + c) * (W / 2 + 1)];
            for (int h = 0; h <= W / 2; h++) {
                float a = scratch[2 * h], d = scratch[2 * h + 1];
                float delta = sqrtf(a * a + d * d) - base[h];
                v += delta * delta * ((h > 0 && h < W / 2) ? 2.f : 1.f);
            }
            time_loss += u;
            mag_loss += v / W;
        }
        if (wave)
            *wave += time_loss;
        if (spec)
            *spec += mag_loss;
        return (.55 * time_loss + .45 * mag_loss) * scale[b];
    }
    void refresh() {
        total = err = sp = 0;
        frame_loss.resize(scale.size());
        for (int b = 0; b < int(scale.size()); b++)
            total += frame_loss[b] = frame(b, &err, &sp);
    }
    // Test a change using exactly the samples and Fourier frames it affects.
    double visit(const Tone &old, const Tone &alt, bool commit = false) {
        int a = min(old.y.empty() ? n : old.lo, alt.y.empty() ? n : alt.lo) / W;
        int b = (max(old.lo + int(old.y.size()), alt.lo + int(alt.y.size())) + W - 1) / W;
        apply(old, -1.f);
        apply(alt, 1.f);
        double delta = 0;
        for (int i = a; i < b; i++) {
            double next = frame(i);
            delta += next - frame_loss[i];
            if (commit)
                frame_loss[i] = next;
        }
        if (commit) {
            total += delta;
            accepted++;
        } else {
            apply(alt, -1.f);
            apply(old, 1.f);
            proposals++;
        }
        return delta;
    }
};
