// Discrete written-score inference. No operation here can leave the tick
// lattice. Level is one per event; instrument, panning and release are shared.
#include <algorithm>
#include <cmath>
#include <limits>
#include <numeric>
#include <random>
#include <vector>
using namespace std;

struct Note {
    int a, b, part, pitch, first, last;
    float prior;
    float shape(int t, float release) const {
        if (t < first)
            return 0.f;
        float attack = (t == first ? .73f : 1.f);
        if (part == 7 || part == 14 || part == 15)
            attack *= expf(-.064f * (t - first));
        return t >= last ? attack * expf(-(t - last + .75f) / release) : attack;
    }
};
#include "pcm.hpp"
struct Choice {
    int j = -1;
    float gain = 0;
};

// A chord counts as one horizontal voice. A section may carry at most two
// simultaneous, distinct rhythmic spans. These are interval-graph constraints.
struct Poly {
    int start[2] = {-1, -1}, end[2] = {-1, -1}, count[2] = {0, 0};
    int find(int a, int b) const {
        for (int i : {0, 1})
            if (count[i] && start[i] == a && end[i] == b)
                return i;
        return -1;
    }
};
extern "C" int infer(float *mix, const float *templates, const float *rows, const int *bounds,
                     int sites, int nr, int n_ticks, int time, int bins, int parts, float release,
                     float weight, float temp, int rounds, int seed, int *selected, float *levels,
                     float *probs, float *none, float *history, int *draws, int n_draws,
                     float *audio, float *synthesis, float *settings, float *amps, float *profiles,
                     float *pan, float *timing, float *phases, double *stats, int *before,
                     float *detail) {
    vector<Note> notes;
    vector<Poly> active(parts * (n_ticks + 1));
    vector<Choice> state(sites);
    vector<int> order(sites);
    iota(order.begin(), order.end(), 0);
    vector<float> norm(nr), score(nr), gain(nr), env;
    vector<double> mu(nr), sigma(nr);
    vector<int> ptr(nr + 1);
    int tail = min(14, int(3 * release) + 1);
    for (int i = 0; i < nr; i++) {
        const float *v = rows + 7 * i;
        Note z{int(v[0]), int(v[1]), int(v[2]), int(v[3]), int(v[4]), int(v[5]), v[6]};
        if (z.a < 0 || z.a >= z.b || z.b > n_ticks || z.part < 0 || z.part >= parts ||
            z.pitch < 0 || z.pitch >= 128 || z.first < 0 || z.first >= time || z.last <= z.first ||
            z.last > time)
            return -1;
        notes.push_back(z);
        ptr[i] = env.size();
        double sq = 0;
        for (int t = z.first; t < min(time, z.last + tail); t++) {
            float y = z.shape(t, release);
            env.push_back(y);
            sq += y * y;
        }
        norm[i] = sq;
    }
    ptr[nr] = env.size();
    mt19937 gen(seed);
    auto atom = [&](Note z) { return templates + (z.part * 128 + z.pitch) * bins; };
    auto cell = [&](int k, int t) -> Poly & { return active[k * (n_ticks + 1) + t]; };
    auto feasible = [&](Note z) {
        for (int t = z.a; t < z.b; t++) {
            auto &a = cell(z.part, t);
            if (a.count[0] && a.count[1] && a.find(z.a, z.b) < 0)
                return false;
        }
        return true;
    };
    auto change = [&](int s, Choice c, int sign) {
        if (c.j < 0)
            return;
        Note z = notes[c.j];
        for (int t = z.a; t < z.b; t++) {
            auto &a = cell(z.part, t);
            int k = a.find(z.a, z.b);
            if (k < 0) {
                k = a.count[0] ? 1 : 0;
                a.start[k] = z.a;
                a.end[k] = z.b;
            }
            a.count[k] += sign;
        }
        auto d = atom(z);
        for (int r = ptr[c.j]; r < ptr[c.j + 1]; r++) {
            int t = z.first + r - ptr[c.j];
            float val = c.gain * env[r] * sign;
            float *dst = mix + t * bins;
            for (int j = 0; j < bins; j++)
                dst[j] -= d[j] * val;
        }
    };
    // Symmetric pairwise potential. Search within the highest possible span of the
    // other sites using a precomputed interval graph of possible collisions.
    vector<vector<int>> adj(sites);
    vector<int> min_a(sites, n_ticks), max_b(sites, 0);
    vector<int> seq = order;
    for (int s : seq)
        for (int j = bounds[s]; j < bounds[s + 1]; j++) {
            min_a[s] = min(min_a[s], notes[j].a);
            max_b[s] = max(max_b[s], notes[j].b);
        }
    sort(seq.begin(), seq.end(), [&](int x, int y) { return min_a[x] < min_a[y]; });
    for (int i = 0; i < sites; i++)
        for (int l = i + 1; l < sites; l++) {
            int s = seq[i], r = seq[l];
            if (min_a[r] > max_b[s] + 3)
                break;
            adj[s].push_back(r);
            adj[r].push_back(s);
        }
    auto pairwise = [](Note x, Note y) {
        bool same = x.part == y.part;
        bool cross = x.a < y.b && y.a < x.b;
        if (cross && same && x.pitch == y.pitch)
            return 1e5f;
        int dist = abs(x.pitch - y.pitch);
        float e = 0;
        if (x.a == y.a) {
            if (x.b == y.b)
                e -= same ? .18f : .024f;
            else if (same)
                e += .20f;
            if (dist == 0 && !same)
                e += .11f;
        }
        if (same && (x.b == y.a || y.b == x.a)) {
            if (dist <= 7)
                e -= .18f;
            if (x.b - x.a == y.b - y.a)
                e -= .13f;
        }
        if (same && (abs(x.b - y.a) == 3 || abs(y.b - x.a) == 3))
            e += .045f;
        return e;
    };
    auto measure = [&](int pass) {
        double sq = 0, local = 0, pairs = 0;
        for (long j = 0; j < long(time) * bins; j++)
            sq += double(mix[j]) * mix[j];
        for (int s : order)
            if (state[s].j >= 0) {
                int j = state[s].j;
                Note z = notes[j];
                float a = state[s].gain;
                local += z.prior + weight * (.11 * a * a + .04 * (a - .18) * (a - .18));
                for (int r : adj[s])
                    if (s < r && state[r].j >= 0)
                        pairs += pairwise(z, notes[state[r].j]);
            }
        history[pass * 3] = sq;
        history[pass * 3 + 1] = local;
        history[pass * 3 + 2] = pairs;
    };
    // Greedy coordinate passes find the mode. Then Gibbs sampling explores
    // competitors. Restore the mode and report leave-one-site conditionals.
    vector<Choice> best;
    uniform_real_distribution<float> uniform(0, 1);
    for (int pass = 0; pass <= rounds + n_draws; pass++) {
        bool final = pass == rounds + n_draws;
        bool sample = pass >= rounds && !final;
        if (pass == rounds)
            best = state;
        if (final) {
            for (int s : order)
                change(s, state[s], -1);
            state = best;
            for (int s : order)
                change(s, state[s], 1);
        }
        shuffle(order.begin(), order.end(), gen);
        for (int s : order) {
            Choice was = state[s];
            change(s, was, -1);
            int beg = bounds[s], end = bounds[s + 1];
            float low = 0;
            Choice win;
            for (int j = beg; j < end; j++) {
                auto z = notes[j];
                score[j] = 1e6;
                if (!feasible(z))
                    continue;
                double e = z.prior;
                for (int r : adj[s])
                    if (state[r].j >= 0)
                        e += pairwise(z, notes[state[r].j]);
                if (e > 10000)
                    continue;
                const float *d = atom(z);
                double prod = 0;
                for (int l = ptr[j]; l < ptr[j + 1]; l++) {
                    auto x = mix + (z.first + l - ptr[j]) * bins;
                    float dot = 0;
                    for (int i = 0; i < bins; i++)
                        dot += x[i] * d[i];
                    prod += env[l] * dot;
                }
                float a = clamp(float((prod + .04 * .18) / (norm[j] + .15)), .035f, 1.08f);
                gain[j] = a;
                e += weight *
                     (a * (a * norm[j] - 2 * prod) + .11 * a * a + .04 * (a - .18) * (a - .18));
                if (sample && weight > 0) {
                    // Integrate over the bounded gain using its exact normal
                    // conditional for this quadratic likelihood, then sample it.
                    double precision = weight * (norm[j] + .15);
                    mu[j] = (prod + .04 * .18) / (norm[j] + .15);
                    sigma[j] = sqrt(temp / (2 * precision));
                    double a0 = (.035 - mu[j]) / sigma[j], b0 = (1.08 - mu[j]) / sigma[j];
                    double mass = .5 * (erf(b0 / sqrt(2.)) - erf(a0 / sqrt(2.)));
                    if (a0 > 0)
                        mass = .5 * (erfc(a0 / sqrt(2.)) - erfc(b0 / sqrt(2.)));
                    if (b0 < 0)
                        mass = .5 * (erfc(-b0 / sqrt(2.)) - erfc(-a0 / sqrt(2.)));
                    if (mass > 1e-150) {
                        e -= precision * (a - mu[j]) * (a - mu[j]);
                        e -= temp * log(mass * sigma[j] * sqrt(2 * PCM::PI) / (1.08 - .035));
                    } else
                        e += temp * log(1. + abs(mu[j] - a) / (sigma[j] * sigma[j]));
                }
                score[j] = float(e);
                if (e < low) {
                    low = e;
                    win = {j, a};
                }
            }
            if (sample || final) {
                float off = expf(low / temp), total = off;
                for (int j = beg; j < end; j++)
                    total += probs[j] = expf((low - score[j]) / temp);
                none[s] = off / total;
                for (int j = beg; j < end; j++)
                    probs[j] /= total;
                if (sample) {
                    win = {};
                    float u = uniform(gen) - none[s];
                    if (u >= 0)
                        for (int j = beg; j < end; j++)
                            if ((u -= probs[j]) < 0) {
                                win = {j, gain[j]};
                                break;
                            }
                    if (win.j >= 0 && weight > 0) {
                        const int j = win.j;
                        // Invert the truncated normal CDF in the nearer tail.
                        double sign = mu[j] > .5575 ? -1. : 1.;
                        double l = (sign > 0 ? .035 - mu[j] : mu[j] - 1.08) / sigma[j];
                        double h = l + 1.045 / sigma[j];
                        double u = uniform(gen);
                        double target = (1 - u) * erfc(l / sqrt(2.)) + u * erfc(h / sqrt(2.));
                        for (int b = 0; b < 19; b++) {
                            double m = (l + h) * .5;
                            if (erfc(m / sqrt(2.)) > target)
                                l = m;
                            else
                                h = m;
                        }
                        win.gain = float(mu[j] + sign * sigma[j] * (l + h) / 2);
                    }
                    draws[(pass - rounds) * sites + s] = win.j;
                }
            }
            state[s] = final ? was : win;
            change(s, state[s], 1);
        }
        if (pass < rounds)
            measure(pass);
    }
    if (settings[0] > 0) {
        PCM pcm(audio, synthesis, settings, amps, profiles, pan, timing, time);
        vector<Tone> sounds(sites);
        const double ratio = settings[4];
        for (int s : order) {
            int j = before[s] = state[s].j;
            if (j >= 0) {
                sounds[s] = pcm.tone(notes[j], j, state[s].gain);
                pcm.apply(sounds[s], 1.f);
            }
        }
        // Fit one recording-wide fader against the actual PCM and FFT.
        // Given a fixed render, both squared errors are quadratic in the fader.
        pcm.refresh();
        double v0 = 0.;
        for (int i = 0; i < pcm.n; i++)
            v0 += (double(audio[2 * i]) * audio[2 * i] +
                   double(audio[2 * i + 1]) * audio[2 * i + 1]) *
                  pcm.scale[i / W];
        double v1 = pcm.total;
        for (int i = 0; i < 2 * pcm.n; i++)
            synthesis[i] *= .5f;
        pcm.refresh();
        double curvature = 2. * (v1 + v0 - 2. * pcm.total);
        float master = curvature > 1.e-10
                           ? float(clamp((curvature + v0 - v1) / (2 * curvature), .47, 1.18))
                           : 1.f;
        stats[9] = master;
        for (int i = 0; i < 2 * pcm.n; i++)
            synthesis[i] *= 2 * master;
        for (auto &tone : sounds) {
            tone.l *= master;
            tone.r *= master;
        }
        pcm.refresh();
        stats[0] = pcm.total;
        stats[1] = pcm.err / pcm.energy;
        stats[2] = pcm.sp / pcm.energy;
        // Exact waveform refinement. Always compare against the incumbent;
        // restrict the expensive alternatives to plausible local changes.
        // Multiple sweeps revisit neighbors of changed notes.
        for (int pass = 0; pass < int(settings[5]); pass++) {
            shuffle(order.begin(), order.end(), gen);
            for (int s : order) {
                Choice was = state[s];
                change(s, was, -1);
                int beg = bounds[s], end = bounds[s + 1];
                vector<pair<float, int>> order2;
                float prior_cost = 0;
                for (int j = beg; j < end; j++) {
                    Note z = notes[j];
                    if (!feasible(z))
                        continue;
                    double e = z.prior;
                    for (int r : adj[s])
                        if (state[r].j >= 0)
                            e += pairwise(z, notes[state[r].j]);
                    if (e > 10000)
                        continue;
                    auto d = atom(z);
                    double prod = 0;
                    for (int l = ptr[j]; l < ptr[j + 1]; l++) {
                        auto x = mix + (z.first + l - ptr[j]) * bins;
                        float dot = 0;
                        for (int i = 0; i < bins; i++)
                            dot += x[i] * d[i];
                        prod += env[l] * dot;
                    }
                    auto value = [&](float a) {
                        return float(e + weight * (a * (a * norm[j] - 2 * prod) + .11 * a * a +
                                                   .04 * (a - .18) * (a - .18)));
                    };
                    float a = clamp(float((prod + .04 * .18) / (norm[j] + .15)), .035f, 1.08f);
                    if (j == was.j)
                        prior_cost = value(was.gain);
                    gain[j] = a;
                    order2.emplace_back(value(a), j);
                }
                sort(order2.begin(), order2.end());
                Choice win = was;
                Tone replacement;
                double best_delta = 0, best_wave = 0;
                // Local restricted posterior within the exact audio shortlist.
                vector<pair<int, double>> energy = {{was.j, 0.}};
                auto test = [&](int j, double delta) {
                    Tone candidate;
                    if (j >= 0)
                        candidate = pcm.tone(notes[j], j, gain[j]);
                    candidate.l *= master;
                    candidate.r *= master;
                    double change_wave = pcm.visit(sounds[s], candidate);
                    double net = delta + ratio * change_wave;
                    if (j != was.j)
                        energy.emplace_back(j, net);
                    if (change_wave < -1.e-6 && net < best_delta - 1.e-6) {
                        replacement = std::move(candidate);
                        best_delta = net;
                        best_wave = change_wave;
                        win = {j, j < 0 ? 0.f : gain[j]};
                    }
                };
                if (was.j >= 0)
                    test(-1, -prior_cost);
                int checked = 0;
                for (auto [cost, j] : order2) {
                    if (cost - prior_cost > 1.40f || checked >= 3)
                        break;
                    if (j == was.j && abs(gain[j] - was.gain) < .01f)
                        continue;
                    test(j, cost - prior_cost);
                    checked++;
                }
                if (pass == int(settings[5]) - 1) {
                    fill(probs + beg, probs + end, 0.f);
                    none[s] = 0;
                    double low = 0, total = 0;
                    for (auto [j, e] : energy)
                        low = min(low, e);
                    for (auto [j, e] : energy)
                        total += exp((low - e) / temp);
                    for (auto [j, e] : energy)
                        (j < 0 ? none[s] : probs[j]) = float(exp((low - e) / temp) / total);
                }
                if (best_delta < 0) {
                    pcm.visit(sounds[s], replacement, true);
                    sounds[s] = std::move(replacement);
                    pcm.changed += win.j != was.j;
                    detail[3 * s] += best_wave;
                    detail[3 * s + 1] += best_delta;
                    detail[3 * s + 2] += 1;
                }
                state[s] = win;
                change(s, win, 1);
            }
        }
        // Rebuild in stable order. No serial sum of rounding errors may be
        // counted as a waveform improvement.
        fill(synthesis, synthesis + 2L * pcm.n, 0.f);
        for (int s = 0; s < sites; s++) {
            pcm.apply(sounds[s], 1.f);
            copy(sounds[s].phase.begin(), sounds[s].phase.end(), phases + s * H);
        }
        pcm.refresh();
        stats[3] = pcm.total;
        stats[4] = pcm.err / pcm.energy;
        stats[5] = pcm.sp / pcm.energy;
        stats[6] = pcm.proposals;
        stats[7] = pcm.accepted;
        stats[8] = pcm.changed;
        measure(rounds);
        best = state;
    }
    for (int i = 0; i < sites; i++) {
        selected[i] = best[i].j;
        levels[i] = best[i].gain;
    }
    return 0;
}

extern "C" void play(const float *rows, int count, const float *phases, float *out, float *settings,
                     float *amps, float *bank, float *balance, int frames) {
    PCM pcm(nullptr, out, settings, amps, bank, balance, rows, frames);
    for (int j = 0; j < count; j++) {
        Note z{0, 0, int(rows[count * 2 + j * 3]), int(rows[count * 2 + j * 3 + 1]), 0, 0, 0};
        auto a = pcm.tone(z, j, rows[count * 2 + j * 3 + 2], phases + j * H);
        a.l *= settings[4];
        a.r *= settings[4];
        pcm.apply(a, 1.f);
    }
}
