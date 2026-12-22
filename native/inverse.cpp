#include <algorithm>
#include <atomic>
#include <barrier>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <numbers>
#include <thread>
#include <vector>
// See src/core/legacy_fft.py. Only intermediate row outputs are float pairs.
// Keep the final row sums in double until filtering, or the stopping test changes.
#ifdef _WIN32
#define EXPORT __declspec(dllexport)
#else
#define EXPORT __attribute__((visibility("default")))
#endif
struct C {
    float r, i;
};
static_assert(sizeof(C) == sizeof(double));
extern "C" EXPORT int invert(const double *s, const unsigned char *m, int size, int n, double r,
                             const double *k, double *out, int threads) try {
    double losses[20];
    if (n > 4096 || n < 128 || (n & (n - 1)) || size <= 0 || size > n - 4 || (size & 1) ||
        threads < 1 || threads > 16)
        return -1;
    int pad = (n - size) / 2;
    std::vector<int> rev(n);
    std::vector<double> co(n), si(n);
    for (int j = 1; j < n; j++)
        rev[j] = rev[j >> 1] / 2 + (j % 2) * (n / 2);
    for (int h = 1; h < n; h *= 2)
        for (int j = 0; j < h; j++) {
            double a = float(std::numbers::pi * j / h);
            co[h + j] = h == 2 && j ? 0 : float(cos(a));
            si[h + j] = float(-sin(a));
        }
    std::vector<C> buf1(n * n), buf2(n * n);
    std::vector<double> wave(n * n);
    int step = 0;
    bool finished = false;
    std::barrier sync(threads);
    // Allocate before starting any thread. Keep each worker's transposition tile private.
    constexpr int B = 16;
    struct Tile {
        alignas(64) C data[B][4096 + 8];
    };
    std::vector<Tile> tiles(threads);
    auto process = [&](int worker) {
        alignas(64) float x[4096], y[4096];
        auto &tile = tiles[worker].data;
        for (int loop = 0; loop < 20; loop++) {
            for (int pass = 0; pass < 4; pass++) {
                C *src = pass % 2 ? buf1.data() : buf2.data();
                C *dst = pass % 2 ? buf2.data() : buf1.data();
                // Each pass transforms rows and transposes for the next dimension.
                for (int base = B * ((n / B) * worker / threads);
                     base < B * ((n / B) * (worker + 1) / threads); base += B) {
                    for (int line = base; line < base + B; line++) {
                        if (loop == 0 && pass == 0 && (line < pad || line >= pad + size)) {
                            std::fill_n(tile[line - base], n, C{});
                            continue;
                        }
                        for (int j = 0; j < n; j++) {
                            auto z = src[line * n + rev[j]];
                            x[j] = z.r;
                            y[j] = z.i;
                        }
                        if (pass == 0) {
                            for (int j = 0; j < n; j++) {
                                int a = line - pad, b = rev[j] - pad;
                                if (unsigned(a) < size && unsigned(b) < size && m[a * size + b])
                                    x[j] = s[a * size + b];
                                y[j] = 0;
                            }
                        }
                        for (int h = 1; h < n / 2; h *= 2) {
                            for (int i = 0; i < n; i += 2 * h) {

                                for (int j = 0; j < h; j++) {
                                    int l = i + j, u = l + h;
                                    float a = x[l], b = y[l];
                                    double c = co[h + j], d = si[h + j];
                                    float p = x[u] * c - y[u] * d, q = x[u] * d + y[u] * c;
                                    x[l] = a + p;
                                    y[l] = b + q;
                                    x[u] = a - p;
                                    y[u] = b - q;
                                }
                            }
                        }
                        int h = n / 2;
                        for (int j = 0; j < h; j++) {
                            int u = j + h;
                            double a = x[j], b = y[j], c = co[u], d = si[u];
                            double p = float(x[u] * c - y[u] * d), q = float(x[u] * d + y[u] * c);
                            for (int l = 0; l <= 1; l++) {
                                int t = (j + l * h) * n + line;
                                double re = l ? a - p : a + p, im = l ? b - q : b + q;
                                if (pass == 1) {
                                    re *= k[t];
                                    im *= -k[t];
                                }
                                if (pass == 3) {
                                    double value = re / (n * n);
                                    std::memcpy(&tile[line - base][j + l * h], &value,
                                                sizeof(value));
                                } else
                                    tile[line - base][j + l * h] = {float(re), float(im)};
                            }
                        }
                    }
                    for (int j = 0; j < n; j++) {
                        if (pass == 3) {
                            for (int b = 0; b < B; b++)
                                std::memcpy(&wave[j * n + base + b], &tile[b][j], sizeof(double));
                        } else {
                            for (int b = 0; b < B; b++)
                                dst[j * n + base + b] = tile[b][j];
                        }
                    }
                }
                sync.arrive_and_wait();
            }
            // Apply the same two centered derivatives as in the Python path.
            for (int i = n * worker / threads; i < n * (worker + 1) / threads; i++) {
                for (int j = 0; j < n; j++) {
                    int z = i * n + j;
                    double a = wave[z];
                    double dy = i >= 2 && i < n - 2
                                    ? (wave[z + 2 * n] - 2 * a + wave[z - 2 * n]) * .25
                                : i == 1     ? (wave[z + 2 * n] - a) * .25
                                : i == n - 2 ? (wave[z - 2 * n] - a) * .25
                                             : 0;
                    double dx = j >= 2 && j < n - 2 ? (wave[z + 2] - 2 * a + wave[z - 2]) * .25
                                : j == 1            ? (wave[z + 2] - a) * .25
                                : j == n - 2        ? (wave[z - 2] - a) * .25
                                                    : 0;
                    buf2[z].r = (dy + dx) * (r * r);
                }
            }
            if (worker == 0) {
                double err = 0;
                for (int a = 0; a < size; a++)
                    for (int b = 0; b < size; b++) {
                        int v = a * size + b, z = (a + pad) * n + b + pad;
                        double w = wave[z];
                        out[v] = w * (r * r);
                        if (m[v]) {
                            double e = ((wave[z + 2 * n] - 2 * w + wave[z - 2 * n]) * .25 +
                                        (wave[z + 2] - 2 * w + wave[z - 2]) * .25) *
                                           (r * r) -
                                       s[v];
                            err += e * e;
                        }
                    }
                losses[loop] = sqrt(err);
                step = loop + 1;
                finished = loop >= 2 && losses[loop - 2] > losses[loop - 1] &&
                           losses[loop - 1] < losses[loop];
            }
            sync.arrive_and_wait();
            if (finished)
                break;
        }
    };
    // Release all workers together, even if thread creation fails.
    std::atomic<int> ready{0};
    std::vector<std::jthread> pool;
    try {
        for (int i = 1; i < threads; i++)
            pool.emplace_back([&, i] {
                ready.wait(0);
                if (ready.load() == 1)
                    process(i);
            });
    } catch (...) {
        ready.store(-1);
        ready.notify_all();
        throw;
    }
    ready.store(1);
    ready.notify_all();
    process(0);
    pool.clear();
    return step;
} catch (...) {
    return -1;
}
