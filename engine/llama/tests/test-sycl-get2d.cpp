// autoengine: GGML_SYCL_GET_2D=1 (ggml_backend_sycl_buffer_get_tensor_2d) must return the same bytes as the generic
// per-row loop (one ggml_backend_tensor_get per row) and as the pattern that was written. Every SYCL device, sizes
// {1 KiB, 4 KiB, 8 MiB + 7}, n_copies {1, 3, 3657, 200000}, stride_data {size, 2 x size}, plus non-contiguous src rows
// (stride_tensor = 2 x size, the fallback). Cases above 1 GiB of device rows or host rows are skipped. No model.
// Exit 0 = all equal, 1 = mismatch, 77 = no SYCL device.
#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"

#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

static void fill_pattern(std::vector<uint8_t> & v, uint64_t seed) {
    uint64_t x = seed * 0x9E3779B97F4A7C15ull + 1;
    for (size_t i = 0; i < v.size(); ++i) {
        x ^= x << 13; x ^= x >> 7; x ^= x << 17;
        v[i] = (uint8_t) (x >> 24);
    }
}

static double now_ms() {
    return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

int main() {
    setenv("GGML_SYCL_GET_2D", "1", 0);  // read once at backend init; GGML_SYCL_GET_2D=0 runs the same checks on the loop
    ggml_backend_load_all();

    std::vector<ggml_backend_dev_t> devs;
    for (size_t i = 0; i < ggml_backend_dev_count(); ++i) {
        ggml_backend_dev_t dev = ggml_backend_dev_get(i);
        if (std::string(ggml_backend_dev_name(dev)).rfind("SYCL", 0) == 0) {
            devs.push_back(dev);
        }
    }
    if (devs.empty()) {
        printf("no SYCL device\n");
        return 77;
    }

    const size_t sizes[]    = {1024, 4096, 8 * 1024 * 1024 + 7};
    const size_t n_copies[] = {1, 3, 3657, 200000};
    const size_t max_dev    = 1ull << 30;
    const size_t offset     = 13;  // unaligned start inside the tensor
    int n_fail = 0, n_run = 0;

    for (ggml_backend_dev_t dev : devs) {
        ggml_backend_buffer_type_t buft = ggml_backend_dev_buffer_type(dev);
        for (size_t size : sizes) {
            for (size_t n : n_copies) {
                for (int st_mult = 1; st_mult <= 2; ++st_mult) {
                    const size_t stride_tensor = st_mult * size;
                    const size_t nbytes        = offset + (n - 1) * stride_tensor + size;
                    if (nbytes > max_dev || (st_mult == 2 && n > 3657)) {
                        continue;
                    }
                    ggml_init_params ip = {ggml_tensor_overhead() * 2, nullptr, true};
                    ggml_context * ctx = ggml_init(ip);
                    ggml_tensor * t = ggml_new_tensor_1d(ctx, GGML_TYPE_I8, (int64_t) nbytes);
                    ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors_from_buft(ctx, buft);
                    if (buf == nullptr) {
                        printf("%s: alloc of %zu bytes failed\n", ggml_backend_dev_name(dev), nbytes);
                        ggml_free(ctx);
                        return 1;
                    }
                    std::vector<uint8_t> pattern(nbytes);
                    fill_pattern(pattern, size * 31 + n * 7 + st_mult);
                    ggml_backend_tensor_set(t, pattern.data(), 0, nbytes);  // leaves staged uploads queued

                    for (int sd_mult = 1; sd_mult <= 2; ++sd_mult) {
                        const size_t stride_data = sd_mult * size;
                        const size_t host_bytes  = (n - 1) * stride_data + size;
                        if (host_bytes > max_dev) {
                            continue;
                        }
                        std::vector<uint8_t> got(host_bytes, 0xA5), ref(host_bytes, 0xA5);

                        const double t0 = now_ms();
                        ggml_backend_tensor_get_2d(t, got.data(), offset, size, n, stride_tensor, stride_data);
                        const double t1 = now_ms();
                        for (size_t i = 0; i < n; ++i) {
                            ggml_backend_tensor_get(t, ref.data() + i * stride_data, offset + i * stride_tensor, size);
                        }
                        const double t2 = now_ms();

                        bool ok = memcmp(got.data(), ref.data(), host_bytes) == 0;
                        for (size_t i = 0; ok && i < n; ++i) {
                            ok = memcmp(got.data() + i * stride_data, pattern.data() + offset + i * stride_tensor, size) == 0;
                        }
                        // the gaps between host rows must stay untouched
                        for (size_t i = 0; ok && sd_mult == 2 && i + 1 < n; ++i) {
                            const uint8_t * gap = got.data() + i * stride_data + size;
                            for (size_t b = 0; ok && b < size; ++b) {
                                ok = gap[b] == 0xA5;
                            }
                        }
                        ++n_run;
                        n_fail += ok ? 0 : 1;
                        printf("%-4s %s size %8zu n %6zu stride_tensor %8zu stride_data %8zu  get_2d %9.2f ms  loop %9.2f ms\n",
                               ok ? "OK" : "FAIL", ggml_backend_dev_name(dev), size, n, stride_tensor, stride_data,
                               t1 - t0, t2 - t1);
                        fflush(stdout);
                    }
                    ggml_backend_buffer_free(buf);
                    ggml_free(ctx);
                }
            }
        }
    }
    printf("%d of %d cases equal (GGML_SYCL_GET_2D=%s)\n", n_run - n_fail, n_run, getenv("GGML_SYCL_GET_2D"));
    return n_fail == 0 ? 0 : 1;
}
