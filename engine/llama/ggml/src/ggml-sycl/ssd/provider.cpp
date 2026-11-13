// SPDX-License-Identifier: Apache-2.0
// SYCL port for autoengine, 2026. Adapted from ggml-cuda/ssd/provider.cpp: the provider table the CPU sink finds
// through ggml_backend_reg_get_proc_address(reg, "ggml_backend_ssd_provider_v1").
// Stage A: decode on one SYCL device. residency/format/deferred/policy are the tier's; prefill reports lane NONE
// (the CPU keeps grouped prefill); elastic, host, testing and transport are absent (all optional in the sink).
#include "ggml-ssd/gpu/provider.h"
#include "ggml-backend-impl.h"
#include "../common.hpp"
#include "ggml-sycl.h"
#include <cstdio>

namespace ssd_sycl {
const kimi_vram_tier_api * tier_api();
const kimi_vram_residency_api * residency_api();
const kimi_vram_deferred_api * deferred_api();
const kimi_vram_format_api * format_api();
const kimi_vram_prefill_api * prefill_api();
const kimi_vram_policy_api * policy_api();
const ssd::gpu::settings_api * settings_api();
} // namespace ssd_sycl

namespace {
// ggml-sycl devices are discrete here (Arc): device memory is not host memory.
bool device_is_unified(int) { return false; }

// The ggml device index of a SYCL backend, or -1 for any other backend.
int device_ordinal(ggml_backend_t backend) {
    if (!ggml_backend_is_sycl(backend)) { return -1; }
    return static_cast<ggml_backend_sycl_context *>(backend->context)->device;
}

// SYCL queues are not thread-bound, so nothing is registered with the backend: the tier owns its queues (the
// device's ggml context, separate in-order queues) and only checks that the services name this backend's device.
bool attach_services(ggml_backend_t backend, const ssd::runtime_services * services, char * error, size_t error_size) noexcept {
    auto refuse = [&](const char * message) noexcept {
        if (error && error_size) { std::snprintf(error, error_size, "%s", message); }
        return false;
    };
    if (!ggml_backend_is_sycl(backend)) { return refuse("SSD services require a SYCL backend"); }
    if (!services || !services->gpu) { return refuse("SYCL SSD services require an explicit GPU provider"); }
    if (services->gpu_device != static_cast<ggml_backend_sycl_context *>(backend->context)->device) {
        return refuse("SYCL SSD service device differs from backend");
    }
    if (error && error_size) { error[0] = '\0'; }
    return true;
}

void * stream(ggml_backend_t backend) {
    if (!ggml_backend_is_sycl(backend)) { return nullptr; }
    return static_cast<ggml_backend_sycl_context *>(backend->context)->stream();
}
} // namespace

extern "C" GGML_BACKEND_API const ssd::gpu::provider_v1 * ggml_backend_sycl_ssd_api_v1() {
    static const ssd::gpu::provider_v1 api{
        2, sizeof(ssd::gpu::provider_v1),
        ssd_sycl::tier_api(), ssd_sycl::residency_api(), ssd_sycl::format_api(),
        ssd_sycl::prefill_api(), /*elastic*/ nullptr, ssd_sycl::deferred_api(),
        /*host*/ nullptr, ssd_sycl::policy_api(),
        ssd_sycl::settings_api(), /*testing*/ nullptr,
        /*transport*/ nullptr,
        device_is_unified, device_ordinal, attach_services, stream,
    };
    return &api;
}
