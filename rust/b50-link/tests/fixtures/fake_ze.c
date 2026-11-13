/* Fake libze_loader.so.1 for the b50-link preload test: two devices (PCI bus 4 and 8), ordinal 1 is copy-only.
   Synchronize calls sleep 1 ms so the timers have something to measure. */
#include <stdint.h>
#include <stddef.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
typedef uint32_t ze_result_t;
static int dev0, dev1;
static void nap(void) { struct timespec t = {0, 1000000}; nanosleep(&t, 0); }
void *fake_dev(int i) { return i ? (void *)&dev1 : (void *)&dev0; }
typedef struct { uint32_t stype; void *pnext; uint32_t domain, bus, device, function; int32_t g, w; int64_t bw; } pci_t;
ze_result_t zeDevicePciGetPropertiesExt(void *d, pci_t *p) { p->domain = 0; p->bus = d == &dev0 ? 4 : 8; p->device = 0; p->function = 0; return 0; }
typedef struct { uint32_t stype; void *pnext; uint32_t flags; size_t fill; uint32_t nq; } qg_t;
ze_result_t zeDeviceGetCommandQueueGroupProperties(void *d, uint32_t *n, qg_t *g) {
  if (!g) { *n = 2; return 0; }
  g[0].flags = 3; g[1].flags = 2; *n = 2; return 0;
}
ze_result_t zeEventHostSynchronize(void *e, uint64_t t) { if (t) nap(); return 0; }
ze_result_t zeCommandListHostSynchronize(void *c, uint64_t t) { if (t) nap(); return 0; }
ze_result_t zeEventQueryStatus(void *e) { return 0; }
typedef struct { uint32_t stype; void *pnext; uint32_t ordinal, index, flags, mode, prio; } qdesc_t;
static int lists[8]; static int nl;
ze_result_t zeCommandListCreateImmediate(void *ctx, void *dev, const qdesc_t *d, void **out) { *out = &lists[nl++]; return 0; }
ze_result_t zeMemAllocDevice(void *ctx, const void *d, size_t sz, size_t al, void *dev, void **pp) { *pp = malloc(sz); return 0; }
ze_result_t zeMemAllocHost(void *ctx, const void *d, size_t sz, size_t al, void **pp) { *pp = malloc(sz); return 0; }
ze_result_t zeMemFree(void *ctx, void *p) { free(p); return 0; }
ze_result_t zeCommandListAppendMemoryCopy(void *cl, void *dst, const void *src, size_t sz, void *s, uint32_t nw, void **pw) {
  memcpy(dst, src, sz); return 0;
}
ze_result_t zeCommandListAppendLaunchKernel(void *cl, void *k, const void *gc, void *s, uint32_t nw, void **pw) { return 0; }
