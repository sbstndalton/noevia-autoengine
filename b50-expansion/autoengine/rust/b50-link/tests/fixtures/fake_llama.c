/* Fake libllama: llama_process runs one "pass" through a ze function table obtained like the UR adapter does
   (dlopen libze_loader.so.1 + dlsym), and a few direct calls from the driver use the PLT. */
#include <dlfcn.h>
#include <stdint.h>
#include <stddef.h>
#include <stdio.h>
#include <stdlib.h>
typedef uint32_t ze_result_t;
typedef ze_result_t (*sync_fn)(void *, uint64_t);
typedef ze_result_t (*copy_fn)(void *, void *, const void *, size_t, void *, uint32_t, void **);
typedef ze_result_t (*launch_fn)(void *, void *, const void *, void *, uint32_t, void **);
static sync_fn ev_sync; static copy_fn copy; static launch_fn launch;
void *g_cl[2]; void *g_dev[2]; void *g_host;
int llama_tbl_init(void) {
  void *h = dlopen("libze_loader.so.1", RTLD_LAZY | RTLD_LOCAL);
  if (!h) { fprintf(stderr, "dlopen: %s\n", dlerror()); return 1; }
  ev_sync = (sync_fn)dlsym(h, "zeEventHostSynchronize");
  copy = (copy_fn)dlsym(h, "zeCommandListAppendMemoryCopy");
  launch = (launch_fn)dlsym(h, "zeCommandListAppendLaunchKernel");
  return !(ev_sync && copy && launch);
}
/* one pass: 3 launches on dev0, a D2H pinned copy from dev1 on dev1's copy list, 2 blocking event waits */
int32_t llama_process(void *ctx, int type, void *batch) {
  for (int i = 0; i < 3; i++) launch(g_cl[0], 0, 0, 0, 0, 0);
  copy(g_cl[1], g_host, g_dev[1], 4096, 0, 0, 0);
  ev_sync(0, UINT64_MAX); ev_sync(0, UINT64_MAX);
  ev_sync(0, 0);
  return 0;
}
