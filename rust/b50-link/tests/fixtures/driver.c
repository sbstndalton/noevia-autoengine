/* Driver: sets up lists/allocs through the PLT (direct link to libze_loader.so.1), then runs passes. */
#include <stdint.h>
#include <stddef.h>
#include <stdio.h>
#include <stdlib.h>
#include <unistd.h>
#include <string.h>
typedef uint32_t ze_result_t;
typedef struct { uint32_t stype; const void *pnext; uint32_t ordinal, index, flags, mode, prio; } qdesc_t;
extern void *fake_dev(int);
extern ze_result_t zeCommandListCreateImmediate(void *, void *, const qdesc_t *, void **);
extern ze_result_t zeMemAllocDevice(void *, const void *, size_t, size_t, void *, void **);
extern ze_result_t zeMemAllocHost(void *, const void *, size_t, size_t, void **);
extern ze_result_t zeCommandListHostSynchronize(void *, uint64_t);
extern int llama_tbl_init(void);
extern int32_t llama_process(void *, int, void *);
extern void *g_cl[2]; extern void *g_dev[2]; extern void *g_host;
int main(int argc, char **argv) {
  const char *out = argc > 1 ? argv[1] : "/tmp";
  if (llama_tbl_init()) return 2;
  qdesc_t q0 = {0xe, 0, 0, 0, 0, 2, 0}, q1 = {0xe, 0, 1, 0, 0, 2, 0};
  zeCommandListCreateImmediate(0, fake_dev(0), &q0, &g_cl[0]);
  zeCommandListCreateImmediate(0, fake_dev(1), &q1, &g_cl[1]);
  zeMemAllocDevice(0, 0, 4096, 64, fake_dev(0), &g_dev[0]);
  zeMemAllocDevice(0, 0, 4096, 64, fake_dev(1), &g_dev[1]);
  zeMemAllocHost(0, 0, 4096, 64, &g_host);
  int ctx_t, ctx_d;
  char mp[512]; snprintf(mp, sizeof mp, "%s/mark", out);
  FILE *f = fopen(mp, "w"); fputs("win:start", f); fclose(f);
  for (int i = 0; i < 50 && access(mp, F_OK) == 0; i++) usleep(20000);
  for (int r = 0; r < 4; r++) { llama_process(&ctx_t, 1, 0); llama_process(&ctx_d, 1, 0); }
  zeCommandListHostSynchronize(g_cl[0], UINT64_MAX);
  f = fopen(mp, "w"); fputs("win:end", f); fclose(f);
  for (int i = 0; i < 50 && access(mp, F_OK) == 0; i++) usleep(20000);
  return 0;
}
