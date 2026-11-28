/* membw: multi-threaded sequential read bandwidth of host RAM (STREAM-like "sum" kernel).
   usage: membw MIB THREADS REPS -> prints best GB/s. Written for autoengine; no third-party code. */
#include <pthread.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
typedef struct { const uint64_t *p; size_t n; uint64_t s; } job_t;
static void *run(void *a) {
  job_t *j = a; uint64_t s0 = 0, s1 = 0, s2 = 0, s3 = 0;
  for (size_t i = 0; i + 4 <= j->n; i += 4) { s0 += j->p[i]; s1 += j->p[i+1]; s2 += j->p[i+2]; s3 += j->p[i+3]; }
  j->s = s0 + s1 + s2 + s3; return NULL;
}
static double now(void) { struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return t.tv_sec + t.tv_nsec * 1e-9; }
int main(int argc, char **argv) {
  size_t mib = argc > 1 ? strtoul(argv[1], 0, 10) : 2048; int th = argc > 2 ? atoi(argv[2]) : 16;
  int reps = argc > 3 ? atoi(argv[3]) : 5; size_t n = mib * 1024 * 1024 / 8;
  uint64_t *b = aligned_alloc(4096, n * 8); if (!b) return 1;
  for (size_t i = 0; i < n; i++) b[i] = i;
  pthread_t t[256]; job_t j[256]; double best = 0; uint64_t chk = 0;
  for (int r = 0; r < reps; r++) {
    double t0 = now();
    for (int k = 0; k < th; k++) { j[k].p = b + n / th * k; j[k].n = n / th; pthread_create(&t[k], 0, run, &j[k]); }
    for (int k = 0; k < th; k++) { pthread_join(t[k], 0); chk += j[k].s; }
    double gbs = n * 8 / (now() - t0) / 1e9; if (gbs > best) best = gbs;
  }
  printf("%.2f %llu\n", best, (unsigned long long)(chk & 1)); free(b); return 0;
}
