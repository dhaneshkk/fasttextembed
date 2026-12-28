#ifndef _GNU_SOURCE
#define _GNU_SOURCE          /* sched_getaffinity, CPU_COUNT */
#endif
#include "cpu.h"
#include <unistd.h>

#if defined(__linux__)
#include <sched.h>
#include <stdio.h>
#include <string.h>

/* ceil(quota/period), or 0 if there is no limit */
static int quota_cpus(long long quota, long long period) {
    if (quota <= 0 || period <= 0) return 0;
    long long n = (quota + period - 1) / period;
    return n < 1 ? 1 : n > 4096 ? 4096 : (int)n;
}

static int read_cpu_max(const char *dir) {      /* cgroup v2: "<quota|max> <period>" */
    char path[1200];
    long long q, per;
    snprintf(path, sizeof path, "%s/cpu.max", dir);
    FILE *f = fopen(path, "r");
    if (!f) return 0;
    int got = fscanf(f, "%lld %lld", &q, &per);  /* "max ..." fails to parse: no limit */
    fclose(f);
    return got == 2 ? quota_cpus(q, per) : 0;
}

static long long read_ll(const char *path) {
    long long v = -1;
    FILE *f = fopen(path, "r");
    if (!f) return -1;
    if (fscanf(f, "%lld", &v) != 1) v = -1;
    fclose(f);
    return v;
}

static int cgroup_cpus(void) {
    int best = 0, n;
    char line[1024], dir[1100] = "/sys/fs/cgroup";
    FILE *f = fopen("/proc/self/cgroup", "r");
    if (f) {
        while (fgets(line, sizeof line, f))
            if (strncmp(line, "0::/", 4) == 0) {
                line[strcspn(line, "\n")] = 0;
                snprintf(dir, sizeof dir, "/sys/fs/cgroup%s", line + 3);
            }
        fclose(f);
    }
    /* a limit on any ancestor applies to us, so walk up to the cgroup root */
    while (strlen(dir) >= strlen("/sys/fs/cgroup")) {
        if ((n = read_cpu_max(dir)) > 0 && (best == 0 || n < best)) best = n;
        char *slash = strrchr(dir, '/');
        if (!slash) break;
        *slash = 0;
    }
    n = quota_cpus(read_ll("/sys/fs/cgroup/cpu/cpu.cfs_quota_us"),   /* cgroup v1 */
                   read_ll("/sys/fs/cgroup/cpu/cpu.cfs_period_us"));
    if (n > 0 && (best == 0 || n < best)) best = n;
    return best;
}
#endif

int fte_cpu_count(void) {
    long nc = sysconf(_SC_NPROCESSORS_ONLN);
    int n = nc > 0 ? (int)nc : 1;
#if defined(__linux__)
    cpu_set_t set;
    if (sched_getaffinity(0, sizeof set, &set) == 0) {
        int a = CPU_COUNT(&set);
        if (a > 0 && a < n) n = a;
    }
    int q = cgroup_cpus();
    if (q > 0 && q < n) n = q;
#endif
    return n;
}
