#ifndef FTE_CPU_H
#define FTE_CPU_H

/* CPUs this process may really use: online CPUs, limited by the affinity mask and by the
 * cgroup CPU quota (Docker --cpus, Kubernetes limits). Always >= 1. */
int fte_cpu_count(void);

#endif
