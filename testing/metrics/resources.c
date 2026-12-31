// Runs a command and reports the memory, CPU and GPU it used. macOS only.
//
// Not a port. This is measurement apparatus: it watches from outside, so
// `make benchmark` puts the same instrument on our llama-cli as on any other
// binary, stock's included.
//
// Usage: resources <command> [args ...]
//
// The report goes to stderr when the command has finished, and the exit code
// is the command's. The command may be a script: its descendants are watched
// too, and the report is of the one process with the largest footprint.
//
// What each figure is:
//   footprint   phys_footprint's lifetime maximum, kept by the kernel: heap
//               and Metal buffers (the KV cache, the compute buffers), not
//               the mmapped weights
//   resident    the most seen in any sample; the mapped weights count here
//   CPU         user + system time. 100% is one core
//   GPU         IORegistry's GPU time for the process (gpu_time.h). 100% is a
//               GPU never idle. The counter goes with the process, so what
//               it did after the last sample, under INTERVAL_MS, is missed
// Peaks are over one INTERVAL_MS window. Averages are over the process's
// life, model load included.

#include "gpu_time.h"

#include <errno.h>
#include <libproc.h>
#include <mach/mach_time.h>
#include <signal.h>
#include <stdlib.h>
#include <sys/event.h>
#include <sys/resource.h>
#include <sys/wait.h>
#include <time.h>
#include <unistd.h>

#define INTERVAL_MS 100
#define MAX_PROCS   256

struct proc {
    pid_t    pid;
    uint64_t t_first, t_last; // the wall clock its times below span
    uint64_t cpu, gpu;        // nanoseconds, as of t_last
    double   cpu_peak, gpu_peak;
    uint64_t footprint, resident;
};

static struct proc procs[MAX_PROCS];
static int         n_procs;

static uint64_t now_ns(void) { return clock_gettime_nsec_np(CLOCK_UPTIME_RAW); }

// ri_user_time and ri_system_time are in mach ticks, not nanoseconds.
static uint64_t ticks_ns(uint64_t t) {
    static mach_timebase_info_data_t tb;
    if (tb.denom == 0) mach_timebase_info(&tb);
    return t * tb.numer / tb.denom;
}

static void sample(pid_t pid, uint64_t t_prev) {
    struct rusage_info_v4 ri;
    if (proc_pid_rusage(pid, RUSAGE_INFO_V4, (rusage_info_t *) &ri) != 0) return;
    const uint64_t t = now_ns();

    struct proc * p = NULL;
    for (int i = 0; i < n_procs; i++) {
        if (procs[i].pid == pid) p = &procs[i];
    }
    if (p == NULL) {
        if (n_procs == MAX_PROCS) return;
        p = &procs[n_procs++];
        *p = (struct proc) { .pid = pid, .t_first = t_prev, .t_last = t_prev };
    }

    const uint64_t cpu = ticks_ns(ri.ri_user_time + ri.ri_system_time);
    const uint64_t gpu = gpu_ns(pid);
    const double   dt  = (double) (t - p->t_last);
    // The last window ends with the process and can be too short for a rate.
    if (dt >= INTERVAL_MS * 1e6 / 2) {
        const double c = (double) (cpu - p->cpu) / dt;
        const double g = gpu > p->gpu ? (double) (gpu - p->gpu) / dt : 0;
        if (c > p->cpu_peak) p->cpu_peak = c;
        if (g > p->gpu_peak) p->gpu_peak = g;
    }
    p->cpu = cpu;
    if (gpu > p->gpu) p->gpu = gpu;
    p->t_last = t;
    if (ri.ri_lifetime_max_phys_footprint > p->footprint) p->footprint = ri.ri_lifetime_max_phys_footprint;
    if (ri.ri_resident_size > p->resident) p->resident = ri.ri_resident_size;
}

static void sample_tree(pid_t pid, uint64_t t_prev) {
    sample(pid, t_prev);
    pid_t kids[MAX_PROCS];
    const int n = proc_listchildpids(pid, kids, sizeof kids);
    for (int i = 0; i < n && i < MAX_PROCS; i++) sample_tree(kids[i], t_prev);
}

static volatile sig_atomic_t child; // 0 once reaped

static void forward(int sig) {
    if (child > 0) kill(child, sig);
}

int main(int argc, char ** argv) {
    if (argc < 2) {
        fprintf(stderr, "usage: %s <command> [args ...]\n", argv[0]);
        return 2;
    }

    // Held until there is a child to pass them to.
    sigset_t ending, before;
    sigemptyset(&ending);
    sigaddset(&ending, SIGTERM);
    sigaddset(&ending, SIGHUP);
    sigprocmask(SIG_BLOCK, &ending, &before);

    uint64_t t_prev = now_ns();
    const pid_t pid = fork();
    if (pid < 0) {
        perror("resources: fork");
        return 2;
    }
    if (pid == 0) {
        sigprocmask(SIG_SETMASK, &before, NULL);
        execvp(argv[1], argv + 1);
        fprintf(stderr, "resources: %s: %s\n", argv[1], strerror(errno));
        _exit(127);
    }
    // Ctrl-C is for the command; what it used up to there is still reported.
    signal(SIGINT, SIG_IGN);
    signal(SIGQUIT, SIG_IGN);
    // These reach only this process, so the command is sent them: it must not
    // outlive its wrapper. Under nohup, SIGHUP stays ignored.
    child = pid;
    signal(SIGTERM, forward);
    if (signal(SIGHUP, forward) == SIG_IGN) signal(SIGHUP, SIG_IGN);
    sigprocmask(SIG_SETMASK, &before, NULL);

    const int kq = kqueue();
    struct kevent ev;
    EV_SET(&ev, pid, EVFILT_PROC, EV_ADD | EV_ONESHOT, NOTE_EXIT, 0, NULL);
    // Failing with ESRCH, the command has already exited.
    int running = kq >= 0 && kevent(kq, &ev, 1, NULL, 0, NULL) == 0;
    while (running) {
        const struct timespec wait = { .tv_nsec = INTERVAL_MS * 1000000L };
        running = kevent(kq, NULL, 0, &ev, 1, &wait) <= 0;
        const uint64_t t = now_ns();
        sample_tree(pid, t_prev); // not reaped yet, so an exited one still answers
        t_prev = t;
    }

    int status;
    while (waitpid(pid, &status, 0) < 0 && errno == EINTR) {}
    child = 0;

    const struct proc * p = NULL;
    for (int i = 0; i < n_procs; i++) {
        if (p == NULL || procs[i].footprint > p->footprint) p = &procs[i];
    }
    if (p != NULL && p->t_last > p->t_first) {
        const double wall = (double) (p->t_last - p->t_first);
        const double mib  = 1024.0 * 1024.0;
        fprintf(stderr, "\nResources\n");
        fprintf(stderr, "  %-16s %.2f MiB footprint, %.2f MiB resident with the mapped weights\n", "peak memory", (double) p->footprint / mib, (double) p->resident / mib);
        fprintf(stderr, "  %-16s peak %.0f%%, average %.0f%% of one core (%.2f s)\n", "CPU", p->cpu_peak * 100, (double) p->cpu / wall * 100, (double) p->cpu / 1e9);
        fprintf(stderr, "  %-16s peak %.0f%%, average %.0f%% (%.2f s)\n", "GPU", p->gpu_peak * 100, (double) p->gpu / wall * 100, (double) p->gpu / 1e9);
        fprintf(stderr, "  %-16s %.2f s, model load included, every %d ms\n", "measured", wall / 1e9, INTERVAL_MS);
    }

    if (WIFSIGNALED(status)) return 128 + WTERMSIG(status);
    return WEXITSTATUS(status);
}
