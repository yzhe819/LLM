#define _POSIX_C_SOURCE 200809L

#include "signal_handler.h"
#include "utils.h"

#include <signal.h>
#include <string.h>
#include <unistd.h>

/*
 * Graceful Stop Controller (SIGINT / SIGTERM + Optional Stop-File)
 *
 * - 1st SIGINT/SIGTERM: sets async-signal-safe flag so the training loop finishes
 *   the current step, atomically saves a resumable .ckpt, and exits cleanly.
 * - 2nd SIGINT/SIGTERM: forces immediate _exit(128 + sig).
 * - Stop-file: touching the configured path stops cleanly after the current step
 *   and removes the trigger file on exit so resuming does not immediately stop again.
 */

static volatile sig_atomic_t g_stop_requested  = 0;
static volatile sig_atomic_t g_signal_count    = 0;
static volatile sig_atomic_t g_last_signal     = 0;
static int                   g_stopped_by_file = 0;
static char                  g_stop_file_path[LLM_MAX_PATH_LEN] = {0};

static void handle_stop_signal(int sig) {
    g_signal_count++;
    g_last_signal = sig;
    if (g_signal_count == 1) {
        g_stop_requested = 1;
        const char msg[] =
            "\n[STOP] Interrupt received. Finishing current step and saving checkpoint...\n"
            "[STOP] (Press Ctrl+C a second time to force immediate exit)\n";
        ssize_t ignored = write(STDERR_FILENO, msg, sizeof(msg) - 1);
        (void)ignored;
    } else {
        const char msg[] = "\n[STOP] Second interrupt received — forcing immediate exit.\n";
        ssize_t ignored = write(STDERR_FILENO, msg, sizeof(msg) - 1);
        (void)ignored;
        _exit(LLM_SIGNAL_EXIT_BASE + sig);
    }
}

void signal_handler_install(const char *stop_file_path) {
    signal_handler_reset();
    if (stop_file_path && stop_file_path[0]) {
        if (llm_copy_str(g_stop_file_path, sizeof(g_stop_file_path), stop_file_path) != 0) {
            fprintf(stderr, "[WARN] Stop-file path too long; disabling stop-file watcher.\n");
            g_stop_file_path[0] = '\0';
        }
    }
    struct sigaction sa;
    memset(&sa, 0, sizeof(sa));
    sa.sa_handler = handle_stop_signal;
    sigemptyset(&sa.sa_mask);
    sa.sa_flags = SA_RESTART;
    sigaction(SIGINT, &sa, NULL);
    sigaction(SIGTERM, &sa, NULL);
}

void signal_handler_reset(void) {
    g_stop_requested = 0;
    g_signal_count = 0;
    g_last_signal = 0;
    g_stopped_by_file = 0;
    g_stop_file_path[0] = '\0';
}

int signal_stop_requested(void) {
    if (g_stop_requested) return 1;
    if (g_stop_file_path[0] && llm_file_exists(g_stop_file_path)) {
        g_stop_requested = 1;
        g_stopped_by_file = 1;
        return 1;
    }
    return 0;
}

const char *signal_stop_reason(void) {
    if (g_stopped_by_file)        return "stop-file";
    if (g_last_signal == SIGINT)  return "SIGINT (Ctrl+C)";
    if (g_last_signal == SIGTERM) return "SIGTERM";
    return "none";
}

void signal_cleanup_stop_file(void) {
    if (g_stopped_by_file && g_stop_file_path[0]) {
        remove(g_stop_file_path);
        g_stopped_by_file = 0;
    }
}
