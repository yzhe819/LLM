#include "signal_handler.h"
#include "utils.h"

#include <signal.h>
#include <string.h>
#include <unistd.h>

/*
 * Graceful Stop Controller (SIGINT / SIGTERM + Optional Stop-File)
 *
 * - 1st SIGINT/SIGTERM: sets async-signal-safe stop flag so the active training
 *   or generation loop finishes its current step and exits cleanly.
 * - 2nd SIGINT/SIGTERM: forces immediate _exit(LLM_SIGNAL_EXIT_BASE + signal_number).
 * - Stop-file: touching the configured path stops cleanly after the current step
 *   and removes the trigger file on exit so resuming does not immediately stop again.
 */

enum {
    FIRST_INTERRUPT_COUNT = 1
};

static volatile sig_atomic_t g_stop_requested  = 0;
static volatile sig_atomic_t g_signal_count    = 0;
static volatile sig_atomic_t g_last_signal     = 0;
static bool                  g_stopped_by_file = false;
static char                  g_stop_file_path[LLM_MAX_PATH_LEN] = {0};

static void handle_stop_signal(int signal_number) {
    g_signal_count++;
    g_last_signal = signal_number;
    if (g_signal_count == FIRST_INTERRUPT_COUNT) {
        g_stop_requested = 1;
        const char notice[] =
            "\n[STOP] Interrupt received. Finishing current step before clean exit...\n"
            "[STOP] (Press Ctrl+C a second time to force immediate exit)\n";
        ssize_t bytes_written = write(STDERR_FILENO, notice, sizeof(notice) - 1);
        (void)bytes_written;
    } else {
        const char notice[] =
            "\n[STOP] Second interrupt received — forcing immediate exit.\n";
        ssize_t bytes_written = write(STDERR_FILENO, notice, sizeof(notice) - 1);
        (void)bytes_written;
        _exit(LLM_SIGNAL_EXIT_BASE + signal_number);
    }
}

void signal_handler_install(const char *stop_file_path) {
    signal_handler_reset();
    if (stop_file_path && stop_file_path[0] != '\0') {
        if (llm_copy_str(g_stop_file_path, sizeof(g_stop_file_path),
                         stop_file_path) != LLM_STATUS_OK) {
            fprintf(stderr,
                    "[WARN] Stop-file path too long; disabling stop-file watcher.\n");
            g_stop_file_path[0] = '\0';
        }
    }

    struct sigaction action;
    memset(&action, 0, sizeof(action));
    action.sa_handler = handle_stop_signal;
    sigemptyset(&action.sa_mask);
    sigaddset(&action.sa_mask, SIGINT);
    sigaddset(&action.sa_mask, SIGTERM);
    action.sa_flags = SA_RESTART;
    sigaction(SIGINT, &action, NULL);
    sigaction(SIGTERM, &action, NULL);
}

void signal_handler_reset(void) {
    g_stop_requested    = 0;
    g_signal_count      = 0;
    g_last_signal       = 0;
    g_stopped_by_file   = false;
    g_stop_file_path[0] = '\0';
}

bool signal_stop_requested(void) {
    if (g_stop_requested) return true;
    if (g_stop_file_path[0] != '\0' && llm_file_exists(g_stop_file_path)) {
        g_stop_requested  = 1;
        g_stopped_by_file = true;
        return true;
    }
    return false;
}

const char *signal_stop_reason(void) {
    if (g_stopped_by_file)        return "stop-file";
    if (g_last_signal == SIGINT)  return "SIGINT (Ctrl+C)";
    if (g_last_signal == SIGTERM) return "SIGTERM";
    return "none";
}

void signal_cleanup_stop_file(void) {
    if (g_stopped_by_file && g_stop_file_path[0] != '\0') {
        remove(g_stop_file_path);
        g_stopped_by_file = false;
    }
}
