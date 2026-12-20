#ifndef LLM_SIGNAL_HANDLER_H
#define LLM_SIGNAL_HANDLER_H

/*
 * Graceful stop controller so training can be interrupted safely at ANY time.
 *
 * Two ways to stop training cleanly:
 *   1. Press Ctrl+C (SIGINT) or send SIGTERM:
 *      - 1st signal: requests a graceful stop. The training loop finishes the
 *        current step cleanly, atomically saves a resumable checkpoint, and exits.
 *      - 2nd signal: forces immediate exit if you do not want to wait.
 *   2. Stop-file trigger (--stop-file <path>):
 *      - Create that file from another terminal (e.g. `touch checkpoints/STOP`).
 *      - Training detects it at the end of the step, saves checkpoint, removes
 *        the stop file, and exits cleanly.
 */

/* Install SIGINT and SIGTERM handlers and optionally watch `stop_file_path`. */
void signal_handler_install(const char *stop_file_path);

/* Reset stop flags (useful between tests or modes). */
void signal_handler_reset(void);

/* Returns 1 if a graceful stop was requested (via signal or stop-file), else 0. */
int  signal_stop_requested(void);

/* Returns human-readable reason for the stop request ("SIGINT", "SIGTERM", "stop-file", etc.). */
const char *signal_stop_reason(void);

/* If stopped via a stop-file, removes the trigger file so resuming won't stop immediately. */
void signal_cleanup_stop_file(void);

#endif /* LLM_SIGNAL_HANDLER_H */
