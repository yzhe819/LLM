#ifndef LLM_SIGNAL_HANDLER_H
#define LLM_SIGNAL_HANDLER_H

/* Graceful stop controller (SIGINT/SIGTERM + optional stop-file). */
void        signal_handler_install(const char *stop_file_path);
void        signal_handler_reset(void);
int         signal_stop_requested(void);
const char *signal_stop_reason(void);
void        signal_cleanup_stop_file(void);

#endif /* LLM_SIGNAL_HANDLER_H */
