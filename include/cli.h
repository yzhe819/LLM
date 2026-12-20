#ifndef LLM_CLI_H
#define LLM_CLI_H

#include "config.h"

typedef enum {
    MODE_TRAIN = 0,
    MODE_GENERATE = 1,
    MODE_INSPECT = 2
} RunMode;

typedef struct {
    RunMode mode;

    /* Model source (choose one: --resume, --model, or --init scratch) */
    char model_path[1024];       /* Import existing/online llm.c .bin weights     */
    char resume_path[1024];      /* Resume from full .ckpt training checkpoint    */
    int  init_scratch;           /* 1 = initialize brand-new model from scratch   */

    /* Scratch architecture config (used only when init_scratch == 1) */
    GPT2Config model_cfg;

    /* Dataset & tokenizer paths */
    char train_data_path[1024];
    char val_data_path[1024];
    char tokenizer_path[1024];

    /* Checkpoint / export / stop-file paths */
    char checkpoint_path[1024];  /* Where to save resumable .ckpt on stop/save    */
    char export_path[1024];      /* Optional: export pure llm.c .bin weights      */
    char stop_file_path[1024];   /* Optional: touch this file to stop gracefully  */

    /* Training & sampling configs */
    TrainConfig  train_cfg;
    SampleConfig sample_cfg;

    /* Prompt text for generation mode */
    char prompt[2048];
} CLIOptions;

/* Populate sensible defaults for all options. */
void cli_set_defaults(CLIOptions *opts);

/* Parse argc/argv into `opts`. Returns 0 on success, 1 on --help, -1 on error. */
int  cli_parse(int argc, char **argv, CLIOptions *opts);

/* Print full usage guide with examples. */
void cli_print_usage(const char *prog_name);

#endif /* LLM_CLI_H */
