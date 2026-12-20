#ifndef LLM_CLI_H
#define LLM_CLI_H

#include "config.h"

typedef enum {
    MODE_TRAIN    = 0,
    MODE_GENERATE = 1,
    MODE_INSPECT  = 2
} RunMode;

typedef struct {
    RunMode      mode;
    int          init_scratch;
    char         config_path[LLM_MAX_PATH_LEN];
    GPT2Config   model_cfg;
    TrainConfig  train_cfg;
    SampleConfig sample_cfg;
    PathConfig   paths;
    char         prompt[LLM_MAX_PROMPT_LEN];
} CLIOptions;

void cli_set_defaults(CLIOptions *opts);
int  cli_parse(int argc, const char *const *argv, CLIOptions *opts);
void cli_print_usage(const char *prog_name);
int  llm_run(int argc, const char *const *argv);

#endif /* LLM_CLI_H */
