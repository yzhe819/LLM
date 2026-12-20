#ifndef LLM_CLI_H
#define LLM_CLI_H

#include <stdbool.h>
#include "config.h"

/* Top-level CLI subcommand mode. */
typedef enum {
    LLM_MODE_TRAIN    = 0,
    LLM_MODE_GENERATE = 1,
    LLM_MODE_INSPECT  = 2
} LlmRunMode;

/* Outcome of CLI argument parsing. */
typedef enum {
    LLM_CLI_PARSE_OK    = 0,
    LLM_CLI_PARSE_HELP  = 1,
    LLM_CLI_PARSE_ERROR = -1
} LlmCliParseStatus;

/* Parsed CLI subcommand, runtime flags, hyperparameters, and file paths. */
typedef struct {
    LlmRunMode   mode;
    bool         init_from_scratch;
    char         config_path[LLM_MAX_PATH_LEN];
    GPT2Config   model_config;
    TrainConfig  train_config;
    SampleConfig sample_config;
    PathConfig   paths;
    char         prompt[LLM_MAX_PROMPT_LEN];
} CLIOptions;

void              cli_set_defaults(CLIOptions *options);
LlmCliParseStatus cli_parse(int argc, const char *const *argv, CLIOptions *options);
void              cli_print_usage(const char *program_name);
int               llm_run(int argc, const char *const *argv);

#endif /* LLM_CLI_H */
