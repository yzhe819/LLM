#ifndef LLM_OPTIMIZER_H
#define LLM_OPTIMIZER_H

#include "config.h"
#include "model.h"

/* Cosine LR schedule, gradient scaling/clipping, and decoupled AdamW update. */
float optimizer_schedule_lr(const TrainConfig *config, int step);
void  optimizer_scale_grads(GPT2 *model, float scale);
float optimizer_clip_grad_norm(GPT2 *model, float max_grad_norm);
void  optimizer_adamw_step(GPT2 *model, float learning_rate, float beta1, float beta2,
                           float epsilon, float weight_decay, int step);

#endif /* LLM_OPTIMIZER_H */
