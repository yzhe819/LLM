#ifndef LLM_OPTIMIZER_H
#define LLM_OPTIMIZER_H

#include "config.h"
#include "model.h"

/*
 * Compute learning rate at 1-based step `step` using linear warmup followed by
 * cosine decay down to min_learning_rate.
 * If max_steps == 0 (indefinite training), decays smoothly after warmup or
 * holds peak learning_rate when warmup_steps == 0.
 */
float optimizer_get_lr(const TrainConfig *cfg, int step);

/* Rescale all parameter gradients in-place by `scale` (used for grad accumulation/clip). */
void  optimizer_scale_grads(GPT2 *model, float scale);

/*
 * Compute global L2 norm of all parameter gradients.
 * If max_grad_norm > 0 and norm > max_grad_norm, rescales all gradients in-place
 * so their global L2 norm equals max_grad_norm. Returns the pre-clip norm.
 */
float optimizer_clip_grad_norm(GPT2 *model, float max_grad_norm);

/*
 * Perform one decoupled AdamW parameter update at 1-based step `step`.
 */
void optimizer_adamw_step(GPT2 *model, float learning_rate,
                          float beta1, float beta2, float eps,
                          float weight_decay, int step);

#endif /* LLM_OPTIMIZER_H */
