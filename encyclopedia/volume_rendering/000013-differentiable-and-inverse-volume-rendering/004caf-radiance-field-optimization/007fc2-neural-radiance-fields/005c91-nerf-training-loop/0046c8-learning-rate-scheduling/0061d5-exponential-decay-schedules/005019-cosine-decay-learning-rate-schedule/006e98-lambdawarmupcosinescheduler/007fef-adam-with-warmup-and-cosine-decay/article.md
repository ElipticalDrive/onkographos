# Adam with Warmup and Cosine Decay

Also called: Adam Optimizer with Learning Rate Decay, AdamW, Cosine Annealing

## Overview
This method creates an Adam optimizer with a learning rate schedule that includes warmup and decay [S1, unofficial].

## How it works
**Inputs:**
- `model`: The neural network parameters (either a `nn.Module` or a `ParameterList`) [S1, unofficial].
- `config`: An object containing hyperparameters [S1, unofficial].

**Outputs:**
- `optimizer`: The configured Adam optimizer instance [S1, unofficial].
- `lr_fn_main`: A callable function that accepts a `step` integer and returns the scalar learning rate [S1, unofficial].

**Data Structures:**
The configuration object `config` is expected to have the following fields [S1, unofficial]:
- `adam_beta1`: Float, first moment coefficient.
- `adam_beta2`: Float, second moment coefficient.
- `adam_eps`: Float, epsilon for numerical stability.
- `lr_init`: Float, initial learning rate. Default: 0.01.
- `lr_final`: Float, final learning rate. Default: 0.001.
- `max_steps`: Integer, total number of training steps.
- `lr_delay_steps`: Integer, number of warmup steps. Default: 5000.
- `lr_delay_mult`: Float, multiplier applied to the learning rate during the warmup phase.

**Parameters:**
- `betas`: List `[config.adam_beta1, config.adam_beta2]` [S1, unofficial].
- `eps`: `config.adam_eps` [S1, unofficial].
- `lr_kwargs`: Dictionary passed to the learning rate decay function, containing `lr_init`, `lr_final`, `max_steps`, `lr_delay_steps`, and `lr_delay_mult` [S1, unofficial].

**Algorithm:**
1. Define Adam kwargs:
   $$ \text{betas} = [\text{config.adam\_beta1}, \text{config.adam\_beta2}] $$
   $$ \text{eps} = \text{config.adam\_eps} $$
2. Define LR kwargs:
   $$ \text{max\_steps} = \text{config.max\_steps} $$
   $$ \text{lr\_delay\_steps} = \text{config.lr\_delay\_steps} $$
   $$ \text{lr\_delay\_mult} = \text{config.lr\_delay\_mult} $$
3. Define the main learning rate function `lr_fn_main(step)`:
   $$ \text{lr\_fn\_main}(step) = \text{learning\_rate\_decay}(step, \text{lr\_init}=\text{config.lr\_init}, \text{lr\_final}=\text{config.lr\_final}, \text{max\_steps}=\text{max\_steps}, \text{lr\_delay\_steps}=\text{lr\_delay\_steps}, \text{lr\_delay\_mult}=\text{lr\_delay\_mult}) $$
   where `learning_rate_decay` computes the schedule using `lr_init`, `lr_final`, `max_steps`, `lr_delay_steps`, and `lr_delay_mult` [S1, unofficial].
4. Collect model parameters: if `model` is a list, extend a `ParameterList`; otherwise, use `model.parameters()` [S1, unofficial].
5. Create optimizer:
   $$ \text{optimizer} = \text{torch.optim.Adam}(\text{model\_parameters}, \text{lr}=\text{config.lr\_init}, \text{betas}=\text{betas}, \text{eps}=\text{eps}) $$
6. Return `optimizer` and `lr_fn_main` [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math
import torch
import torch.nn as nn

def learning_rate_decay(step, lr_init, lr_final, max_steps, lr_delay_steps, lr_delay_mult):
    """Standard linear warmup followed by cosine decay [G]."""
    if step < lr_delay_steps:
        return lr_init * lr_delay_mult * (step / lr_delay_steps)
    progress = (step - lr_delay_steps) / (max_steps - lr_delay_steps)
    progress = max(0.0, min(1.0, progress))
    cosine_decay = 0.5 * (1.0 + math.cos(math.pi * progress))
    return lr_final + 0.5 * (lr_init - lr_final) * cosine_decay

def create_adam_with_warmup_cosine_decay(model, config):
    # 1. Define Adam kwargs
    betas = [config.adam_beta1, config.adam_beta2]
    eps = config.adam_eps

    # 2. Define LR kwargs
    max_steps = config.max_steps
    lr_delay_steps = config.lr_delay_steps
    lr_delay_mult = config.lr_delay_mult

    # 3. Define LR function
    def lr_fn_main(step):
        return learning_rate_decay(
            step,
            lr_init=config.lr_init,
            lr_final=config.lr_final,
            max_steps=max_steps,
            lr_delay_steps=lr_delay_steps,
            lr_delay_mult=lr_delay_mult
        )

    # 4. Collect model parameters
    if isinstance(model, list):
        model_parameters = nn.ParameterList(model)
    else:
        model_parameters = model.parameters()

    # 5. Create optimizer
    optimizer = torch.optim.Adam(
        model_parameters,
        lr=config.lr_init,
        betas=betas,
        eps=eps
    )

    # 6. Return optimizer and lr_fn_main
    return optimizer, lr_fn_main
```

**Edge Cases and Pitfalls:**
Not given in the sources.

## Operating characteristics
Not given in the sources.

## Background
Not given in the sources.

## Sources
[S1] NagabhushanSN95/Simple-ZipNeRF, https://github.com/NagabhushanSN95/Simple-ZipNeRF, fetched 2026-11-05 (unofficial)
