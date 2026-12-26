# Optimization Configuration
Also called: LE3D Optimization Settings, Optimizer and LR Settings

## Overview
This configuration specifies the optimizer and learning rate schedule for training radiance field models, targeting the color MLP, Gaussian color features, and Gaussian biases [S1]. It combines the Adam optimizer with a cosine decay schedule that reduces learning rates from group-specific initial values to a common final rate of $1.0 \times 10^{-5}$ [S1].

## How it works
**Inputs:**
- Model parameters: Color MLP weights, Gaussian color features, Gaussian biases [S1].
- Hyperparameters: Initial learning rates per group, final learning rate, total training steps $T_{total}$ [G].

**Data Structures:**
- Parameter groups: Three distinct groups with separate initial learning rates [S1].
- Optimizer state: Adam maintains first moment ($m$) and second moment ($v$) estimates for each parameter [G].

**Parameters:**
- Initial Learning Rate for Color MLP ($\eta_{MLP}^{init}$): $1.0 \times 10^{-4}$ [S1].
- Initial Learning Rate for Gaussian Color Features ($\eta_{feat}^{init}$): $2.0 \times 10^{-3}$ [S1].
- Initial Learning Rate for Gaussian Biases ($\eta_{bias}^{init}$): $1.0 \times 10^{-4}$ [S1].
- Final Learning Rate ($\eta_{final}$): $1.0 \times 10^{-5}$ for all groups [S1].
- Decay Schedule: Cosine decay [S1].
- Loss Regularization Weights (contextual): $\lambda_F = 10$, $\lambda_T = 0.01$, $\lambda_{dist} = 0.1$, $\lambda_{nf} = 0.01$ [S1].

**Steps:**
1. Initialize Adam optimizer with three parameter groups using their respective initial learning rates [S1].
2. For each training step $t$ from $0$ to $T_{total}-1$:
   a. Compute the group-specific learning rate $\eta_t^{(g)}$ using the cosine decay formula [S1].
   b. Compute gradients of the loss function with respect to the parameters [G].
   c. Update the Adam state and parameters using $\eta_t^{(g)}$ [G].

**Formula:**
$$ \eta_t^{(g)} = \eta_{final} + \frac{1}{2}(\eta_{init}^{(g)} - \eta_{final}) \left( 1 + \cos\left( \frac{t}{T_{total}} \pi \right) \right) $$
where $\eta_{init}^{(g)}$ is the initial rate for parameter group $g$ [S1].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def cosine_lr(init_lr, final_lr, step, total_steps):
    if total_steps == 0:
        return init_lr
    progress = step / total_steps
    return final_lr + 0.5 * (init_lr - final_lr) * (1 + math.cos(math.pi * progress))

def adam_step(params, grads, m, v, t, lr):
    beta1, beta2, eps = 0.9, 0.999, 1e-8
    for i, (p, g) in enumerate(zip(params, grads)):
        m[i] = beta1 * m[i] + (1 - beta1) * g
        v[i] = beta2 * v[i] + (1 - beta2) * g**2
        m_hat = m[i] / (1 - beta1**(t + 1))
        v_hat = v[i] / (1 - beta2**(t + 1))
        p -= lr * m_hat / (math.sqrt(v_hat) + eps)

def train_step(param_groups, gradients, moments, step, total_steps):
    for group, grads in zip(param_groups, gradients):
        lr = cosine_lr(group['init_lr'], 1.0e-5, step, total_steps)
        m_g, v_g = moments[group['id']]
        adam_step(group['params'], grads, m_g, v_g, step, lr)
```

**Edge Cases:**
- The "Selective L2" designation refers to the application of distinct regularization weights ($\lambda$) to specific loss components (depth distortion, near-far) rather than a global L2 weight decay on the optimizer, as the sources do not specify a weight decay coefficient [S1].
- Standard Adam hyperparameters (betas, epsilon) are assumed unless overridden [G].

## Subtopics

### Optimizer Selection
Adam is selected over SGD or BFGS because the inverse Hessian approximations in quasi-Newton methods fail on these highly non-convex, high-dimensional objectives [S2, unofficial]. Adam provides a computationally cheap yet effective alternative for this regime [S2, unofficial].

## Operating characteristics
- **Convergence:** Effective for non-convex radiance field optimization [S2, unofficial]. Global optimum convergence is not guaranteed due to the non-convex landscape [S2, unofficial].
- **Time Complexity:** Not given in the sources [G].
- **Memory Complexity:** Not given in the sources [G].

## Background
This configuration originates from modern radiance field reconstruction pipelines, specifically noted in 3D Gaussian Splatting variants [S1] and explicit radiance field reconstruction [S2, unofficial]. Both pipelines employ the Adam optimizer [S1][S2, unofficial]. The cosine decay schedule to $1.0 \times 10^{-5}$ is explicitly defined for the color MLP, features, and biases [S1].

## Sources
[S1] Lighting Every Darkness with 3DGS: Fast Training and Real-Time Rendering for HDR View Synthesis, https://doi.org/10.52202/079017-2549, fetched 2026-10-26
[S2] ERF: Explicit Radiance Field Reconstruction From Scratch, https://arxiv.org/abs/2203.00051v1, fetched 2026-10-26 (unofficial)
