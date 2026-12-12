# Exponential Decay Learning Rate Schedule

Also called: Adam with Exponential Decay, Exponential Decay Schedule, Exponential LR Schedule, ExponentialSchedule, Instant NGP LR Schedule, LambdaLR Exponential Decay, Training Optimizer and Schedule

## Overview
The Exponential Decay Learning Rate Schedule computes a learning rate $lr_t$ at step $t$ using a power-law decay from an initial value $lr_{initial}$ based on a decay factor $\gamma$ and normalization constant $T$ [G]. It builds on [Exponential Decay Schedules](18486-exponential-decay-schedules.md) by applying this stateless formula to specific parameter groups in NeRF models, such as positions, features, and MLP weights [S3].

## How it works
**Inputs and Outputs:**
- Input: Initial learning rate $lr_{initial}$, decay factor $\gamma$, normalization constant $T$, current step $t$.
- Output: Current learning rate $lr_t$.

**Data Structures:**
The schedule is stateless with respect to the optimizer's internal state (e.g., Adam's momentum buffers), relying only on the global step counter $t$ [G]. In practice, this formula is applied to specific parameter groups within a NeRF model, such as positions, features, and MLP weights, which may have different initial learning rates [S3].

**Steps:**
1. Initialize the optimizer with parameter groups having distinct $lr_{initial}$ values [G].
2. At each training step $t$, compute the decay exponent $t/T$ [G].
3. Calculate $lr_t = lr_{initial} \times \gamma^{t/T}$ [G].
4. Apply $lr_t$ to the respective parameter group [G].

**Formula:**
$$ lr_t = lr_{initial} \times \gamma^{\frac{t}{T}} $$

Where:
- $lr_t$: The learning rate at step $t$ [G].
- $lr_{initial}$: The starting learning rate for the parameter group [G].
- $\gamma$: The decay factor per normalized step ($0 < \gamma < 1$) [G].
- $T$: The normalization constant, representing the total number of steps or the interval over which the decay occurs [G].
- $t$: The current global training step index [G].

**Parameters:**
- Typical values for NeRF optimization include separate groups: positions ($lr = 10^{-4}$), features ($lr = 5 \times 10^{-3}$), and MLP weights ($lr = 5 \times 10^{-5}$) [S3].
- Instant NGP applies an exponential decay schedule after 20,000 iterations with a factor of 0.33 every 10,000 steps [S3].

**Pitfalls:**
- Redundant execution paths can occur if the condition `step >= num_steps` is checked multiple times in implementation [S1, unofficial].
- Precision issues may arise if $\gamma^{t/T}$ underflows for large $t$ or small $\gamma$ [G].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def compute_exponential_decay_lr(lr_initial: float, gamma: float, T: float, t: int) -> float:
    """Compute the learning rate at step t using exponential decay."""
    if T <= 0:
        return lr_initial
    return lr_initial * (gamma ** (t / T))
```

## Subtopics

### [Step Decay Learning Rate Schedule](11852-step-decay-learning-rate-schedule.md)
A step-wise decay schedule that reduces a learning rate by a fixed multiplicative factor at regular intervals until a maximum number of decays is reached. It differs from the parent [Exponential Decay Learning Rate Schedule](9145-exponential-decay-learning-rate-schedule.md) by applying discrete reductions at specific step boundaries rather than a continuous curve.

### [Log-Sine Decay Learning Rate Schedule with Warm-up](24398-log-sine-decay-learning-rate-schedule-with-warm-up.md)
This schedule stabilizes the optimization of neural microfacet fields by combining a warmup phase with a log-sine decay curve. It differs from standard exponential decay by using a sine-based transition during warmup and an exponential-logarithmic decay profile.

### Logarithmic Decay Learning Rate Schedule
Scales the learning rate for each Gaussian level using a logarithmic decay function dependent on the current frame/iteration ID to stabilize optimization across pyramid levels [S4, unofficial]. At each optimization step, increment level iteration counter. Compute decay factor using frameid. Apply factor to model's learning rate via updateLearningRate() [S4, unofficial]. Formula: $factor = 1.0 / (1.0 + \log(frameid + 1))$, where frameid is the current optimization iteration index (0-based), and log is the natural logarithm [S4, unofficial].

### Exponential Decay Scheduler for Training Hyperparameters
A scheduler that adjusts training hyperparameters (radii backward scaler and projection lambda) based on the current iteration count using exponential decay with limits [S5, unofficial]. Formula: $radii\_backward\_scaler = \max(init\_dss\_backward\_radii \times \gamma\_dss\_backward\_radii^{(it // steps\_dss\_backward\_radii)}, limit\_dss\_backward\_radii)$, where it is the current iteration [S5, unofficial]. Formula: $lambda\_dr\_proj = \min(lambda\_dr\_proj \times \gamma\_proj^{(it // steps\_proj)}, limit\_proj)$, where it is the current iteration [S5, unofficial]. Parameters: init_dss_backward_radii (default 0), steps_dss_backward_radii (default -1, no update if <= 0), gamma_dss_backward_radii (default 0.99), limit_dss_backward_radii (default 1.5), steps_proj (default -1, no update if <= 0), gamma_proj (default 5), limit_proj (default 1.0) [S5, unofficial].

## Operating characteristics
**Time and Memory Complexity:**
The computation is $O(1)$ per step per parameter group, requiring no additional memory beyond the step counter and hyperparameters [G].

**Measured Performance:**
In Instant NGP, exponential decay is applied after 20,000 iterations to stabilize training [S3].

**Scaling:**
The schedule scales linearly with the number of parameter groups [G].

**Strengths and Limitations:**
Strengths: Simple to implement, computationally cheap, effective for stabilizing late-stage training [S3]. Limitations: May converge too slowly if $\gamma$ is too close to 1, or too quickly if $\gamma$ is too small [G].

**When to Use:**
Not given in the sources.

## Background
The exponential decay schedule is a standard optimization technique in deep learning, adapted for NeRF training by Instant NGP and other frameworks [S3]. It is widely used in conjunction with Adam optimizer for radiance-field optimization [S3].

## Sources
[S1] google/nerfies, https://github.com/google/nerfies, fetched 2026-10-26 (unofficial)
[S2] Shreyas120/l3d_assignment3, https://github.com/Shreyas120/l3d_assignment3, fetched 2026-10-26 (unofficial)
[S3] Neural Harmonic Textures for High-Quality Primitive Based Neural Reconstruction, https://doi.org/10.1007/978-3-032-37032-7_18, fetched 2026-10-26
[S4] DBauer15/gscache, https://github.com/DBauer15/gscache, fetched 2026-10-26 (unofficial)
[S5] pbonazzi/guassian-diffusion, https://github.com/pbonazzi/guassian-diffusion, fetched 2026-10-28 (unofficial)
