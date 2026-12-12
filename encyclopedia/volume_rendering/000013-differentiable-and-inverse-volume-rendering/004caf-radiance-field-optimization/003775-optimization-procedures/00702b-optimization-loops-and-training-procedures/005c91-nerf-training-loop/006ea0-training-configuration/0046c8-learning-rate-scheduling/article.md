# Learning Rate Scheduling

Also called: LR decay, LR Scheduler, LR Scheduling, Learning Rate Decay, Learning Rate Schedulers

## Overview
Learning Rate Scheduling adapts the step size of optimization parameters during the training of differentiable volume rendering models to stabilize convergence and accelerate detail refinement [S1, S4, unofficial][S10]. Unlike [Training Schedule](3154-training-schedule.md), which manages the activation of loss terms and structural changes, this method focuses on the temporal decay or modulation of the learning rate magnitudes [S1, S4, unofficial][S10]. It distinguishes itself from [Adam Optimisation with Adaptive Scaling](3093-adam-optimisation-with-adaptive-scaling.md) by applying a global or group-wise scalar multiplier to the optimizer's base step size, rather than relying on the optimizer's internal moment estimates [S2, S11, unofficial].

## How it works
**Inputs and Outputs:**
*   **Inputs:** Current training step $i$ (or epoch), maximum steps $T_{max}$, initial learning rate $lr_{init}$ (or $lr_{start}$), final learning rate $lr_{final}$ (or $lr_{end}$), and schedule-specific hyperparameters (e.g., warmup steps, decay rate, delay multiplier) [S1, S3, S4, unofficial].
*   **Outputs:** The scaled learning rate value to be applied to the optimizer's parameter groups [S3, S4, unofficial].

**Data Structures:**
No specific persistent data structures are required beyond the scalar hyperparameters and the current step counter [S1, S3, S4, unofficial]. Some implementations maintain a list of milestone steps for piecewise schedules [S1, S6, unofficial].

**Steps:**
1.  **Calculate Normalized Progress:** Compute the normalized progress $t$ based on the current step $i$ and total steps $T_{max}$:
    $$ t = \text{clamp}\left(\frac{i}{T_{max}}, 0, 1\right) $$
    [S1, S3, S4, unofficial]

2.  **Apply Warmup (Optional):** If a warmup phase is defined with $T_{warmup}$ steps:
    *   If $i < T_{warmup}$, interpolate linearly from 0 to $lr_{start}$:
        $$ lr = lr_{start} \cdot \frac{i}{T_{warmup}} $$
        [S4, unofficial]
    *   If no warmup, set $lr = lr_{start}$ at $i = T_{warmup}$ [S4, unofficial].

3.  **Compute Base Decay:** After warmup, apply the specific decay function [S1, S2, S3, S4, S5, unofficial]:
    *   **Exponential/Log-Linear Decay:**
        $$ lr = \exp\left(\ln(lr_{start})(1 - t) + \ln(lr_{final})t\right) $$
        [S1, S3, S4, unofficial]
    *   **Cosine Decay:**
        $$ lr = lr_{end} + (lr_{start} - lr_{end}) \frac{1 + \cos(\pi \cdot t)}{2} $$
        [S4, unofficial]
    *   **Power-of-2 Decay (Batch-based):**
        $$ lr_{new} = \frac{lr_{old}}{2^{\frac{1}{batchCount \cdot (epoch + 1)}}} $$
        [S2, unofficial]
    *   **Step Decay:**
        $$ lr = lr_{init} \cdot \gamma^{\lfloor \frac{epoch}{step\_size} \rfloor} $$
        [S5, unofficial]

4.  **Apply Delay/Multiplier (Optional):** If a delay phase is configured with $T_{delay}$ steps and multiplier $\mu$:
    *   If $i < T_{delay}$:
        $$ delay\_rate = \mu + (1 - \mu) \sin\left(\frac{\pi}{2} \cdot \text{clamp}\left(\frac{i}{T_{delay}}, 0, 1\right)\right) $$
        [S3, unofficial]
    *   Else: $delay\_rate = 1.0$.
    *   Final LR: $lr_{final} = lr \cdot delay\_rate$ [S3, unofficial].

5.  **Handle Edge Cases:**
    *   If $i < 0$ or $lr_{init} = lr_{final} = 0$, return 0.0 [S3, unofficial].
    *   If no decay is desired, return constant $lr_{start}$ [S4, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def compute_learning_rate(
    step: int,
    max_steps: int,
    lr_init: float,
    lr_final: float,
    warmup_steps: int = 0,
    delay_steps: int = 0,
    delay_mult: float = 1.0,
    schedule_type: str = "exponential"
) -> float:
    """
    Computes the learning rate for a given training step using various scheduling strategies.
    """
    # 5. Handle Edge Cases
    if step < 0 or (lr_init == 0.0 and lr_final == 0.0):
        return 0.0

    # 1. Calculate Normalized Progress
    t = min(max(step / max_steps, 0.0), 1.0)

    # 2. Apply Warmup (Optional)
    if step < warmup_steps:
        lr = lr_init * (step / warmup_steps)
        # Apply delay during warmup if configured
        if delay_steps > 0:
            delay_rate = delay_mult + (1 - delay_mult) * math.sin(0.5 * math.pi * min(max(step / delay_steps, 0.0), 1.0))
            lr *= delay_rate
        return lr

    # 3. Compute Base Decay after warmup
    if schedule_type == "exponential":
        lr = math.exp(math.log(lr_init) * (1 - t) + math.log(lr_final) * t)
    elif schedule_type == "cosine":
        lr = lr_final + (lr_init - lr_final) * 0.5 * (1 + math.cos(math.pi * t))
    elif schedule_type == "constant":
        lr = lr_init
    else:
        lr = math.exp(math.log(lr_init) * (1 - t) + math.log(lr_final) * t)

    # 4. Apply Delay/Multiplier (Optional)
    if delay_steps > 0 and step < delay_steps:
        delay_rate = delay_mult + (1 - delay_mult) * math.sin(0.5 * math.pi * min(max(step / delay_steps, 0.0), 1.0))
        lr *= delay_rate

    return lr
```

**Parameters:**
*   `lr_init` / `lr_start`: Initial learning rate [S4, unofficial]. Typical value: $1.6 \times 10^{-4}$ for Gaussian means [S1, unofficial], $5.0 \times 10^{-3}$ for regularization weights [S13].
*   `lr_final` / `lr_end`: Final learning rate [S4, unofficial]. Typical value: $1.6 \times 10^{-6}$ for Gaussian means [S1, unofficial].
*   `max_steps`: Total number of optimization steps. Default: 1,000,000 [S3, unofficial].
*   `warmup_steps`: Number of steps for linear warmup. Default: 0 [S4, unofficial].
*   `delay_steps`: Number of steps for initial delay phase. Default: 0 [S3, unofficial].
*   `delay_mult`: Multiplier for learning rate during delay phase. Default: 1.0 [S3, unofficial].
*   `gamma`: Exponential growth/decay rate. Default: 1.0005 for uncertainty tempering [S12], 500 for regularization weight growth [S13].

**Edge Cases and Pitfalls:**
*   **Precision:** When computing log-linear decay, ensure `lr_init` and `lr_final` are strictly positive to avoid `log(0)` errors [S3, unofficial].
*   **Boundaries:** Clamp normalized progress $t$ to $[0, 1]$ to prevent overshooting or negative rates due to floating-point inaccuracies at the end of training [S1, S3, unofficial].
*   **Degenerate Input:** If `max_steps` is 0 or negative, the function should return 0 or raise an error [S3, unofficial].

## Subtopics

### [Training Schedule](3154-training-schedule.md)
Training schedules define the temporal progression of hyperparameters, loss functions, and structural updates during the optimization of differentiable volume rendering models. They solve the problem of unstable convergence, local minima, and slow training times inherent in high-dimensional radiance field optimization by decoupling coarse geometry learning from fine detail refinement. Unlike [Learning Rate Scheduling](2701-learning-rate-scheduling.md), which focuses solely on step-size adaptation, this method encompasses the activation/deactivation of specific loss terms, structural densification/pruning cycles, and resolution scaling.

### [View-count-based Learning Rate](4682-view-count-based-learning-rate.md)
This method adjusts learning rates based on a view-count prior. Without this prior, peak signal-to-noise ratio (PSNR) can degrade by up to -1.22 in the worst case.

### [Hyperparameter Configuration for Stochastic Gradient Estimation](6748-hyperparameter-configuration-for-stochastic-gradient-estimat.md)
This article defines the hyperparameter configuration required to optimize differentiable rendering methods using first-order (OurG, OurH) and second-order (OurHVP, OurHVPA) stochastic gradient estimators. It solves the problem of selecting optimal sampling, learning rate, and trust region parameters for inverse rendering tasks such as caustic optimization, shape reconstruction, and texture mapping. What sets this configuration apart from standard NeRF training is the explicit use of Sigma annealing for distribution bandwidth control and antithetic sampling to reduce variance, alongside distinct parameter sets for first-order versus second-order optimization loops.

### [XYZ Learning Rate Scheduling](11823-xyz-learning-rate-scheduling.md)
XYZ Learning Rate Scheduling adjusts the learning rate specifically for the 3D Gaussian point locations (xyz) during radiance-field optimization to balance training speed and rendering quality. It distinguishes itself from general scalar schedules by targeting the spatial parameters of the Gaussian primitives, addressing the sensitivity of point positions to large learning rates which can degrade rendering quality.

### [Per-Parameter Learning Rate Scheduling](11832-per-parameter-learning-rate-scheduling.md)
Per-parameter learning rate scheduling adjusts distinct learning rates for specific parameter groups (scaling, opacity, rotation, and features) in each training iteration. This method addresses the varying sensitivity of Gaussian Splatting primitives to different parameter updates, where inappropriate rates for scaling can cause numerical instability or poor convergence. It differs from uniform scheduling by allowing independent tuning of geometric stability against appearance fidelity.

### [Annealing Schedules](11839-annealing-schedules.md)
Annealing Schedules provide a unified framework for parameter annealing during training, supporting constant, linear, and exponential schedules. Unlike specialized schedules that implement only one decay strategy, this framework offers multiple decay modes within a single implementation.

### [Piecewise Schedule](11853-piecewise-schedule.md)
A learning rate scheduling method that composes multiple sub-schedules applied sequentially at specified milestone steps. It differs from continuous decay schedules like [Exponential Decay Schedules](18486-exponential-decay-schedules.md) by allowing abrupt behavioral changes at discrete boundaries, and from [Annealing Schedules](11839-annealing-schedules.md) by its explicit modular composition of independent schedule objects rather than a single parametric function.

### [Exponential Decay Schedules](18486-exponential-decay-schedules.md)
Exponential Decay Schedules reduce the learning rate continuously over training steps using a multiplicative geometric progression [G]. This family solves the problem of stabilizing convergence in radiance-field optimization by gradually reducing step sizes as the model approaches a local minimum, preventing oscillation in high-frequency details [G]. It differs from [Linear Learning Rate Schedule](11850-linear-learning-rate-schedule.md) by using a geometric rather than arithmetic progression, and from [Cosine Decay Learning Rate Schedule](14118-cosine-decay-learning-rate-schedule.md) by avoiding a sinusoidal transition shape [G].

### Learning Rate Spike
A technique to increase the learning rate of specific model parameters (instant NGP weights and vertex coordinates) after a densification event to allow rapid accommodation for changes [S8, unofficial]. After densification at iteration $I$, the learning rate is increased by adding a spike function with duration $L$ on top of the decay function $l(i)$ [S8, unofficial]. The spike function increases the decaying learning rate back up to its maximum (initial) value, before decaying it back down in $L$ iterations [S8, unofficial]. The learning rate spike is calculated as:
$$ \mathbb{1}\{i - I > 0\} (l(0) - l(I)) \exp\left(-\frac{6(i-I)}{L}\right) $$
where $i$ is the current iteration, $I$ is the iteration of densification, $l(0)$ is the initial learning rate, $l(I)$ is the learning rate at iteration $I$, and $L$ is the duration of the spike [S8, unofficial]. Parameter $L$ controls the duration of the spike in iterations [S8, unofficial].

### Learning Rate Reset on Upsampling
If the current iteration is in the upsampling list, the target voxel count is popped, resolution is computed, and the volume grid is upsampled [S9, unofficial]. If `lr_upsample_reset` is true, the learning rate scale is reset to 1; otherwise, it is computed based on the decay target ratio [S9, unofficial]. The optimizer groups are then reinitialized with the new learning rate scale [S9, unofficial].

### Halving Training Iterations with Schedules
Training for 15K iterations instead of 30K, compensated by learning rate schedules for scale, rotation, and SH DC coefficients, and increased SH higher-order LR [S10]. Training for 15K or 7.5K iterations instead of 30K [S10]. Additional learning rate schedules are applied to enable rapid initial growth, compensating for the reduced iteration count [S10]. The SH higher-order coefficient learning rate is increased 5x to 0.000625 [S10]. Results show 15K iterations with schedules achieve PSNR 26.47, LPIPS 0.236, and Opt Time 05:40, compared to 30K iterations (PSNR 26.51, LPIPS 0.243, Opt Time 10:24) [S10].

### SH Degree Scheduling
A training strategy to gradually increase the Spherical Harmonics (SH) degree to improve image quality, as higher degrees do not significantly contribute if used from the start [S11, unofficial]. During coarse training, the SH degree increases from 0 to 1 [S11, unofficial]. During fine training, the degree gradually increases from 1 to the target degree $n$, with each increase happening after 10% of the total fine training iterations have completed [S11, unofficial]. The default SH degree is 1, and the target degree $n$ is chosen based on scene requirements [S11, unofficial].

### Uncertainty Tempering
A strategy to gradually enlarge the uncertainty parameter epsilon during training, providing more freedom for the radiance field to explore as training proceeds, opposite to learning rate decay [S12]. The uncertainty is updated as $\epsilon' = \gamma \epsilon$, where $\gamma$ is the exponential growth rate [S12]. The parameter $\gamma$ is set to 1.0005 in experiments [S12]. The total loss is $L = L_{rgb} + \lambda_d L_{gd} + \lambda_v L_v$, with $\lambda_d = 0.2$ and $\lambda_v = 0.5$ [S12].

### Exponential Growth Weight Scheduler
A scheduler that gradually increases the regularization strength $\lambda$ from a minimum to a maximum value during training to handle the moving target of distribution matching [S13]. The weight at step $t$ is calculated as $\lambda(t) = \lambda_{min} + (\lambda_{max} - \lambda_{min}) \frac{r^{t-1} - 1}{r - 1}$, where $r$ is the growth rate [S13]. The scheduler is combined with the current learning rate (which decays via cosine annealing) to determine the actual regularization strength [S13]. Parameters include $\lambda_{max}$ (tuned hyperparameter), $\lambda_{min}$ (default 0), $r$ (default 500), and $t_{max}$ (total steps) [S13].

## Operating characteristics
**Time and Memory Complexity:**
The computation of the learning rate is $O(1)$ per step, requiring negligible additional memory beyond the scalar hyperparameters [S1, S3, S4, unofficial].

**Measured Performance:**
*   Using learning rate schedules allows halving training iterations from 30K to 15K with minimal quality loss (PSNR 26.51 vs 26.47) and reduced optimization time (10:24 vs 05:40) [S10].
*   Further reduction to 7.5K iterations with schedules yields PSNR 26.23 and Opt Time 02:58 [S10].
*   Exponential decay from $1.6 \times 10^{-4}$ to $1.6 \times 10^{-6}$ is standard for Gaussian means [S1, unofficial].

**Scaling:**
Schedules are parameterized by the normalized training progress $t = \text{clamp}(step / T_{max}, 0, 1)$ [S1, S5, unofficial]. The impact of the schedule is independent of batch size, though batch size affects the gradient noise and thus the effective step size [S2, S5, unofficial].

**Strengths and Limitations:**
*   **Strengths:** Stabilizes convergence, prevents oscillation in high-frequency details, accelerates initial convergence via warmup, and allows for rapid adaptation after structural changes (e.g., densification) [S1, S4, S8, unofficial][S10].
*   **Limitations:** Requires careful tuning of hyperparameters (e.g., warmup steps, decay rate) [S1, S4, unofficial][S10].

**When to Use:**
*   Use when training is unstable or oscillating [S1, S4, S8, S9, unofficial][S10].
*   Use when rapid initial convergence is desired (warmup) [S1, S4, S8, S9, unofficial][S10].
*   Use when structural changes (densification, upsampling) occur during training [S1, S8, S9, unofficial][S10].

**When Not to Use:**
*   Use constant learning rate if the optimization landscape is simple and stable [S4, unofficial].
*   Avoid if the training time is extremely short and the overhead of scheduling is not justified [S10].

## Background
In differentiable volume rendering, learning rate scheduling is adapted to handle radiance field optimization challenges, such as balancing coarse geometry learning with fine detail refinement [S1, S4, unofficial][S10]. It is widely used in NeRF training loops and Gaussian Splatting implementations [S1, S2, S3, S4, unofficial][S10][S11, unofficial].

## Sources
[S1] Show HN: Msplat – 3D Gaussian Splatting training in ~90s on M4 Max, native Metal, https://github.com/rayanht/msplat, fetched 2026-10-26 (unofficial)
[S2] nortonBryan/Clear-plenoxels, https://github.com/nortonBryan/Clear-plenoxels, fetched 2026-10-27 (unofficial)
[S3] NVlabs/InstantSplat, https://github.com/NVlabs/InstantSplat, fetched 2026-10-27 (unofficial)
[S4] gsgen3d/gsgen, https://github.com/gsgen3d/gsgen, fetched 2026-10-27 (unofficial)
[S5] Fhz2346/Neural-Volume-Rendering-and-Surface-Rendering, https://github.com/Fhz2346/Neural-Volume-Rendering-and-Surface-Rendering, fetched 2026-10-27 (unofficial)
[S6] bennyguo/instant-nsr-pl, https://github.com/bennyguo/instant-nsr-pl, fetched 2026-10-27 (unofficial)
[S7] LiuXiangrui/CompGS, https://github.com/LiuXiangrui/CompGS, fetched 2026-10-27 (unofficial)
[S8] Radiance Meshes for Volumetric Reconstruction, https://arxiv.org/abs/2512.04076v1, fetched 2026-10-26 (unofficial)
[S9] GitHub - apchenstu/TensoRF: [ECCV 2022] Tensorial Radiance Fields, a ..., https://github.com/apchenstu/TensoRF, fetched 2026-10-29 (unofficial)
[S10] GRay: Ray Tracing 3D Gaussians Near the Speed of Splats, https://doi.org/10.1145/3804496, fetched 2026-10-29
[S11] A LoD of Gaussians: Unified Training and Rendering for Ultra-Large Scale Reconstruction with External Memory, https://doi.org/10.48550/arXiv.2507.01110, fetched 2026-10-28 (unofficial)
[S12] MapNeRF: Incorporating Map Priors into Neural Radiance Fields for Driving View Simulation, https://doi.org/10.1109/iros55552.2023.10341681, fetched 2026-10-26
[S13] Regularized Multi-Decoder Ensemble for an Error-Aware Scene Representation Network, https://doi.org/10.1109/tvcg.2024.3456357, fetched 2026-10-26
