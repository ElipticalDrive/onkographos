# Per-Parameter Learning Rate Scheduling

Also called: Feature LR, Learning Rate for Gaussian Scaling, Opacity LR, Other Learning Rate Adjustments, Rotation LR, Scaling LR

## Overview
Per-parameter learning rate scheduling adjusts distinct learning rates for specific parameter groups (scaling, opacity, rotation, and features) in each training iteration [S2, unofficial]. This method addresses the varying sensitivity of Gaussian Splatting primitives to different parameter updates, where inappropriate rates for scaling can cause numerical instability or poor convergence [S1]. It differs from uniform scheduling by allowing independent tuning of geometric stability against appearance fidelity [S2, unofficial].

## How it works
**Inputs and Outputs:**
- **Inputs:** The set of trainable parameters $\Theta = \{\theta_{pos}, \theta_{scale}, \theta_{rot}, \theta_{opacity}, \theta_{feat}\}$; the current iteration $i$; the total iterations $N$; and a configuration map $C$ defining the base learning rate and schedule for each parameter group [S2, unofficial].
- **Outputs:** Updated parameter values $\Theta'$ after one optimization step.

**Data Structures:**
The optimizer maintains separate state buffers for each parameter group if using adaptive optimizers like Adam [G]. The learning rate configuration is a dictionary or struct mapping parameter group names to their base learning rate and schedule type [S2, unofficial].

**Numbered Steps:**
1. **Compute Gradients:** Calculate gradients $\nabla_{\theta}$ for each parameter group $\theta \in \Theta$ with respect to the loss function $\mathcal{L}$ [G].
2. **Retrieve Base Learning Rate:** For each parameter group $\theta$, retrieve its base learning rate $\eta_{base}$ from $C$ [S2, unofficial].
3. **Apply Schedule:** Compute the current learning rate $\eta_i$ for each group based on its schedule function $S(i, \eta_{base})$ [S2, unofficial].
   - For constant schedules: $\eta_i = \eta_{base}$ [G].
   - For cosine decay: $\eta_i = \eta_{base} \cdot \frac{1}{2}(1 + \cos(\frac{i}{N}\pi))$ [G].
   - For stepwise constant (e.g., DashGaussian): $\eta_i = \eta_{base}$ during the LR optimization stage, then decay from the iteration $i = \arg\min_i \lfloor r(i) \rfloor = 1$ [S3].
4. **Update Parameters:** Apply the optimizer step using the group-specific $\eta_i$ [G].

**Formulas:**
- **Cosine Decay:**
  $$ \eta_i = \eta_{base} \cdot \frac{1}{2} \left( 1 + \cos\left( \frac{i}{N} \pi \right) \right) $$
  Where $i$ is the current iteration and $N$ is the total number of iterations [G].
- **Stepwise Constant (DashGaussian):**
  $$ \eta_i = \begin{cases} \eta_{initial} & \text{if } i < i_{threshold} \\ \eta_{initial} \cdot \text{decay\_factor} & \text{if } i \ge i_{threshold} \end{cases} $$
  Where $i_{threshold}$ is defined by the iteration $i = \arg\min_i \lfloor r(i) \rfloor = 1$ [S3].

**Parameters with Typical Values:**
- **Scaling LR:** The most critical parameter [S1].
  - Recommended: $0.005$ [S1].
  - Optimal range: $[10^{-3}, 10^{-6}]$ [S2, unofficial].
  - High value pitfall: $0.05$ increases training time by 2-3x with similar PSNR [S1].
- **Positional LR:** Often cosine-decayed [S4, unofficial]. In DashGaussian, held constant during LR stage [S3].
- **Feature LR:** Setting to $0$ has negligible impact on speed or quality [S2, unofficial].
- **Opacity/Rotation LR:** Less impactful on final quality than scaling/position but useful for stability [S2, unofficial].

**Edge Cases and Pitfalls:**
- **Numerical Instability:** High learning rates for scaling can cause NaN values during optimization [S1].
- **Scale Distribution Degradation:** Large scaling learning rates cause a bimodal distribution: some Gaussians become negligibly small (contributing nothing) and others excessively large (increasing computational load) [S1].
- **Temporal Drift:** In dynamic scenes, failing to decay temporal parameters (acceleration, canonical time) can cause drifting; these should be cosine-decayed to zero between specific iterations (e.g., 25k-30k) [S4, unofficial].
- **Batch Size Scaling:** When increasing batch size, use the Sqrt scaling rule to maintain update cosine similarity and magnitude, as constant or linear scaling rules fail to preserve trajectory [S5].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def update_per_parameter_lr(optimizer, params, iteration, total_iterations, lr_config):
    """
    Updates parameters using per-group learning rates.
    
    Args:
        optimizer: An optimizer instance (e.g., Adam) with separate state per param group.
        params: Dict of parameter groups: {'pos', 'scale', 'opacity', 'rotation', 'feat'}.
        iteration: Current iteration index i.
        total_iterations: Total iterations N.
        lr_config: Dict mapping param group name to {'base': float, 'schedule': str, 'threshold': int (optional)}.
    """
    for idx, (group_name, param_group) in enumerate(params.items()):
        config = lr_config[group_name]
        base_lr = config['base']
        schedule_type = config['schedule']
        
        if schedule_type == 'constant':
            current_lr = base_lr
        elif schedule_type == 'cosine':
            current_lr = base_lr * 0.5 * (1 + math.cos((iteration / total_iterations) * math.pi))
        elif schedule_type == 'stepwise_constant':
            threshold = config.get('threshold', 1) # [G] Default threshold from DashGaussian evidence
            current_lr = base_lr if iteration < threshold else base_lr * 0.1 # [G] Standard decay factor applied after threshold
        elif schedule_type == 'exponential':
            decay_rate = config.get('decay_rate', 0.01) # [G] Default decay rate for velocity schedule
            current_lr = base_lr * math.exp(-decay_rate * iteration)
        else:
            current_lr = base_lr
            
        optimizer.param_groups[idx]['lr'] = current_lr # [G] Assumes standard optimizer interface
        
    optimizer.step()
```

## Subtopics

### [gscache_optimize_level](18364-gscache-optimize-level.md)
Performs parameter update, structural maintenance (densification/pruning), and state reset for a specific optimization level within the gscache radiance field training loop. It differs from standard NeRF optimization by explicitly managing multi-level Gaussian hierarchies and integrating densification/pruning logic directly into the per-level update cycle rather than as a separate global phase. It is chosen when training requires adaptive scene complexity management across multiple resolutions.

### Stepwise Constant Learning Rate Schedule
Modifies the positional learning rate schedule to align with DashGaussian's two-stage (LR/HR) optimization, holding it constant during LR training and decaying it only after a specific iteration threshold [S3]. It is chosen when rapid convergence in low-resolution stages is prioritized over smooth optimization trajectories.

### Gaussian Scale Learning Rate Tuning
An optimization strategy for Gaussian scale parameters, investigating how learning rate magnitude affects convergence, numerical stability, and scale distribution [S1]. It is chosen to prevent the formation of excessively large or negligibly small Gaussians [S1].

### Staged Optimization
Jointly optimizes spatial, temporal, and appearance parameters with distinct schedules [S4, unofficial]. It is chosen for dynamic scenes to prevent temporal support drift by cosine-decaying acceleration, canonical time, and log-duration to zero between iterations 25k and 30k, while velocity follows exponential decay [S4, unofficial].

### Sqrt Learning Rate Scaling Rule
A learning rate scaling rule proposed to maintain high update cosine similarity and similar update magnitude when switching to larger training batch sizes [S5]. It is chosen over constant or linear scaling rules when scaling up batch sizes to ensure training trajectory consistency [S5].

## Operating characteristics
- **Time Complexity:** Per-parameter scheduling adds negligible overhead to the optimization step (dictionary lookup and scalar multiplication) [G]. Using a scaling LR of 0.05 increases training time by a factor of 2-3 compared to 0.005 with similar PSNR [S1].
- **Memory Complexity:** No additional memory overhead compared to uniform scheduling, as it only affects the scalar learning rate value used in the optimizer's update rule [G].
- **Measured Performance:** Setting feature LR to 0 does not significantly change speed or quality [S2, unofficial].
- **Strengths:** Prevents numerical instability in sensitive parameters (scaling); allows fine-grained control over geometric vs. appearance convergence; improves stability in dynamic scenes via staged temporal decay [S4, unofficial].
- **When to Use:** When training Gaussian Splatting or radiance fields where parameter sensitivity varies significantly; when using large batch sizes (use Sqrt rule) [S5]; in dynamic scenes requiring temporal stability [S4, unofficial].

## Background
Per-parameter learning rate scheduling in the context of 3D Gaussian Splatting and radiance fields emerged as researchers identified that uniform learning rates were suboptimal for the heterogeneous nature of Gaussian parameters [G]. Subsequent works like I3DGS [S2, unofficial] and 3DGR-CT [S1] demonstrated that scaling parameters are highly sensitive to learning rate magnitude, requiring values in the range of $10^{-3}$ to $10^{-6}$ or specifically tuned constants like 0.005. DashGaussian [S3] introduced stepwise constant schedules for positional learning to accelerate low-resolution training. L4D [S4, unofficial] extended this to dynamic scenes with staged optimization for temporal parameters. The Sqrt scaling rule [S5] was proposed to address batch size scaling issues in large-scale training.

## Sources
[S1] 3DGR-CT: Sparse-view CT reconstruction with a 3D Gaussian representation, https://doi.org/10.1016/j.media.2025.103585, fetched 2026-10-26
[S2] I3DGS: Improve 3D Gaussian Splatting from Multiple Dimensions, https://arxiv.org/abs/2405.06408v1, fetched 2026-10-26 (unofficial)
[S3] DashGaussian: Optimizing 3D Gaussian Splatting in 200 Seconds, https://doi.org/10.1109/cvpr52734.2025.01041, fetched 2026-10-31
[S4] Mobile-4DGS: Unified Static-Dynamic Real-time Mobile Gaussian Splatting, https://arxiv.org/abs/2610.05289, fetched 2026-10-29 (unofficial)
[S5] On Scaling Up 3D Gaussian Splatting Training, https://doi.org/10.1007/978-3-031-91989-3_2, fetched 2026-10-26
