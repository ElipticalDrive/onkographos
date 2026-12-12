# Accelerated Position Learning Rate Schedule

Also called: accelerated LR schedule

## Overview
The Accelerated Position Learning Rate Schedule is a training optimization technique for 3D Gaussian Splatting that reduces total training iterations from the standard 30,000 to 3,000, achieving up to a 23x speedup while maintaining competitive image quality metrics [S1]. It differs from standard 3D Gaussian Splatting training by explicitly decoupling the position learning rate scheduler's maximum step count from the default 30k timeline, ensuring the learning rate decays appropriately within the shortened budget [S1]. Unlike methods that rely solely on densification heuristics, this schedule focuses on temporal alignment of the optimizer's decay curve with the accelerated iteration count [S1].

## How it works
**Inputs and Outputs:**
*   **Input:** Standard 3D Gaussian Splatting training configuration with a reduced iteration budget [S1].
*   **Output:** Trained 3D Gaussians with optimized positions, scales, rotations, opacities, and colors, achieved in significantly fewer iterations [S1].

**Data Structures:**
The core data structure is the position learning rate scheduler, which maps an iteration index $t$ to a learning rate value $\eta_t$ [G].

**Steps:**
1.  **Initialize Training Budget:** Set the total number of training iterations to 3,000 [S1].
2.  **Configure Scheduler:** Adjust the position learning rate scheduler's maximum step parameter to 3,000 to align with the reduced budget [S1].
3.  **Set Learning Rate Bounds:** Configure the initial position learning rate to 0.00004 and the final position learning rate to 0.000002 [S2].
4.  **Run Optimization:** Execute the standard 3D Gaussian Splatting optimization loop for 3,000 iterations [S1].
5.  **Handle Densification (Variant Specific):** If using the variant described in [S2], remove the pruning of large Gaussians and rely on the splitting mechanism to optimize regions covered by large Gaussians [S2]. Use the gradient threshold of 0.0003 for Exponential Moving Average of Squared gradients (EAS) checks and reset opacity for Gaussians below 0.05 [S2].

**Formulas:**
The position learning rate decays linearly over the training steps [G]:
$$\eta_t = \eta_{\text{init}} + (\eta_{\text{final}} - \eta_{\text{init}}) \times \frac{t}{T_{\text{max}}}$$
where $t$ is the current iteration index, $T_{\text{max}}$ is the scheduler maximum step (3,000), $\eta_{\text{init}}$ is the initial learning rate, and $\eta_{\text{final}}$ is the final learning rate [G].

**Parameters:**
*   **Total Training Iterations ($T_{\text{total}}$):** 3,000 [S1].
*   **Scheduler Maximum Step ($T_{\text{max}}$):** 3,000 [S1].
*   **Initial Position Learning Rate ($\eta_{\text{init}}$):** 0.00004 [S2].
*   **Final Position Learning Rate ($\eta_{\text{final}}$):** 0.000002 [S2].
*   **Gradient Threshold for EAS:** 0.0003 [S2].
*   **Opacity Reset Threshold:** 0.05 [S2].

**Edge Cases and Pitfalls:**
*   **Mismatched Scheduler Steps:** Applying the original 30,000-step position learning rate schedule to a 3,000-iteration budget keeps the learning rate too high for most of the training process [S1]. This prevents Gaussians from converging to stable configurations and degrades all quality metrics [S1].
*   **Large Gaussian Pruning:** In the variant described by [S2], pruning large Gaussians must be disabled [S2]. The method relies on splitting to refine these regions, and pruning them prematurely leads to suboptimal coverage [S2].

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def accelerated_position_lr_schedule(total_iterations=3000, lr_init=0.00004, lr_final=0.000002):
    """
    Generates the position learning rate for accelerated 3D Gaussian Splatting training.
    
    Args:
        total_iterations (int): Total number of training steps (default 3000).
        lr_init (float): Initial learning rate (default 0.00004).
        lr_final (float): Final learning rate (default 0.000002).
        
    Returns:
        function: A callable that returns the learning rate for a given iteration.
    """
    max_step = total_iterations
    
    def get_lr(iteration):
        t = max(0, min(iteration, max_step))
        lr = lr_init + (lr_final - lr_init) * (t / max_step)
        return lr
    
    return get_lr

# Usage in training loop
scheduler = accelerated_position_lr_schedule()
for step in range(3000):
    lr = scheduler(step)
    # Apply lr to position optimizer parameters
    # ... standard 3DGS optimization steps ...
```

## Subtopics

### Hyperparameter Configuration for EAS and Position Learning
This variant integrates specific hyperparameter settings for Exponential Moving Average of Squared gradients (EAS) and position learning [S2]. It sets apart from standard densification by removing large Gaussian pruning and relying on splitting for coverage refinement [S2]. Choose it when using the accelerated schedule to maintain fidelity during shorter training windows [S2].

## Operating characteristics
*   **Time Complexity:** Reduces training time by up to 23x compared to standard 3D Gaussian Splatting (3,000 vs. 30,000 iterations) [S1].
*   **Memory Complexity:** Memory usage scales with the Gaussian count, which varies based on densification behavior and hyperparameters [S1].
*   **Performance:** Achieves competitive SSIM and LPIPS scores, though PSNR may be slightly lower than extended training methods [S1]. Image quality largely saturates with respect to other hyperparameters (like split factor $\alpha=0.5$) when using this accelerated schedule [S1].
*   **Strengths:** Significant reduction in training time without requiring architectural changes to the renderer or Gaussian primitives [S1].
*   **Limitations:** The accelerated schedule is sensitive to the alignment of the scheduler's maximum step with the total iteration count [S1]. Mismatching these leads to poor convergence [S1]. It may not achieve the absolute highest PSNR compared to very long training runs, trading peak PSNR for speed [S1].

## Background
The Accelerated Position Learning Rate Schedule was introduced in the context of faster 3D Gaussian Splatting convergence, specifically in the paper "Faster 3D Gaussian Splatting Convergence via Structure-Aware Densification" [S1]. It addresses the observation that the standard 30,000-iteration training regime is often excessive for many scenes and that the position learning rate schedule is a key factor in convergence speed [S1]. The method was developed to allow for rapid prototyping and training of 3D Gaussian Avatars and static scenes by aligning the optimizer's decay curve with a reduced iteration budget [S1].

## Sources
[S1] Faster 3D Gaussian Splatting Convergence via Structure-Aware Densification, https://doi.org/10.1145/3799902.3811212, fetched 2026-10-30
[S2] Improving Densification in 3D Gaussian Splatting for High-Fidelity Rendering, https://doi.org/10.48550/arxiv.2508.12313, fetched 2026-10-26
