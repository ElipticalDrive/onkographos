# Multi-step Update (MU)

Also called: MU Two-Stage Strategy

## Overview
Multi-step Update (MU) is a training optimization technique designed to alleviate overfitting and reduce computational overhead in 3D Gaussian Splatting by performing parameter updates every $N$ iterations ($N > 1$) after the densification process [S1]. It distinguishes itself from standard single-view gradient updates by decoupling the frequency of parameter optimization from the iteration count, leveraging the observation that optimization speed naturally slows down after densification, thereby allowing for larger update intervals without degrading rendering quality [S1].

## How it works
**Inputs and Outputs:**
*   **Input:** Current Gaussian scene representation (positions, covariances, opacities, colors), iteration counter, densification status flag [S1].
*   **Output:** Updated Gaussian parameters (every $N$-th iteration) [S1].

**Data Structures:**
*   `iteration_count`: Integer tracking the current training step [G].
*   `densification_complete`: Boolean flag indicating if the densification phase (splitting/pruning) is finished [G].
*   `update_interval`: Integer $N$, the number of iterations between parameter updates [S1].

**Parameters:**
*   $N$: The interval between parameter updates. Must be greater than 1 ($N > 1$) [S1].
*   Typical values: $N=5$ during the initial post-densification phase, increasing to $N=20$ in later stages [S1].
*   Densification completion threshold: Typically between 15,000 and 22,500 iterations [S1].

**Steps:**
1.  **Check Densification Status:** Determine if the densification phase is complete using a fixed iteration threshold between 15,000 and 22,500 iterations [S1].
2.  **Determine Update Interval ($N$):**
    *   If densification is **not** complete: Maintain single-view updates with $N=1$ (standard gradient descent) to ensure rapid optimization and prevent erroneous splits of insufficiently optimized Gaussians [S1].
    *   If densification is **complete**:
        *   If current iteration $\le$ 22,500: Set $N=5$ [S1].
        *   If current iteration $>$ 22,500: Set $N=20$ [S1].
3.  **Accumulate Gradients:** Perform forward and backward passes for the current view(s) to compute gradients [G]. Accumulate gradients in the Gaussian parameter buffers without applying them immediately if $N > 1$ [S1].
4.  **Apply Updates:** If `iteration_count` is a multiple of $N$ (i.e., `iteration_count % N == 0`):
    *   Apply the accumulated gradients to update Gaussian positions, covariances, opacities, and spherical harmonics coefficients [G].
    *   Reset gradient accumulators [G].
5.  **Edge Cases and Pitfalls:**
    *   **Premature Extension:** Extending the update interval ($N > 1$) too early (before densification is complete) causes erroneous splits because Gaussians are not sufficiently optimized [S1].
    *   **Slow Convergence:** Extending the update interval reduces the frequency of gradient updates, which can slow down parameter convergence if applied during the high-velocity optimization phase [S1].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def multi_step_update_training_step(scene, view, iteration, target_image, learning_rate):
    # Step 1: Determine update interval N based on training phase [S1]
    if iteration < 15000:
        N = 1  # Early phase: single-view updates for rapid optimization [S1]
    elif iteration <= 22500:
        N = 5  # Post-densification phase [S1]
    else:
        N = 20  # Late training phase [S1]
    
    # Step 2: Forward and Backward Pass (standard operations) [G]
    rendered_image = forward_render(scene, view)
    loss = mean_squared_error(rendered_image, target_image)
    gradients = compute_gradients(loss, scene)
    
    # Step 3: Gradient Accumulation and Parameter Update [G]
    if N == 1:
        scene.apply_gradients(gradients, learning_rate)
    else:
        scene.accumulate_gradients(gradients)
        if iteration % N == 0:
            scene.apply_gradients(scene.get_accumulated_gradients(), learning_rate)
            scene.reset_gradients()

# Standard helper definitions [G]
def forward_render(scene, view): return render(scene, view)
def mean_squared_error(pred, target): return sum((pred - target)**2) / len(pred)
def compute_gradients(loss, scene): return backward_pass(loss, scene)
def apply_gradients(scene, grads, lr): scene.update(grads, lr)
def accumulate_gradients(scene, grads): scene.grads += grads
def get_accumulated_gradients(scene): return scene.grads
def reset_gradients(scene): scene.grads = 0
```

## Subtopics

### Multi-view Update
A two-stage training strategy that switches from single-view updates to multi-view batching to improve generalization and computational efficiency after densification [S1]. In the early training phase, it maintains single-view updates (batch size 1) to meet rapid optimization requirements during densification [S1]. After densification is complete (specifically between 15,000 and 22,500 iterations), it switches to multi-view batching with an update interval of $N=5$ [S1]. After 22,500 iterations, it further switches to multi-view batching with an update interval of $N=20$ [S1]. A key pitfall is that extending the update interval too early causes erroneous splits because Gaussians are not sufficiently optimized, and slows parameter convergence due to reduced gradient update frequency [S1].

## Operating characteristics
*   **Time Complexity:** Reduces training overhead by decreasing the frequency of parameter updates (applying gradients) after densification [S1].
*   **Memory Complexity:** Requires storage for gradient accumulation buffers if $N > 1$ [G].
*   **Performance:** Achieves better rendering quality while utilizing fewer Gaussians compared to standard 3DGS [S1].
*   **Strengths:** Alleviates overfitting, reduces training overhead, and prevents erroneous splits during the late training phase [S1].
*   **Limitations:** Requires careful tuning of the transition point between densification and post-densification phases; extending the interval too early degrades quality [S1].
*   **When to Use:** Use after the densification phase (splitting/pruning) is complete to improve generalization and efficiency [S1]. Do not use during the early densification phase [S1].

## Background
Multi-step Update was introduced in the paper "Improving Densification in 3D Gaussian Splatting for High-Fidelity Rendering" [S1]. It is part of a set of techniques including Recovery-Aware Pruning (RAP) and Growth Control (GC) designed to improve the densification process in 3D Gaussian Splatting [S1]. The method leverages the observation that optimization speed naturally slows down after densification, allowing for less frequent parameter updates without negative impacts on convergence or split accuracy [S1].

## Sources
[S1] Improving Densification in 3D Gaussian Splatting for High-Fidelity Rendering, https://doi.org/10.48550/arxiv.2508.12313, fetched 2026-10-26
