# Two-Stage Multi-Update

Also called: MU Two-Stage Strategy

## Overview
The Two-Stage Multi-Update (MU) strategy is a training optimization technique for 3D Gaussian Splatting that applies parameter updates at a reduced frequency to avoid degrading rendering quality [S1]. It distinguishes itself from sibling methods by strictly managing the update cadence of existing Gaussian attributes rather than adjusting resolution, SH degree, or geometry creation [S1].

## How it works
The method partitions the training timeline into two distinct phases based on the densification status of the Gaussian point cloud [G]. The core mechanism involves enabling a Multi-Update (MU) schedule, where parameter updates are performed every $N$ iterations rather than every iteration [S1].

**Inputs and Outputs:**
*   **Input:** The current state of the 3D Gaussian scene (positions, covariances, opacities, colors) and the training iteration counter [G].
*   **Output:** Updated Gaussian attributes and the training state for the next iteration [G].

**Data Structures:**
*   `iteration`: Integer counter of the current training step.
*   `densification_complete`: Boolean flag indicating whether the densification phase has finished.
*   `update_interval`: Integer $N$, the number of iterations between parameter updates.

**Parameters:**
*   **Update Interval ($N$):** Set uniformly to 5 [S1].

**Steps:**
1.  **Initialization:** Start training with standard per-iteration gradient updates (MU disabled, $N=1$) [G].
2.  **Densification Phase:** Perform standard densification operations (splitting, cloning, culling) and gradient updates every iteration [G].
3.  **Stage Transition:** Detect when the densification process is complete. Set `densification_complete` to `True` [G].
4.  **Stage 2 (Multi-Update):** Enable the MU schedule. Set `update_interval` to 5 [S1].
5.  **Update Logic:** For each iteration $i$: if `densification_complete` is `False`, perform standard update every iteration; if `True`, perform parameter update only when $i \pmod{5} == 0$ [S1].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def train_two_stage_mu(scene, dataset, total_iterations, densification_threshold):
    update_interval = 1
    densification_complete = False
    lr = 0.0001
    
    for i in range(total_iterations):
        # 1. Forward pass and loss computation
        camera = dataset.get_camera(i)
        gt_image = dataset.get_gt_image(i)
        rendered_image = scene.render(camera)
        loss = sum((rendered_image - gt_image) ** 2) / len(rendered_image)
        
        # 2. Backpropagation to compute gradients
        gradients = compute_gradients(loss)
        
        # 3. Densification logic
        if i < densification_threshold:
            densify_gaussians(scene, gradients)
        else:
            if not densification_complete:
                densification_complete = True
                update_interval = 5  # Enable MU with interval 5 [S1]
        
        # 4. Parameter update
        if i % update_interval == 0:
            scene.update_parameters(gradients, lr)
        
        # 5. Structure maintenance
        prune_gaussians(scene)

# Standard operations [G]
def compute_gradients(loss): return loss.backward()
def densify_gaussians(scene, grads): scene.split_clone_cull(grads)
def prune_gaussians(scene): scene.remove_opaque()
def scene.update_parameters(grads, lr): scene.apply_optimizer(grads, lr)
```

**Edge Cases and Pitfalls:**
*   **Early MU Enablement:** Enabling MU from the beginning of training significantly degrades rendering quality [S1].
*   **Gradual Diminishing Impact:** The negative impact of MU on rendering quality gradually diminishes as the densification process progresses [S1].

## Subtopics

### [Multi-step Update (MU)](23989-multi-step-update-mu.md)
Multi-step Update (MU) is a training optimization technique designed to alleviate overfitting and reduce computational overhead in 3D Gaussian Splatting by performing parameter updates every $N$ iterations ($N > 1$) after the densification process. It distinguishes itself from standard single-view gradient updates by decoupling the frequency of parameter optimization from the iteration count, leveraging the observation that optimization speed naturally slows down after densification, thereby allowing for larger update intervals without degrading rendering quality.

## Operating characteristics
*   **Performance:** Improves rendering quality (SSIM, PSNR, LPIPS) when enabled at the end of densification, outperforming single-stage MU and standard training under the same Gaussian budget [S1].
*   **Limitations:** Requires careful timing of the transition from Stage 1 to Stage 2; enabling MU too early degrades quality [S1].
*   **When to Use:** When training 3D Gaussian Splatting models and aiming to improve final rendering quality without changing the Gaussian budget [S1].
*   **When Not to Use:** During the initial densification phase, as it significantly degrades rendering quality [S1].

## Background
The Two-Stage Multi-Update strategy was introduced in "Improving Densification in 3D Gaussian Splatting for High-Fidelity Rendering" [S1]. The method builds on the principles of [Progressive and Multi-stage Training](9966-progressive-and-multi-stage-training.md) by decoupling the optimization objectives and relaxing constraints (update frequency) after the initial high-frequency learning phase [G].

## Sources
[S1] Improving Densification in 3D Gaussian Splatting for High-Fidelity Rendering, https://doi.org/10.48550/arxiv.2508.12313, fetched 2026-10-26
