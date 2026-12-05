# Two-Stage Multi-Update

Also called: MU Two-Stage Strategy

## Overview
The Two-Stage Multi-Update (MU) strategy is a training optimization technique for 3D Gaussian Splatting that improves rendering fidelity by decoupling the frequency of parameter updates from the iteration count. It addresses the degradation in rendering quality caused by applying multi-update schedules too early in the training process. Unlike standard single-view gradient updates, this method leverages the observation that optimization speed naturally slows down after densification, allowing for larger update intervals without compromising quality [S1]. It builds on [Progressive and Multi-stage Training](9966-progressive-and-multi-stage-training.md) by specifically gating the multi-update cadence to the post-densification phase.

## How it works
The method partitions training into two distinct phases based on the status of the Gaussian densification process (splitting and cloning).

**Inputs and Outputs:**
- **Input:** A set of 3D Gaussians $\{G_i\}$ with attributes (position $\mathbf{p}$, covariance $\mathbf{\Sigma}$, opacity $\alpha$, spherical harmonics coefficients $\mathbf{c}$), camera poses, and a sequence of input images.
- **Output:** Optimized Gaussian attributes and final rendered images.

**Data Structures:**
- **Gaussian Set:** Stores position, scale, rotation, opacity, and color coefficients for each Gaussian primitive.
- **Iteration Counter:** Tracks the current training step $t$.
- **Densification Flag:** A boolean or state indicator representing whether the active densification phase (splitting/cloning based on gradient magnitude or screen-space size) is complete.

**Parameters:**
- **Update Interval ($N$):** The number of iterations between parameter updates. The source specifies a uniform value of $N=5$ [S1].
- **Densification Thresholds:** Standard thresholds for position gradient magnitude and screen-space radius used to trigger splitting/cloning.

**Steps:**
1. **Initialization:** Initialize the Gaussian point cloud from the input images (e.g., using COLMAP points). Set iteration counter $t=0$. Set the update interval $N=1$ (standard update) for the initial phase.
2. **Pre-Densification Phase (Stage 1):**
   - Render the current view using the current Gaussian set.
   - Compute the photometric loss (e.g., L1 loss) and gradient with respect to Gaussian attributes.
   - **Update Cadence:** Perform parameter updates every iteration ($N=1$). This ensures rapid convergence during the initial coarse fitting and densification.
   - **Densification Check:** Evaluate Gaussians for splitting or cloning based on gradient magnitude and screen-space size. If criteria are met, split or clone Gaussians.
   - Increment $t$.
   - Repeat until the densification process is deemed complete (e.g., no more splits/clones occur, or a predefined iteration limit for densification is reached).
3. **Transition:** Upon completion of the densification phase, switch the update cadence to the Multi-Update mode. Set $N=5$ [S1].
4. **Post-Densification Phase (Stage 2):**
   - Render the current view.
   - Compute the photometric loss.
   - **Update Cadence:** Accumulate gradients or skip updates for $N-1$ iterations. Perform the parameter update (gradient descent step) only every $N$-th iteration.
   - **Densification:** Densification is typically disabled or significantly reduced in this stage to stabilize the geometry [S1].
   - Increment $t$.
   - Repeat until convergence.

**Pitfalls:**
- Enabling MU ($N>1$) from the beginning of training significantly degrades rendering quality [S1].
- The negative impact of MU is highest during the initial stages when optimization speed is fast. The benefit of MU (reduced overfitting and computational overhead) only becomes apparent after densification stabilizes [S1].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
# Initialize Gaussians and set parameters
gaussians = initialize_gaussians(input_images)
N = 1  # Initial update interval
densification_complete = False
iteration = 0

# Stage 1: Pre-Densification
while not densification_complete:
    # Render and compute loss
    rendered_image = render(gaussians, camera)
    loss = compute_loss(rendered_image, target_image)
    
    # Compute gradients
    gradients = compute_gradients(loss, gaussians)
    
    # Standard update (every iteration)
    update_gaussians(gaussians, gradients, lr=learning_rate)
    
    # Densification (Split/Clone)
    densification_complete = check_densification(gaussians, gradients)
    if not densification_complete:
        split_and_clone(gaussians, gradients)
    
    iteration += 1

# Stage 2: Post-Densification (Multi-Update)
N = 5  # Set MU interval as per source [S1]

while not converged:
    rendered_image = render(gaussians, camera)
    loss = compute_loss(rendered_image, target_image)
    gradients = compute_gradients(loss, gaussians)
    
    # Multi-Update: Update only every N iterations
    if iteration % N == 0:
        update_gaussians(gaussians, gradients, lr=learning_rate)
    
    iteration += 1
```

## Subtopics

### [Multi-step Update (MU)](23989-multi-step-update-mu.md)
A general technique of performing updates every $N$ iterations to reduce overhead and overfitting. The Two-Stage strategy specifically gates this to the post-densification phase to avoid quality degradation.

## Operating characteristics
- **Time Complexity:** Reduces the number of parameter update steps by a factor of $N$ (e.g., 5x) during the second stage, lowering computational overhead per iteration [S1].
- **Memory Complexity:** No additional memory overhead compared to standard training, as it only changes the update frequency.
- **Performance:** Improves final rendering quality (SSIM, PSNR, LPIPS) compared to single-stage MU or standard training with early MU [S1]. Table 6 in [S1] shows the method achieving SSIM 0.85367, PSNR 27.948, and LPIPS 0.18609 on the tested dataset, outperforming TamingGS and 3DGS-MCMC.
- **Strengths:** Prevents overfitting in the fine-tuning phase; reduces computational cost; improves final fidelity.
- **Limitations:** Requires careful timing of the transition from Stage 1 to Stage 2. Early application of MU degrades quality [S1].

## Background
The Two-Stage Multi-Update strategy was introduced in "Improving Densification in 3D Gaussian Splatting for High-Fidelity Rendering" [S1]. It addresses the observation that while Multi-Update (MU) can reduce overfitting and computational load, its application must be timed correctly relative to the densification process. The method was developed to improve upon standard 3D Gaussian Splatting training loops by integrating a curriculum-like update schedule.

## Sources
[S1] Improving Densification in 3D Gaussian Splatting for High-Fidelity Rendering, https://doi.org/10.48550/arxiv.2508.12313, fetched 2026-10-26
