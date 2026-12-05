# Gaussian Primitive Training Schedule

Also called: CompGS Training Loop

## Overview
The Gaussian Primitive Training Schedule is a condensed optimization procedure for 3D Gaussian Splatting that leverages dense initial point clouds to drastically reduce the required training iterations [S1]. It solves the problem of excessive training time in conventional 3D Gaussian Splatting by replacing the standard 300,000-iteration process with a structured 6,000-iteration schedule involving intermediate pseudo-view depth optimization [S1]. It is distinguished from standard 3D Gaussian Splatting by its explicit management of auxiliary parameters and a specific adaptive control schedule for pruning and growing primitives based on view-dependent error metrics [S1].

## How it works
**Inputs and Outputs:**
*   **Input:** A sufficiently dense initial point cloud (typically derived from structure-from-motion or depth estimation), a set of input views, and hyperparameters for iteration counts and densification frequency.
*   **Output:** Optimized 3D Gaussian primitives (positions, scales, rotations, opacities, spherical harmonics coefficients) and auxiliary parameters.

**Data Structures:**
*   **Gaussian Primitives:** Standard 3DGS representation including mean position $\mu$, covariance $\Sigma$ (or scale $s$ and rotation $r$), opacity $\alpha$, and spherical harmonics coefficients $c_{lm}$.
*   **Auxiliary Parameters:** Specific to the CompGS variant, updated via a separate optimizer [S1].

**Numbered Steps:**
1.  **Initialization:** Initialize the scene with a sufficiently dense point cloud [S1].
2.  **Initial Training Phase:** Train the Gaussian primitives for 3,000 iterations [S1].
    *   During the first 1,500 iterations, do not apply the densification strategy [S1].
    *   After 1,500 iterations, apply densification once every 500 iterations [S1].
    *   The densification strategy follows the method described in AbsGS [S1].
3.  **Pseudo-View Generation:** Render RGB images for pseudo views from the current Gaussian state [S1].
4.  **Depth Optimization:** Perform depth optimization for these pseudo views [S1].
5.  **Final Training Phase:** Train for another 3,000 iterations [S1].
    *   Continue applying densification once every 500 iterations [S1].
    *   Update auxiliary parameters via a separate optimizer [S1].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def gaussian_primitive_training_schedule(initial_point_cloud, input_views, num_iterations_initial=3000, num_iterations_final=3000, densify_start=1500, densify_freq=500):
    """
    Executes the condensed training schedule for 3D Gaussian Splatting with dense initialization.
    """
    # Initialize Gaussians from dense point cloud
    gaussians = initialize_gaussians(initial_point_cloud)
    
    # Separate optimizer for auxiliary parameters if applicable
    aux_optimizer = create_optimizer(gaussians.auxiliary_params)
    
    # Initial Training Phase
    for i in range(1, num_iterations_initial + 1):
        # Sample a random view from input_views
        view = sample_random_view(input_views)
        
        # Render RGB image
        rgb_image = render_gaussians(gaussians, view)
        
        # Compute loss against ground truth
        loss = compute_loss(rgb_image, view.gt_rgb)
        
        # Backpropagate to update Gaussians
        gaussians.optimizer.step(loss)
        
        # Update auxiliary parameters if applicable
        if hasattr(gaussians, 'auxiliary_params'):
            aux_loss = compute_aux_loss(gaussians)
            aux_optimizer.step(aux_loss)
        
        # Densification Strategy
        if i > densify_start and (i - densify_start) % densify_freq == 0:
            apply_densification_absgs(gaussians)
            
    # Pseudo-View Generation and Depth Optimization
    pseudo_views = generate_pseudo_views(gaussians, input_views)
    for pseudo_view in pseudo_views:
        # Render depth from current Gaussians
        depth_image = render_depth(gaussians, pseudo_view)
        # Perform depth optimization (details depend on specific depth loss/optimizer)
        optimize_depth(depth_image, pseudo_view.gt_depth)
        
    # Final Training Phase
    for i in range(1, num_iterations_final + 1):
        view = sample_random_view(input_views)
        rgb_image = render_gaussians(gaussians, view)
        loss = compute_loss(rgb_image, view.gt_rgb)
        gaussians.optimizer.step(loss)
        
        if hasattr(gaussians, 'auxiliary_params'):
            aux_loss = compute_aux_loss(gaussians)
            aux_optimizer.step(aux_loss)
            
        if (i - 1) % densify_freq == 0: # Adjusted for relative iteration count
            apply_densification_absgs(gaussians)
            
    return gaussians
```

**Parameters:**
*   `num_iterations_initial`: 3,000 [S1].
*   `num_iterations_final`: 3,000 [S1].
*   `densify_start`: 1,500 iterations [S1].
*   `densify_freq`: 500 iterations [S1].

**Edge Cases and Pitfalls:**
*   **Precision:** The method relies on the quality of the initial dense point cloud. Poor initialization may lead to suboptimal results despite the condensed schedule [S1].
*   **Boundaries:** The densification strategy is disabled for the first 1,500 iterations to allow initial convergence [S1].
*   **Degenerate Input:** If the initial point cloud is not sufficiently dense, the reduction in iterations may not be achievable [S1].

## Subtopics

### [CompGS Training Loop](19915-compgs-training-loop.md)
The CompGS training loop is the optimization procedure for 3D Gaussian Splatting that incorporates auxiliary parameters and adaptive control mechanisms to refine Gaussian primitives. It solves the problem of static Gaussian initialization by iteratively updating positions, scales, opacities, colors, and auxiliary features through a differentiable rendering pipeline. It is distinguished from standard 3D Gaussian Splatting by the explicit management of auxiliary parameters (updated via a separate optimizer) and a specific adaptive control schedule for pruning and growing primitives based on view-dependent error metrics.

## Operating characteristics
*   **Time Complexity:** The total number of training iterations is approximately 6,000, compared to ~300,000 for conventional 3D Gaussian Splatting [S1]. This represents a significant reduction in training time.
*   **Memory Complexity:** Not given in the sources.
*   **Measured Performance:** Experiments were conducted using an NVIDIA RTX 4090 GPU [S1].
*   **Scaling:** The method scales with the density of the initial point cloud and the number of input views.
*   **Strengths:** Drastically reduced training time while maintaining satisfactory results [S1].
*   **Limitations:** Relies on the availability of a sufficiently dense initial point cloud [S1].
*   **When to use:** When training time is a critical constraint and a dense initial point cloud is available.
*   **When not:** When the initial point cloud is sparse or of poor quality.

## Background
The method originates from the GBR (Generative Bundle Refinement) paper, which proposes a high-fidelity Gaussian Splatting approach with enhanced mesh reconstruction [S1]. It builds on the observation that dense initial point clouds allow for a significant reduction in training iterations [S1]. The densification strategy used is adapted from AbsGS [S1].

## Sources
[S1] GBR: Generative Bundle Refinement for High-Fidelity Gaussian Splatting With Enhanced Mesh Reconstruction, https://doi.org/10.1109/tcsvt.2025.3596613, fetched 2026-10-29
