# Gaussian Primitive Training Schedule


## Overview
The Gaussian Primitive Training Schedule is a condensed optimization procedure for 3D Gaussian Splatting that leverages sufficiently dense initial point clouds to drastically reduce required training iterations [S1]. It replaces the conventional ~300,000-iteration process with a structured 6,000-iteration schedule that inserts intermediate pseudo-view depth optimization [S1]. It is distinguished from standard 3D Gaussian Splatting by skipping densification for the first 1,500 iterations and adjusting the densification frequency to occur once every 500 iterations thereafter [S1].

## How it works
**Inputs and Outputs:**
*   **Input:** A sufficiently dense initial point cloud, a set of input views, and hyperparameters for iteration counts and densification frequency [S1].
*   **Output:** Optimized 3D Gaussian primitives [S1].

**Data Structures:**
*   **Gaussian Primitives:** Standard 3D Gaussian Splatting representation including mean position $\mu$, covariance $\Sigma$ (parameterized as scale $s$ and rotation $r$), opacity $\alpha$, and spherical harmonics coefficients $c_{lm}$ [G].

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

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def gaussian_primitive_training_schedule(initial_point_cloud, input_views):
    # Initialize Gaussian primitives from dense point cloud [G]
    gaussians = init_gaussians(initial_point_cloud)
    optimizer = torch.optim.Adam([p for p in gaussians.values()], lr=1e-3) # [G]
    step = 0
    
    # Phase 1: Initial training for 3,000 iterations [S1]
    for _ in range(3000):
        step += 1
        view = random.choice(input_views) # [G]
        rgb = differentiable_rasterize(gaussians, view.camera) # [G]
        loss = torch.mean(torch.abs(rgb - view.gt_rgb)) # [G]
        loss.backward()
        optimizer.step()
        optimizer.zero_grad()
        
        # Densification: skip first 1,500 iterations [S1]
        # Apply densification (AbsGS strategy) once every 500 iterations [S1]
        if step > 1500 and (step - 1500) % 500 == 0:
            apply_densification(gaussians)
            
    # Generate pseudo views and render RGB images [S1]
    pseudo_views = generate_pseudo_views(input_views) # [G]
    # Perform depth optimization for these pseudo views [S1]
    for pv in pseudo_views:
        depth = render_depth(gaussians, pv.camera) # [G]
        depth_loss = torch.mean(torch.abs(depth - pv.gt_depth)) # [G]
        depth_loss.backward()
        optimizer.step()
        optimizer.zero_grad()
        
    # Phase 2: Final training for another 3,000 iterations [S1]
    for _ in range(3000):
        step += 1
        view = random.choice(input_views)
        rgb = differentiable_rasterize(gaussians, view.camera)
        loss = torch.mean(torch.abs(rgb - view.gt_rgb))
        loss.backward()
        optimizer.step()
        optimizer.zero_grad()
        
        # Continue densification once every 500 iterations [S1]
        if (step - 1500) % 500 == 0:
            apply_densification(gaussians)
            
    return gaussians

# Standard operations [G]
def init_gaussians(points): return standard_3dgs_initialization(points)
def differentiable_rasterize(gaussians, camera): return standard_3dgs_rasterization(gaussians, camera)
def render_depth(gaussians, camera): return standard_3dgs_depth_rasterization(gaussians, camera)
def apply_densification(gaussians): return standard_3dgs_densification(gaussians)
def generate_pseudo_views(input_views): return generate_random_camera_poses(count=10)
```

**Parameters:**
*   `num_iterations_initial`: 3,000 [S1].
*   `num_iterations_final`: 3,000 [S1].
*   `densify_start`: 1,500 iterations [S1].
*   `densify_freq`: 500 iterations [S1].

**Edge Cases and Pitfalls:**
*   **Boundaries:** The densification strategy is disabled for the first 1,500 iterations to allow initial convergence [S1].
*   **Precision:** The method requires a sufficiently dense initial point cloud to achieve satisfactory results within the condensed schedule [S1].

## Subtopics

### [CompGS Training Loop](19915-compgs-training-loop.md)
The CompGS training loop is the optimization procedure for 3D Gaussian Splatting that incorporates auxiliary parameters and adaptive control mechanisms to refine Gaussian primitives. It is distinguished from standard 3D Gaussian Splatting by the explicit management of auxiliary parameters and a specific adaptive control schedule for pruning and growing primitives based on view-dependent error metrics.

## Operating characteristics
*   **Time Complexity:** The total number of training iterations is approximately 6,000, compared to ~300,000 for conventional 3D Gaussian Splatting [S1].
*   **Memory Complexity:** Not given in the sources.
*   **Measured Performance:** Experiments were conducted using an NVIDIA RTX 4090 GPU [S1].
*   **Scaling:** Not given in the sources.
*   **Strengths:** Drastically reduced training iterations while maintaining satisfactory results with dense initialization [S1].
*   **Limitations:** Relies on the availability of a sufficiently dense initial point cloud [S1].
*   **When to use:** When a dense initial point cloud is available and training time reduction is prioritized [S1].
*   **When not:** When the initial point cloud is sparse or of poor quality [G].

## Background
Described in [S1] as a condensed schedule that leverages sufficiently dense point clouds for initialization to significantly reduce training iterations [S1]. The densification strategy used is adapted from AbsGS [S1].

## Sources
[S1] GBR: Generative Bundle Refinement for High-Fidelity Gaussian Splatting With Enhanced Mesh Reconstruction, https://doi.org/10.1109/tcsvt.2025.3596613, fetched 2026-10-29
