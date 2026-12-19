# Motion Blur via Sub-frame Optimization

Also called: ExBluRF Blur Formulation, Motion Blur via Subframe Accumulation, Subframe Accumulation, Temporal Accumulation for Motion Blur

## Overview
This method models motion blur in radiance fields by approximating the continuous integral of ray accumulation over the shutter open time as a finite sum of $N$ intermediate sub-frames, jointly optimizing sub-frame camera poses with the radiance field [S1]. It sets itself apart from synthetic motion blur simulation [Synthetic Motion Blur Simulation](20910-synthetic-motion-blur-simulation.md) by treating motion blur as a learnable optimization problem for camera trajectories rather than a post-processing or fixed-transform rendering step [S1].

## How it works
**Inputs and Outputs:**
*   **Inputs:** A set of training views with blurry images; initial camera poses estimated via COLMAP [S1].
*   **Outputs:** A radiance field model and optimized latent camera trajectories for each training view [S1].

**Data Structures:**
*   **Control Points ($\hat{\mathbf{p}}_j$):** Represented in the Lie algebra $se(3)$, these define the Bézier curve for the camera trajectory. There are $M+1$ control points per view [S1].
*   **Sub-frame Indices:** Integers $i=1 \dots N$ representing the temporal samples within the shutter interval [S1].

**Parameters:**
*   $N$: Number of intermediate sub-frames. Typical value: 21 [S1].
*   $M$: Order of the Bézier curve. Typical value: 7 [S1].
*   $\tau_o, \tau_c$: Shutter open and close times [S1].

**Algorithm:**
1.  **Initialization:** Initialize control points $\hat{\mathbf{p}}_j$ using camera poses estimated by COLMAP [S1].
2.  **Trajectory Definition:** For each training view, optimize the latent camera trajectory (control points $\hat{\mathbf{p}}_j$) independently [S1].
3.  **Temporal Sampling:** Define the time $\tau_i$ for each sub-frame $i$ using linear interpolation over the shutter interval:
    $$ \tau_i = \tau_o + \frac{i-1}{N-1} (\tau_c - \tau_o) $$
    where $\tau_i$ is the time of the $i$-th sub-frame [S1].
4.  **Pose Interpolation:** Compute the camera pose $\mathbf{p}_{\tau_i}$ at time $\tau_i$ using a Bézier curve of order $M$ in the Lie algebra $se(3)$:
    $$ \mathbf{p}_{\tau_i} = \sum_{j=0}^{M} \binom{M}{j} (1-\tau'_i)^{M-j} (\tau'_i)^j \cdot \hat{\mathbf{p}}_j $$
    where $\tau'_i = \frac{\tau_i - \tau_o}{\tau_c - \tau_o}$ is the normalized time [S1].
5.  **Rendering and Accumulation:** For each training view, compute the blurred RGB color $\hat{\mathbf{C}}_B(\mathbf{x})$ by accumulating radiance along rays $\mathbf{r}_{\tau_i}(\mathbf{x})$ for each sub-frame $i=1 \dots N$. The origin of $\mathbf{r}_{\tau_i}(\mathbf{x})$ is the 3D location of the camera at $\tau_i$, and the direction is defined by the view geometry [S1]. The final blurred color is approximated as:
    $$ \hat{\mathbf{C}}_B(\mathbf{x}) \approx \frac{1}{N} \sum_{i=1}^{N} \hat{\mathbf{C}}(\mathbf{r}_{\tau_i}(\mathbf{x})) $$
    [S1].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def optimize_motion_blur_radiance_field(training_views, N=21, M=7):
    """
    Optimizes radiance field and camera trajectories for motion blur.
    """
    # 1. Initialize control points using COLMAP poses
    # Each view has its own independent trajectory
    control_points = {} 
    for view in training_views:
        initial_poses = get_colmap_poses(view)
        # Initialize M+1 control points in se(3) Lie algebra
        control_points[view.id] = initialize_bezier_control_points(initial_poses, M)

    # 2. Define shutter interval
    tau_o = 0.0
    tau_c = 1.0
    
    # 3. Optimization Loop
    for iteration in range(max_iterations):
        loss = 0.0
        for view in training_views:
            # Get optimized control points for this view
            p_hat = control_points[view.id]
            
            # 4. Render Sub-frames
            accumulated_radiance = 0.0
            for i in range(1, N + 1):
                # Calculate normalized time
                tau_prime_i = (tau_o + (i - 1) / (N - 1) * (tau_c - tau_o) - tau_o) / (tau_c - tau_o)
                
                # Calculate camera pose at tau_i using Bézier curve in se(3)
                pose_tau_i = evaluate_bezier_curve_se3(p_hat, M, tau_prime_i)
                
                # Generate ray for this sub-frame
                ray = generate_ray(view.camera_intrinsics, pose_tau_i, view.pixel_coordinates)
                
                # Query radiance field for color and density
                color, density = query_radiance_field(ray, pose_tau_i)
                
                accumulated_radiance += color
            
            # 5. Compute Blurred Color
            blurred_color = accumulated_radiance / N
            
            # 6. Compute Loss against ground truth blurry image
            gt_color = view.blurry_image
            loss += mse_loss(blurred_color, gt_color)
        
        # 7. Backpropagate and Update
        # Gradients flow to both radiance field parameters and control points
        update_radiance_field(loss)
        update_control_points(loss, control_points)

    return control_points, radiance_field
```

**Edge Cases and Pitfalls:**
*   **Precision:** The method requires heavy computation for extreme camera motion blur, increasing memory consumption and training time by $O(N)$ compared to sharp images [S1].
*   **Boundaries:** The number of sub-frames $N$ must be large enough to keep the latent 3D scene sharp when motion is extreme [S1].
*   **Initialization:** While no prior assumption is strictly required, initializing control points with COLMAP poses ensures better convergence [S1].

## Subtopics

### DyBluRF
DyBluRF captures camera trajectory and object motion by discretizing exposure time into multiple timestamps and learning camera poses at these timestamps [S3, unofficial]. It uses an MLP to predict global DCT trajectories of scene objects to simulate motion blur along the exposure time [S3, unofficial]. To enhance temporal consistency, it adopts a cross-time rendering approach, modeling scene correlations across multiple input views and integrating scene information from other frames into the target frame [S3, unofficial]. It also introduces data-driven priors, specifically Extreme Value Constraints for depth and optical flow maps, to mitigate inaccuracies from blurry images [S3, unofficial].

## Operating characteristics
*   **Time Complexity:** Training time increases by a factor of $O(N)$ compared to training radiance fields on sharp images, as $N$ rays are shot to synthesize a single blurry pixel [S1].
*   **Memory Complexity:** Memory consumption increases by $O(N)$ due to the accumulation of gradients and intermediate renders for each sub-frame [S1].
*   **Performance:** Tested on a single NVIDIA RTX Quadro RTX 8000, training for 200k iterations with a batch size of 25k rays [S1].
*   **Strengths:** Jointly optimizes sub-frame camera poses with the radiance field, allowing for accurate modeling of extreme motion blur [S1].
*   **Limitations:** Computationally expensive; requires careful selection of $N$ based on motion intensity [S1].

## Background
The method was introduced in "ExBluRF: Efficient Radiance Fields for Extreme Motion Blurred Images" [S1]. It addresses the limitation of prior works that modeled blur using camera trajectories in light fields or video, by instead optimizing each training view's latent camera trajectory independently [S1]. The approach leverages Bézier curves in the Lie algebra $se(3)$ to parameterize smooth 6-DOF camera motion [S1].

## Sources
[S1] ExBluRF: Efficient Radiance Fields for Extreme Motion Blurred Images, https://arxiv.org/abs/2309.08957v3, fetched 2026-10-27
[S2] Chapter 7 - Advanced Computer Graphics - VTK, https://examples.vtk.org/site/VTKBook/07Chapter7/, fetched 2026-10-29 (book)
[S3] Dynamic Scene Reconstruction: Recent Advance in Real-time Rendering and Streaming, https://doi.org/10.48550/arXiv.2503.08166, fetched 2026-10-29 (unofficial)
