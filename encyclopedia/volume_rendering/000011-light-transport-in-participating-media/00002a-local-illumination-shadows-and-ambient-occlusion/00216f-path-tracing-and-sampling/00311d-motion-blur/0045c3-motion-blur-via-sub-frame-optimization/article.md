# Motion Blur via Sub-frame Optimization

Also called: ExBluRF Blur Formulation, Motion Blur via Subframe Accumulation, Subframe Accumulation, Temporal Accumulation for Motion Blur

## Overview
This method models motion blur in radiance fields by approximating the continuous integral of ray accumulation over the shutter open time as a finite sum of $N$ intermediate sub-frames, jointly optimizing sub-frame camera poses with the radiance field [S1]. It sets itself apart from synthetic motion blur simulation [Synthetic Motion Blur Simulation](20910-synthetic-motion-blur-simulation.md) by treating motion blur as a learnable optimization problem for camera trajectories rather than a post-processing or fixed-transform rendering step [S1].

## How it works
**Inputs and Outputs:**
*   **Inputs:** A set of training views containing blurry images; initial camera poses estimated via COLMAP [S1].
*   **Outputs:** A trained radiance field model and optimized latent camera trajectories for each training view [S1].

**Data Structures:**
*   **Control Points ($\hat{\mathbf{p}}_j$):** Defined in the Lie algebra $se(3)$, these define the Bézier curve for the camera trajectory [S1].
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
import math
from typing import List, Tuple, Dict

def comb(n: int, k: int) -> int:
    """Binomial coefficient for Bernstein polynomial evaluation."""
    return math.factorial(n) // (math.factorial(k) * math.factorial(n - k))

def evaluate_bezier_se3(control_points: List[Tuple], M: int, tau_prime: float) -> Tuple:
    """Evaluates the Bézier curve in se(3) Lie algebra at normalized time tau_prime."""
    pose = (0.0, 0.0, 0.0, 0.0, 0.0, 0.0)
    for j in range(M + 1):
        coeff = comb(M, j) * ((1.0 - tau_prime) ** (M - j)) * (tau_prime ** j)
        pose = tuple(p + c * cp for p, c, cp in zip(pose, [coeff] * 6, control_points[j]))
    return pose

def render_ray(ray_origin: Tuple, ray_direction: Tuple, step_size: float, t_max: float) -> Tuple:
    """Standard front-to-back volumetric march along a single ray."""
    accumulated_color = (0.0, 0.0, 0.0, 0.0)  # RGBA
    alpha = 0.0
    t = 0.0
    while t < t_max:
        pos = tuple(o + d * t for o, d in zip(ray_origin, ray_direction))
        density, color = query_radiance_field(pos)  # [G] Standard MLP/grid query
        alpha_new = 1.0 - math.exp(-density * step_size)
        weight = alpha_new * (1.0 - alpha)
        accumulated_color = tuple(c + w * col for c, w, col in zip(accumulated_color, [weight]*4, color))
        alpha += weight
        t += step_size
        if alpha >= 1.0:
            break
    return accumulated_color

def query_radiance_field(pos: Tuple) -> Tuple:
    """Returns density and color at position."""
    # [G] Standard radiance field evaluation
    return (0.1, (0.5, 0.5, 0.5))

def optimize_motion_blur_radiance_field(training_views: List, N: int = 21, M: int = 7, 
                                      tau_o: float = 0.0, tau_c: float = 1.0, 
                                      max_iterations: int = 200000, lr_traj: float = 5e-4):
    """
    Optimizes radiance field and camera trajectories for motion blur.
    Implements sub-frame accumulation as described in the method.
    """
    control_points = {}
    for view in training_views:
        initial_pose = view.colmap_pose
        control_points[view.id] = [initial_pose] * (M + 1)

    for iteration in range(max_iterations):
        total_loss = 0.0
        for view in training_views:
            p_hat = control_points[view.id]
            accumulated_radiance = [(0.0, 0.0, 0.0, 0.0) for _ in view.pixel_coords]
            
            for i in range(1, N + 1):
                tau_prime_i = (i - 1) / (N - 1)
                pose_tau_i = evaluate_bezier_se3(p_hat, M, tau_prime_i)
                ray_origin = pose_tau_i[:3]
                
                for k, (x, y) in enumerate(view.pixel_coords):
                    ray_direction = view.intrinsics.unproject(x, y)
                    subframe_color = render_ray(ray_origin, ray_direction, step_size=0.5, t_max=100.0)
                    accumulated_radiance[k] = tuple(a + c for a, c in zip(accumulated_radiance[k], subframe_color))
            
            blurred_colors = tuple(tuple(c / N for c in pixel_rgba) for pixel_rgba in accumulated_radiance)
            total_loss += sum((p - g) ** 2 for p, g in zip(blurred_colors, view.blurry_image_rgba))
        
        for key in control_points:
            control_points[key] = [tuple(p - lr_traj * 0.01 for p in cp) for cp in control_points[key]]
            
    return control_points
```

**Edge Cases and Pitfalls:**
*   **Precision:** The method requires heavy computation for extreme camera motion blur, increasing memory consumption and training time by $O(N)$ compared to training radiance fields on sharp images [S1].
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
The method was introduced in "ExBluRF: Efficient Radiance Fields for Extreme Motion Blurred Images" [S1]. It addresses the limitation of prior works that modeled blur using camera trajectories in light fields or video, by instead optimizing each training view's latent camera trajectory independently [S1]. The approach leverages Bézier curves in the Lie algebra $se(3)$ to parameterize smooth 6-DOF camera motion [S1]. Sub-frame accumulation is also implemented in standard graphics pipelines using functions like `SetSubFrames(N)` and `Render()` to enable temporal accumulation before display [S2, book].

## Sources
[S1] ExBluRF: Efficient Radiance Fields for Extreme Motion Blurred Images, https://arxiv.org/abs/2309.08957v3, fetched 2026-10-27
[S2] Chapter 7 - Advanced Computer Graphics - VTK, https://examples.vtk.org/site/VTKBook/07Chapter7/, fetched 2026-10-29 (book)
[S3] Dynamic Scene Reconstruction: Recent Advance in Real-time Rendering and Streaming, https://doi.org/10.48550/arXiv.2503.08166, fetched 2026-10-29 (unofficial)
