# Light Space Rasterization for T_light

Also called: Front Tau Rasterization, Light Space Shadow Rasterization, T_light Rasterization (Light Space)

## Overview
Light Space Rasterization for $T_{light}$ computes the front-facing occlusion transmittance for each 3D Gaussian along a specific sun direction [S1, unofficial]. It solves the shadowing problem in volumetric cloud rendering by approximating parallel sun rays with a distant narrow field of view (FOV) perspective camera [S1, unofficial]. Unlike voxel-based fallbacks, this method provides full continuous gradients and zero expansion by default, enabling differentiable training for relighting scenarios where pure emission-based SH reconstruction cannot support dynamic lighting [S1, unofficial].

## How it works
**Inputs and Outputs:**
*   **Input:** 3D Gaussian attributes (position, scale, rotation, opacity $\alpha$, color/SH coefficients), sun direction vector, and light-space camera parameters [S1, unofficial].
*   **Output:** $T_{light}$, the accumulated front-facing occlusion transmittance (optical depth) for each Gaussian [S1, unofficial].

**Data Structures:**
*   **Rasterization Buffer:** A depth buffer and an accumulation buffer for the `record_front_tau` channel [S1, unofficial].

**Steps:**
1.  **Camera Setup:** Configure a distant perspective camera with a narrow FOV to simulate a directional sun light [S1, unofficial].
2.  **Sorting:** Sort the Gaussians by their depth in the light-space camera's coordinate system to enable depth-ordered traversal [S1, unofficial].
3.  **Rasterization & Accumulation:** Iterate through the sorted Gaussians. For each Gaussian, project its footprint onto the light-space image plane and accumulate the front $\tau$ (optical depth) weighted by $\alpha \cdot T$ [S1, unofficial]. This computes an energy-weighted mean over the entire sun-facing footprint rather than a center-point sample [S1, unofficial].
4.  **Gradient Handling:** Enable full continuous gradients by default for $\tau$, weights, normalization, weak density backup transmittance, and projected position/scale/rotation [S1, unofficial]. Treat the sun camera framing, sorting, coverage, and threshold branches as constants to prevent gradient interruption [S1, unofficial].
5.  **Fallback Handling:** Explicitly map deeply buried Gaussians that result in early termination with $w_{sum}=0$ to full shadow to prevent inversion artifacts [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def compute_t_light_rasterization(gaussians, sun_direction, fov, distance):
    """
    Compute T_light using light-space rasterization.
    Args:
        gaussians: List of dicts with 'pos' (3-tuple), 'alpha' (float), 'index' (int)
        sun_direction: Normalized 3-tuple representing the sun vector
        fov: Float, narrow field of view
        distance: Float, large distance to simulate directional light
    Returns:
        t_light: List of T_light values for each Gaussian
    """
    # 1. Camera Setup: Distant narrow FOV perspective camera
    # Parallax error <2%, avoiding EWA Jacobian changes [S1, unofficial]
    def project_to_light_space(pos):
        z = pos[0]*sun_direction[0] + pos[1]*sun_direction[1] + pos[2]*sun_direction[2]
        return z

    # 2. Sorting: Depth-ordered traversal
    sorted_gaussians = sorted(gaussians, key=lambda g: project_to_light_space(g['pos']), reverse=True)

    # 3. Rasterization Buffer: Depth and accumulation for record_front_tau channel
    t_light = [0.0] * len(gaussians)
    current_T = 1.0
    w_sum = 0.0

    # 4. Accumulation: Energy-weighted mean over footprint
    for g in sorted_gaussians:
        alpha = g['alpha']
        # Weighted contribution: alpha * T
        weighted_contribution = alpha * current_T
        w_sum += weighted_contribution

        # Record accumulated front tau (optical depth)
        tau = -math.log(current_T) if current_T > 1e-6 else 0.0
        t_light[g['index']] = tau

        # Update transmittance for subsequent (behind) Gaussians
        current_T *= (1.0 - alpha)

    # 5. Fallback: Deeply buried Gaussians (w_sum=0) mapped to full shadow
    FULL_SHADOW_VALUE = 0.0
    for i, tau in enumerate(t_light):
        if tau == 0.0:
            t_light[i] = FULL_SHADOW_VALUE

    return t_light
```

**Parameters:**
*   **Light Camera FOV:** Narrow, to approximate parallel rays [S1, unofficial].
*   **Light Camera Distance:** Large, to keep parallax error below 2% [S1, unofficial].
*   **Gradient Mode:** Full continuous gradients enabled by default [S1, unofficial].

**Edge Cases and Pitfalls:**
*   **Deeply Buried Gaussians:** Early termination resulting in $w_{sum}=0$ must be explicitly mapped to full shadow to prevent inversion artifacts [S1, unofficial].
*   **Parallax Error:** Using a perspective camera instead of an orthographic camera introduces parallax, but the narrow FOV and large distance keep it below 2% [S1, unofficial].
*   **Gradient Discontinuities:** Sorting, coverage, and threshold branches must be treated as constants during backpropagation to maintain smooth gradients [S1, unofficial].

## Subtopics

### Voxel Fallback
A method using voxel-based accumulation for $T_{light}$, invoked via `--tlight_voxel` [S1, unofficial]. It is chosen when rasterization is not feasible or for comparison [G]. Unlike the raster path, it does not provide full continuous gradients or zero expansion by default and may require specific training parameters [S1, unofficial]. [3D Gaussian Splatting Self-Shadowing (T_light)](4487-3d-gaussian-splatting-self-shadowing-t-light.md)

### Ref-Gaussian Deferred Surfel Rendering with Split-Sum IBL
A method for environment-based lighting using deferred surfel rendering and split-sum image-based lighting [G]. It differs by focusing on image-based lighting rather than directional sun shadowing [G]. [Ref-Gaussian Deferred Surfel Rendering with Split-Sum IBL](4464-ref-gaussian-deferred-surfel-rendering-with-split-sum-ibl.md)

## Operating characteristics
*   **Time Complexity:** Not given in the sources. Generally efficient as it avoids volumetric ray marching [G].
*   **Memory Complexity:** Requires storage for the light-space depth and accumulation buffers [G].
*   **Performance:** Provides full continuous gradients and zero expansion by default, without requiring specific training parameters [S1, unofficial].
*   **Strengths:** Accurate shadowing for directional light, differentiable, avoids volumetric ray marching [G].
*   **Limitations:** Approximates parallel rays using a perspective camera, though parallax error is kept below 2% [S1, unofficial].
*   **When to Use:** When accurate, differentiable shadowing for directional light is required in 3D Gaussian Splatting for volumetric clouds [S1, unofficial].
*   **When Not to Use:** When computational resources are extremely limited and approximate shadows are acceptable, or when rasterization is not feasible [S1, unofficial].

## Background
*   **Origin:** Developed for dynamic volumetric cloud reconstruction using 3D Gaussian Splatting to enable relighting capabilities, which pure emission-based SH reconstruction cannot support [S1, unofficial].
*   **History and Development:** Trained on UE5 rendered volume clouds with multiple sun directions to ensure uniform directional coverage for healthy shadow gradients [S1, unofficial].
*   **Usage:** Used in volumetric cloud rendering pipelines for dynamic sun shadowing and relighting [S1, unofficial].

## Sources
[S1] hsiang0117/4DGS-Volume-Cloud, https://github.com/hsiang0117/4DGS-Volume-Cloud, fetched 2026-10-26 (unofficial)
