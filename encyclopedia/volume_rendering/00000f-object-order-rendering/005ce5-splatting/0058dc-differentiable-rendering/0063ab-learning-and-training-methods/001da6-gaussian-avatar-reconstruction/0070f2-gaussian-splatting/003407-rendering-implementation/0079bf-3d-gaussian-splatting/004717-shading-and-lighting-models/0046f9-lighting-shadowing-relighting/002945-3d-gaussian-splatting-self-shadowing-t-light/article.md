# 3D Gaussian Splatting Self-Shadowing (T_light)

Also called: 光源视角自阴影 (T_light)

## Overview
Calculates the self-shadowing transmittance $T_{light}$ for each 3D Gaussian primitive along the sun direction, representing the 'front occlusion transmittance' to model self-shadowing effects in volume rendering [S1, unofficial]. It differs from sibling methods by computing this transmittance via a dedicated narrow FOV perspective camera rasterization pass that traverses Gaussians in depth order, recording accumulated front transmittance weighted by energy, rather than using voxel caches or deferred surfel techniques [S1, unofficial].

## How it works
**Inputs and Outputs:**
*   **Input:** 3D Gaussian primitives (mean $\boldsymbol{\mu}$, covariance $\boldsymbol{\Sigma}$, opacity $o$, color/material attributes); Sun direction (simulated via camera); Main camera projection parameters.
*   **Output:** Per-pixel or per-Gaussian self-shadowing transmittance $T_{light}$ (stored in `record_front_tau` channel); Updated Gaussian attributes with gradients.

**Data Structures:**
*   `record_front_tau`: A channel storing the accumulated front transmittance $\tau$ for each Gaussian, weighted by energy.
*   `cfg_args`: Configuration arguments stored in the model directory, containing fields for gradient settings, expansion factors, and compensation flags.

**Steps:**
1.  **Camera Setup:** Setup a distant narrow FOV perspective camera to simulate a directional sun light source. This setup ensures parallax error is less than 2% and avoids modifying the Extended WARP (EWA) Jacobian [S1, unofficial].
2.  **Rasterization Pass:** Perform a CUDA rasterization pass using the sun camera. Traverse Gaussians in depth order (back-to-front relative to the sun).
3.  **Transmittance Accumulation:** For each Gaussian, calculate its contribution to the front transmittance. Record the accumulated front transmittance $\tau$ weighted by $\tau \times \text{weight}$ (energy-weighted mean over the entire sun-facing footprint, not just a center point sample) into the `record_front_tau` channel [S1, unofficial].
4.  **Gradient Handling:** Enable full continuous gradients by default. This includes gradients for $\tau$, weights, normalization, weak density backup transmittance, and projection position/scale/rotation. Treat sun camera framing, sorting, coverage, and threshold branches as constants (no gradients) [S1, unofficial].
5.  **Covariance Handling:** Do not expand the projection covariance by $0.3I$ during this light pass, and do not apply amplitude compensation. Keep the sampling expansion from the main camera pass as is [S1, unofficial].
6.  **Deeply Buried Gaussians:** Handle deeply buried Gaussians (where early termination causes $wsum=0$) by explicitly mapping them to full shadow to prevent inversion artifacts [S1, unofficial].
7.  **Fallback Mode:** If the `--tlight_voxel` flag is passed, use the old $128^3$ voxel cache path. This is compatible with models trained before rasterization. The viewer's `--tlight auto` reads `cfg_args` to automatically match the mode [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def compute_tlight(gaussians, sun_camera, main_camera_cfg):
    """
    Compute self-shadowing transmittance T_light for 3D Gaussians.
    """
    # 1. Setup sun camera (narrow FOV perspective)
    # Ensure parallax error < 2% and avoid modifying EWA Jacobian
    sun_proj_matrix = setup_narrow_fov_perspective_camera(sun_camera)
    
    # 2. Initialize record_front_tau channel
    # Size matches rasterized footprint
    record_front_tau = zeros_like(rasterized_footprint)
    
    # 3. Rasterization pass: traverse Gaussians in depth order
    sorted_gaussians = sort_by_depth(gaussians, sun_camera)
    
    for gaussian in sorted_gaussians:
        # Project Gaussian to 2D using main camera's sampling expansion
        # Do NOT expand covariance by 0.3I or apply amplitude compensation here
        sigma_2d = project_covariance(gaussian.sigma, sun_camera.jacobian)
        
        # Compute alpha at pixel (x,y)
        # alpha(x,y) = o * exp(-0.5 * d^T * sigma_2d^-1 * d)
        # where d = [x - mu_x, y - mu_y]^T
        
        # Calculate energy-weighted mean over sun-facing footprint
        # weight = energy_weight(gaussian)
        tau_contribution = gaussian.opacity * gaussian.weight
        
        # Accumulate front transmittance
        # record_front_tau += tau_contribution * tau_contribution
        # Note: Sources specify "tau * weight", interpreted as energy-weighted accumulation
        record_front_tau += tau_contribution * gaussian.weight
        
        # Handle deeply buried Gaussians
        if gaussian.is_deeply_buried():
            # Explicitly map to full shadow to prevent inversion artifacts
            record_front_tau[gaussian.footprint] = 0.0
            
    # 4. Gradient handling
    # Enable gradients for tau, weights, normalization, backup transmittance,
    # and projection position/scale/rotation.
    # Treat sun camera framing, sorting, coverage, and threshold branches as constants.
    
    return record_front_tau
```

**Parameters:**
*   `--tlight_voxel`: Flag to use old $128^3$ voxel cache path [S1, unofficial].
*   `--tlight auto|voxel|raster`: Viewer control for shadow source [S1, unofficial].
*   Covariance expansion: Disabled ($0.3I$ expansion not applied) [S1, unofficial].
*   Amplitude compensation: Disabled [S1, unofficial].

**Edge Cases and Pitfalls:**
*   **Deeply Buried Gaussians:** Early termination can cause $wsum=0$, leading to inversion artifacts. Must be explicitly mapped to full shadow [S1, unofficial].
*   **Covariance Expansion:** Do not apply the $0.3I$ expansion used in some other passes; keep main camera pass expansion [S1, unofficial].
*   **Gradient Branches:** Sun camera framing, sorting, coverage, and threshold branches must be treated as constants to avoid gradient issues [S1, unofficial].
*   **Model Compatibility:** Older models may lack `cfg_args` fields. Viewer falls back to old defaults (0.3 expansion, no compensation) if fields are missing [S1, unofficial].

## Operating characteristics
*   **Time Complexity:** Depends on the number of Gaussians and rasterization resolution. The dedicated sun camera pass adds overhead to the rendering pipeline.
*   **Memory Complexity:** Requires storage for `record_front_tau` channel and `cfg_args`. Voxel fallback uses $128^3$ cache [S1, unofficial].
*   **Performance:** Parallax error is kept below 2% by the narrow FOV setup [S1, unofficial].
*   **Strengths:** Accurate self-shadowing via energy-weighted mean; full continuous gradients for training; compatible with existing 4DGS volume cloud pipelines [S1, unofficial].
*   **Limitations:** Requires additional rasterization pass; fallback voxel mode is less accurate and older [S1, unofficial].
*   **When to Use:** When realistic self-shadowing is required for volume clouds or Gaussian-based scenes with directional sunlight [S1, unofficial].
*   **When Not to Use:** When performance is critical and self-shadowing is not visually significant; or when using very old models without rasterization support [S1, unofficial].

## Background
Originated in the context of 4D Gaussian Splatting for Volume Clouds, specifically for rendering realistic atmospheric effects with self-shadowing [S1, unofficial]. The method was developed to address the lack of self-shadowing in standard 3D Gaussian Splatting rendering pipelines for volumetric data. It integrates with the `4DGS-Volume-Cloud` project, providing a viewer and training pipeline that supports real-time relighting and self-shadow visualization [S1, unofficial].

## Sources
[S1] hsiang0117/4DGS-Volume-Cloud, https://github.com/hsiang0117/4DGS-Volume-Cloud, fetched 2026-10-26 (unofficial)
