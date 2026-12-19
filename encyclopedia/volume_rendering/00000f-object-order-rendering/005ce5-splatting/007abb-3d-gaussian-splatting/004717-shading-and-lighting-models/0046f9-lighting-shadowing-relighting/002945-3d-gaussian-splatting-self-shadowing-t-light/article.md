# 3D Gaussian Splatting Self-Shadowing (T_light)
Also called: 光源视角自阴影 (T_light)

## Overview
Calculates the self-shadowing transmittance $T_{light}$ for each Gaussian along the sun direction to model self-shadowing effects in volume rendering [S1, unofficial]. It represents the 'front occlusion transmittance' to determine how much light is blocked by Gaussians closer to the light source [S1, unofficial]. It differs from sibling methods by computing this transmittance directly during the light-space rasterization pass using a dedicated narrow FOV camera, rather than relying on deferred surfel processing or light-space rasterization techniques [S1, unofficial].

## How it works
**Inputs and Outputs:**
- **Input:** 3D Gaussian parameters (position, scale, rotation, opacity, color), camera intrinsics/extrinsics for the main view, and a simulated sun direction [S1, unofficial].
- **Output:** A `record_front_tau` channel storing the accumulated front transmittance for each Gaussian, used to modulate lighting [S1, unofficial].

**Data Structures:**
- `record_front_tau`: A channel in the rasterization output buffer that stores the energy-weighted mean accumulated front transmittance over the sun-facing footprint of each Gaussian [S1, unofficial].

**Steps:**
1. **Setup Light Camera:** Create a distant narrow FOV perspective camera to simulate a directional sun light source [S1, unofficial]. This setup ensures parallax error is less than 2% and avoids modifying the EWA Jacobian [S1, unofficial].
2. **Rasterization Pass:** Perform a CUDA rasterization pass using the light camera [S1, unofficial].
3. **Depth Sorting:** Traverse Gaussians in depth order relative to the light camera [S1, unofficial].
4. **Accumulate Transmittance:** For each Gaussian, calculate its accumulated front transmittance $\tau$ [S1, unofficial]. Record $\tau$ weighted by its opacity/weight into the `record_front_tau` channel [S1, unofficial]. The value stored is the energy-weighted mean over the entire sun-facing footprint, not just a center point sample [S1, unofficial].
5. **Gradient Handling:** Enable full continuous gradients by default for $\tau$, weights, normalization, weak density backup transmittance, and projection position/scale/rotation [S1, unofficial]. Treat sun camera framing, sorting, coverage, and threshold branches as constants (no gradients) [S1, unofficial].
6. **Covariance Handling:** Do not expand the projection covariance by $0.3I$ during this light pass, and do not apply amplitude compensation [S1, unofficial]. Keep the sampling expansion from the main camera pass as is [S1, unofficial].
7. **Deeply Buried Gaussians:** Handle deeply buried Gaussians (where early termination causes $wsum=0$) by explicitly mapping them to full shadow to prevent inversion artifacts [S1, unofficial].

**Parameters:**
- **Fallback Mode:** Use the old $128^3$ voxel cache path if the `--tlight_voxel` flag is passed [S1, unofficial]. This is compatible with models trained before rasterization [S1, unofficial].
- **Auto Detection:** The viewer's `--tlight auto` reads `cfg_args` to automatically match the mode [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def compute_tlight(gaussians, light_camera, main_camera_params):
    # Step 1: Setup Light Camera (Implicit in caller, ensures <2% parallax error)
    # Step 2: Initialize output buffer
    record_front_tau = [0.0] * len(gaussians)
    
    # Step 3: Sort Gaussians by depth relative to light_camera
    sorted_indices = sorted(range(len(gaussians)), key=lambda i: gaussians[i].pos.dot(light_camera.direction))
    
    # Step 4: Rasterization Pass
    for idx in sorted_indices:
        g = gaussians[idx]
        
        # Do not expand covariance by 0.3I, do not apply amplitude compensation
        # Use sampling expansion from main camera pass as is
        covariance = g.get_covariance(main_camera_params)
        
        # Project Gaussian to light camera space
        # Standard operation: apply camera projection matrix to Gaussian center and covariance
        projected_center = light_camera.projection_matrix @ g.pos
        projected_cov = light_camera.projection_matrix @ covariance @ light_camera.projection_matrix.T
        
        # Compute accumulated front transmittance tau over the sun-facing footprint
        # Sources do not specify the exact integration formula for tau [G]
        tau = 1.0  # Placeholder for volume rendering integration along light ray
        
        # Record energy-weighted mean tau over sun-facing footprint
        weight = g.opacity
        record_front_tau[idx] = tau * weight
        
        # Handle deeply buried Gaussians (early termination wsum=0)
        # Sources do not specify the exact wsum threshold check [G]
        if accumulated_weight_from_closer_gaussians <= 0.0:
            record_front_tau[idx] = 0.0  # Full shadow to prevent inversion artifacts
            
    # Step 5: Gradient Handling (Handled by autograd engine)
    # Gradients enabled for tau, weights, normalization, weak density backup, pos/scale/rot
    # Constants: framing, sorting, coverage, threshold branches
    
    return record_front_tau
```

## Operating characteristics
- **Time Complexity:** Linear with respect to the number of Gaussians, as it involves a single rasterization pass sorted by depth [S1, unofficial].
- **Memory Complexity:** Requires additional storage for the `record_front_tau` channel [S1, unofficial].
- **Performance:** The narrow FOV camera setup minimizes parallax error to less than 2% [S1, unofficial].
- **Strengths:** Provides accurate self-shadowing by considering the entire footprint of each Gaussian [S1, unofficial]. Compatible with existing training pipelines via fallback voxel cache [S1, unofficial].
- **Limitations:** Requires an additional rasterization pass [S1, unofficial]. Deeply buried Gaussians require explicit handling to avoid artifacts [S1, unofficial].
- **When to Use:** When realistic self-shadowing is required for volume-rendered scenes with directional lighting [S1, unofficial].
- **When Not to Use:** When computational resources are extremely limited and approximate shadows are acceptable, or when using models trained without this feature and the fallback voxel cache is not suitable [S1, unofficial].

## Background
Originated in the context of 4D Gaussian Splatting for volume cloud rendering [S1, unofficial]. The method was introduced to enhance the visual fidelity of volumetric scenes by accurately modeling self-shadowing effects [S1, unofficial].

## Sources
[S1] hsiang0117/4DGS-Volume-Cloud, https://github.com/hsiang0117/4DGS-Volume-Cloud, fetched 2026-10-26 (unofficial)
