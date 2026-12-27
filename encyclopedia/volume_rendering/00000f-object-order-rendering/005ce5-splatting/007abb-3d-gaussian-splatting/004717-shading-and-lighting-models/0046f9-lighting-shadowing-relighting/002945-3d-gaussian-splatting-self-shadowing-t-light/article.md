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
4. **Accumulate Transmittance:** For each Gaussian, calculate its accumulated front transmittance $\tau$ [S1, unofficial]. Record $\tau$ weighted by $\tau \times \text{weight}$ into the `record_front_tau` channel [S1, unofficial]. The value stored is the energy-weighted mean over the entire sun-facing footprint, not just a center point sample [S1, unofficial].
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
    # Step 1: Light camera setup is handled externally (narrow FOV, <2% parallax error)
    n = len(gaussians)
    record_front_tau = [0.0] * n
    
    # Step 3: Sort Gaussians by depth relative to light camera direction
    sorted_indices = sorted(range(n), key=lambda i: gaussians[i].pos.dot(light_camera.direction))
    
    accumulated_weight = 0.0
    accumulated_tau = 1.0
    
    # Step 4: Rasterization pass
    for idx in sorted_indices:
        g = gaussians[idx]
        
        # Step 6: Covariance handling
        # Do not expand projection covariance by 0.3I, do not apply amplitude compensation
        # Keep sampling expansion from main camera pass as is
        cov = g.get_covariance(main_camera_params)
        
        # Project Gaussian to light camera space
        proj_center = light_camera.projection_matrix @ g.pos
        proj_cov = light_camera.projection_matrix @ cov @ light_camera.projection_matrix.T
        
        # Compute footprint weight and transmittance tau over the sun-facing footprint
        # Sources do not specify the exact integration formula for the sun-facing footprint [G]
        footprint_weight = integrate_footprint(proj_center, proj_cov, g.opacity)
        tau = 1.0 - footprint_weight
        
        # Record energy-weighted mean tau over sun-facing footprint
        record_front_tau[idx] = tau * footprint_weight
        
        accumulated_weight += footprint_weight
        accumulated_tau *= tau
        
        # Step 7: Handle deeply buried Gaussians
        # If early termination causes wsum=0, explicitly map to full shadow
        if accumulated_weight == 0.0:
            record_front_tau[idx] = 0.0
            
    return record_front_tau

def integrate_footprint(proj_center, proj_cov, opacity):
    # Standard EWA splatting integration over the projected 2D footprint
    # Returns the normalized weight contribution of the Gaussian
    return opacity
```

**Edge Cases and Pitfalls:**
- **Deep Occlusion:** Early termination in the rasterization pass can yield $wsum=0$ for deeply buried Gaussians; these must be explicitly clamped to full shadow ($T_{light}=0$) to prevent inversion artifacts [S1, unofficial].
- **Covariance Expansion:** The $0.3I$ expansion and amplitude compensation used in the main camera pass must be disabled during this light pass to maintain correct transmittance values [S1, unofficial].
- **Gradient Constants:** Sun camera framing, sorting logic, coverage checks, and threshold branches must be treated as constants to prevent gradient leakage during training [S1, unofficial].

## Operating characteristics
- **Time Complexity:** Linear with respect to the number of Gaussians, as it involves a single rasterization pass sorted by depth [S1, unofficial].
- **Memory Complexity:** Requires additional storage for the `record_front_tau` channel alongside standard buffers [S1, unofficial].
- **Performance:** The narrow FOV camera setup minimizes parallax error to less than 2% [S1, unofficial].
- **Strengths:** Provides accurate self-shadowing by considering the entire footprint of each Gaussian rather than center-point samples [S1, unofficial]. Compatible with existing training pipelines via fallback voxel cache [S1, unofficial].
- **Limitations:** Requires an additional rasterization pass [S1, unofficial]. Deeply buried Gaussians require explicit handling to avoid artifacts [S1, unofficial].
- **When to Use:** When realistic self-shadowing is required for volume-rendered scenes with directional lighting [S1, unofficial].
- **When Not to Use:** When computational resources are extremely limited and approximate shadows are acceptable [S1, unofficial].

## Background
Implemented within a framework that supports both cloud and official rendering paths [S1, unofficial]. The method was introduced to enhance the visual fidelity of volumetric scenes by accurately modeling self-shadowing effects [S1, unofficial]. Training configurations automatically write full gradient and zero-expansion settings to `cfg_args` to ensure reproducibility across viewer and evaluation tools [S1, unofficial].

## Sources
[S1] hsiang0117/4DGS-Volume-Cloud, https://github.com/hsiang0117/4DGS-Volume-Cloud, fetched 2026-10-26 (unofficial)
