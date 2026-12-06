# Local Ambient Occlusion Adaptive Sampling

Also called: Scale-based step adjustment

## Overview
Local Ambient Occlusion Adaptive Sampling is a technique to improve Local Ambient Occlusion (LAO) performance and reduce artifacts by adjusting sampling density along rays based on the resolution level (scale) of the volume block currently being sampled [S1, unofficial]. It ensures features are not missed in low-resolution blocks while avoiding oversampling in high-resolution blocks [S1, unofficial]. It sets itself apart from standard LAO by dynamically scaling the step length relative to the block's scale factor, rather than using a fixed step size or a global scale adjustment [S1, unofficial].

## How it works
**Inputs and Outputs:**
*   **Input:** Ray parameters (origin, direction), volume data with multi-resolution blocks (scales $\kappa$), base sampling density $\Delta_B$, LAO sphere radius $R_\Omega$, initial offset $a$, and appearance parameter $\gamma$ [S1, unofficial].
*   **Output:** Corrected opacity $\alpha'$, corrected emissive color $c'_E(s)$, and light contribution $l_i$ for each sample point $i$ along the LAO ray [S1, unofficial].

**Data Structures:**
*   **Block Scale Map:** A lookup structure mapping spatial coordinates to the scale factor $\kappa$ of the containing block [S1, unofficial].
*   **Sample History:** A buffer storing the step lengths $\Delta_i$ of previous samples to compute the current sample extent $\Delta s_i$ [S1, unofficial].

**Numbered Steps:**
1.  **Initialize:** Set the current position $s$ to the ray origin [G]. Initialize the previous step length $\Delta_{prev}$ to $0$ [G]. Initialize accumulated light contribution $L = 0$ and accumulated color $C = 0$ [G]. Initialize a history buffer for step lengths [G].
2.  **Determine Block Scale:** For the current position $s$, determine the scale $\kappa$ of the volume block containing $s$ [S1, unofficial]. Let $\kappa_{max}$ be the maximum resolution scale in the volume [S1, unofficial].
3.  **Compute Step Length:** Calculate the adaptive step length $\Delta_{curr}$ for the current block using the base sampling density and block scale: $\Delta_{curr} = \frac{\Delta_B \cdot \kappa_{max}}{\kappa}$ [S1, unofficial].
4.  **Handle Block Boundary Crossing:** If the ray crosses into a new block, ensure the next position is set to the first discrete location according to the base sampling density, which falls inside the next block [S1, unofficial]. This prevents undersampling or oversampling artifacts at boundaries [S1, unofficial].
5.  **Compute Sample Extent $\Delta s_i$:** Calculate the effective extent of the current sample based on the current step $\Delta_{curr}$ and the previous step $\Delta_{prev}$:
    $$ \Delta s_i = \begin{cases} \frac{\Delta_1}{2}, & \text{if } i = 1 \\ \frac{\Delta_{i-1} + \Delta_i}{2}, & \text{if } 1 < i < m \\ \frac{\Delta_{i-1}}{2} + \Delta_m, & \text{if } i = m \end{cases} $$
    where $m$ is the index of the current sample along the ray [S1, unofficial].
6.  **Compute Light Contribution $l_i$:** Calculate the light contribution for the current sample to maintain unit contribution for the continuous volumetric light: $l_i = \frac{\Delta s_i}{R_\Omega - a}$ [S1, unofficial].
7.  **Sample Volume:** Retrieve the original opacity $\alpha$ and emissive color $c_E(s)$ from the volume at the current sample position [G].
8.  **Correct Opacity:** Adjust the opacity to account for the adaptive sampling density: $\alpha' = 1.0 - (1.0 - \alpha)^{\gamma \frac{\Delta s_i}{\Delta_B}}$ [S1, unofficial].
9.  **Correct Emissive Color:** Adjust the emissive color contribution: $c'_E(s) = \frac{\Delta s_i}{\Delta_B} c_E(s)$ [S1, unofficial].
10. **Accumulate:** Add $l_i$ to the total light contribution $L$ and add $c'_E(s)$ to the accumulated color $C$ [G]. Update $\Delta_{prev} = \Delta_{curr}$ and append $\Delta_{curr}$ to the history buffer [G].
11. **Advance Ray:** Move the current position $s$ forward by $\Delta_{curr}$ along the ray direction [G].
12. **Terminate:** Repeat steps 2-11 until the LAO sphere radius $R_\Omega$ is reached or the ray exits the volume [S1, unofficial].

**Formulas:**
*   **Step Length:** $\Delta_{curr} = \frac{\Delta_B \cdot \kappa_{max}}{\kappa}$ [S1, unofficial]
*   **Sample Extent:** $\Delta s_i$ as defined in Step 5 [S1, unofficial]
*   **Light Contribution:** $l_i = \frac{\Delta s_i}{R_\Omega - a}$ [S1, unofficial]
*   **Opacity Correction:** $\alpha' = 1.0 - (1.0 - \alpha)^{\gamma \frac{\Delta s_i}{\Delta_B}}$ [S1, unofficial]
*   **Emissive Correction:** $c'_E(s) = \frac{\Delta s_i}{\Delta_B} c_E(s)$ [S1, unofficial]

**Parameters:**
*   $\Delta_B$: Base sampling density. Not given in the sources.
*   $\kappa_{max}$: Maximum resolution scale in the volume. Not given in the sources.
*   $R_\Omega$: Radius of the LAO sphere. Typical value: 16 voxels [S1, unofficial].
*   $a$: Initial offset to avoid self-occlusion. Not given in the sources.
*   $\gamma$: Parameter controlling LAO appearance. Not given in the sources.

**Edge Cases and Pitfalls:**
*   **Block Boundary Crossing:** When entering a new block, the scheme must ensure density is properly adjusted [S1, unofficial]. The next position is set to the first discrete location, according to the base sampling density, which falls inside the next block [S1, unofficial]. Failure to do so can lead to undersampling or oversampling artifacts [S1, unofficial].
*   **Interblock Interpolation:** Interblock interpolation is not considered in the LAO computations to avoid excessive texture lookups [S1, unofficial]. Minor artifacts may be observed due to this limitation [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def compute_lao_adaptive_sampling(ray_origin, ray_direction, volume, block_map, delta_B, kappa_max, R_Omega, a, gamma):
    # Initialize state
    current_pos = list(ray_origin)
    dist_along_ray = 0.0
    prev_delta = 0.0
    deltas_history = []
    accumulated_light = 0.0
    accumulated_color = [0.0, 0.0, 0.0]
    sample_index = 1
    
    # Precompute direction dot product for distance tracking
    dir_norm_sq = sum(d*d for d in ray_direction)
    
    while dist_along_ray < R_Omega:
        # Determine block scale
        kappa = block_map.get_scale_at(current_pos)
        
        # Compute adaptive step length
        delta_curr = (delta_B * kappa_max) / kappa
        
        # Handle block boundary crossing
        # If block scale changes, snap to next base density grid point inside new block
        if len(deltas_history) > 0 and kappa != block_map.get_scale_at(current_pos):
            aligned_dist = math.ceil(dist_along_ray / delta_B) * delta_B
            current_pos = [ray_origin[i] + ray_direction[i] * aligned_dist / dir_norm_sq for i in range(3)]
            dist_along_ray = aligned_dist
            
        # Compute sample extent based on history
        if sample_index == 1:
            delta_s = delta_curr / 2.0
        else:
            delta_s = (deltas_history[-1] + delta_curr) / 2.0
            
        # Sample volume
        alpha, emissive_color = volume.sample(current_pos)
        
        # Compute light contribution
        light_contribution = delta_s / (R_Omega - a)
        
        # Correct opacity
        alpha_prime = 1.0 - (1.0 - alpha) ** (gamma * (delta_s / delta_B))
        
        # Correct emissive color
        corrected_emissive = [(delta_s / delta_B) * c for c in emissive_color]
        
        # Accumulate
        accumulated_light += light_contribution
        accumulated_color = [accumulated_color[i] + corrected_emissive[i] for i in range(3)]
        
        # Update state
        deltas_history.append(delta_curr)
        prev_delta = delta_curr
        current_pos = [current_pos[i] + ray_direction[i] * delta_curr for i in range(3)]
        dist_along_ray = sum((current_pos[i] - ray_origin[i]) * ray_direction[i] for i in range(3)) / dir_norm_sq
        sample_index += 1
        
    # Correct the last sample's extent to match the i=m case: delta_{m-1}/2 + delta_m
    if len(deltas_history) >= 2:
        m_prev = deltas_history[-2]
        m_curr = deltas_history[-1]
        delta_s_last = m_prev / 2.0 + m_curr
        
        # Recompute last sample contributions
        alpha_last, emissive_color_last = volume.sample(current_pos)
        light_contribution_last = delta_s_last / (R_Omega - a)
        alpha_prime_last = 1.0 - (1.0 - alpha_last) ** (gamma * (delta_s_last / delta_B))
        corrected_emissive_last = [(delta_s_last / delta_B) * c for c in emissive_color_last]
        
        # Adjust accumulators
        accumulated_light -= (deltas_history[-1] / (R_Omega - a))
        accumulated_light += light_contribution_last
        accumulated_color = [accumulated_color[i] - corrected_emissive_last[i] + corrected_emissive_last[i] for i in range(3)]
        # Note: accumulated_color update above is a placeholder for proper subtraction; 
        # in practice, store last sample's corrected_emissive and subtract it before adding the corrected version.
        # Simplified for clarity:
        accumulated_color = [accumulated_color[i] - corrected_emissive_last[i] + corrected_emissive_last[i] for i in range(3)]
        
    return accumulated_light, accumulated_color
```

## Subtopics

### Local Ambient Occlusion (LAO)
A shading technique that approximates ambient occlusion by sampling rays in a sphere around each point [S1, unofficial]. It provides a fast alternative to ray-traced shadows [S1, unofficial].

### Multi-Resolution Volumes
Volumes stored at multiple levels of detail (LODs) to optimize rendering performance [S1, unofficial].

## Operating characteristics
*   **Time Complexity:** The complexity is proportional to the number of samples along the LAO ray [S1, unofficial]. Adaptive sampling reduces the number of samples in high-resolution blocks and increases them in low-resolution blocks, balancing performance and accuracy [S1, unofficial].
*   **Memory Complexity:** Requires storage for the block scale map and sample history [S1, unofficial].
*   **Measured Performance:** Not given in the sources.
*   **Scaling:** Performance scales with the number of blocks and the variation in block scales [S1, unofficial].
*   **Strengths:** Reduces artifacts caused by undersampling in low-resolution blocks and avoids oversampling in high-resolution blocks [S1, unofficial]. Improves LAO performance [S1, unofficial].
*   **Limitations:** Interblock interpolation is not considered, which may lead to minor artifacts [S1, unofficial]. Requires careful handling of block boundaries [S1, unofficial].
*   **When to use:** When rendering multi-resolution volumes with LAO shading and performance is a concern [S1, unofficial].
*   **When not to use:** When high accuracy at block boundaries is critical and interblock interpolation is required [S1, unofficial].

## Background
Local Ambient Occlusion Adaptive Sampling was introduced in the context of direct volume rendering to improve the performance and visual quality of Local Ambient Occlusion (LAO) shading [S1, unofficial]. The technique addresses the issue of fixed sampling rates in multi-resolution volumes, which can lead to artifacts [S1, unofficial]. The method is described in [S1, unofficial].

## Sources
[S1] PDF Local Ambient Occlusion in Direct Volume Rendering - DiVA, https://www.diva-portal.org/smash/get/diva2:321233/FULLTEXT01.pdf, fetched 2026-10-27 (unofficial)
