# Long-range Ray Marched Fog

Also called: Long range simplified fog, RDR2 fog approach

## Overview
Long-range Ray Marched Fog computes volumetric fog and clouds at distances beyond local volume-based buffers (e.g., froxel buffers) by ray marching through a simplified density field [S1, unofficial]. It addresses the performance cost of evaluating complex local lights and numerous fog volumes at long range by restricting integration to a single directional light (the sun) and assuming constant or globally defined density [S1, unofficial]. Unlike near-range froxel methods, which excel at local detail but lack infinite range, this approach provides high-performance volumetrics for distant atmospheric effects [S1, unofficial].

## How it works
The method extends a base volumetric fog system by initiating a separate ray marching pass for pixels where the view distance exceeds the local fog buffer's maximum range [S1, unofficial].

**Inputs and Outputs:**
*   **Inputs:** Camera ray origin $\mathbf{o}$ and direction $\mathbf{d}$; maximum froxel distance $t_{\text{froxel}}$ (or $0$ if disabled); step count $N$; default fog density $\rho_{\text{base}}$; default fog color $\mathbf{c}_{\text{fog}}$; sun direction $\mathbf{l}_{\text{sun}}$; sun intensity $I_{\text{sun}}$; far clip distance $t_{\text{max}}$ [G].
*   **Outputs:** Accumulated fog color $\mathbf{c}_{\text{out}}$ and opacity $\alpha_{\text{out}}$ for the pixel [G].

**Data Structures:**
*   **Fog Parameters:** A uniform block containing $t_{\text{froxel}}$, $N$, $\rho_{\text{base}}$, $\mathbf{c}_{\text{fog}}$, $\mathbf{l}_{\text{sun}}$, $I_{\text{sun}}$, and $t_{\text{max}}$ [S1, unofficial].
*   **Ray State:** Current distance $t$, accumulated transmittance $T$, accumulated color $\mathbf{C}_{\text{acc}}$ [G].

**Algorithm Steps:**
1.  **Initialization:**
    *   Determine the start distance $t_{\text{start}}$. If froxel fog is enabled, $t_{\text{start}} = t_{\text{froxel}}$; otherwise $t_{\text{start}} = 0$ [S1, unofficial].
    *   Initialize ray position $t = t_{\text{start}}$ [G].
    *   Initialize accumulated transmittance $T = 1.0$ [G].
    *   Initialize accumulated color $\mathbf{C}_{\text{acc}} = \mathbf{0}$ [G].
    *   Calculate step size $\Delta t = (t_{\text{max}} - t_{\text{start}}) / N$ [G].

2.  **Ray Marching Loop:**
    *   For $i = 0$ to $N-1$:
        *   Evaluate current position $\mathbf{p} = \mathbf{o} + t \mathbf{d}$ [G].
        *   **Density Evaluation:** In the simplified RDR2 approach, density $\rho(\mathbf{p})$ is treated as constant $\rho_{\text{base}}$ [S1, unofficial].
        *   **Transmittance Update:** Calculate optical depth for this step: $\tau = \rho(\mathbf{p}) \Delta t$ [G]. Update transmittance: $T \leftarrow T \cdot e^{-\tau}$ [G].
        *   **Lighting Integration:** Since only the sun is considered, calculate the light term $L = I_{\text{sun}} \cdot \max(0, \mathbf{d} \cdot \mathbf{l}_{\text{sun}})$ [G].
        *   **Color Accumulation:** Add the scattered light to the accumulator: $\mathbf{C}_{\text{acc}} \leftarrow \mathbf{C}_{\text{acc}} + \mathbf{c}_{\text{fog}} \cdot L \cdot (1 - e^{-\tau}) \cdot T_{\text{prev}}$, where $T_{\text{prev}}$ is the transmittance before this step [G].
        *   **Advance:** $t \leftarrow t + \Delta t$ [G].
        *   **Termination:** If $T < \epsilon$ (e.g., $0.001$), break loop [G].

3.  **Jittering (Optional):**
    *   To improve quality with Temporal Anti-Aliasing (TAA), jitter the ray direction $\mathbf{d}$ slightly or offset the start position $t_{\text{start}}$ per frame [S1, unofficial].

4.  **Blending:**
    *   The result $\mathbf{C}_{\text{acc}}$ is blended with the background color $\mathbf{C}_{\text{bg}}$ using the final transmittance $T$: $\mathbf{c}_{\text{out}} = \mathbf{C}_{\text{bg}} \cdot T + \mathbf{C}_{\text{acc}}$, and $\alpha_{\text{out}} = 1 - T$ [G].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def long_range_ray_marched_fog(camera_origin, camera_direction, froxel_max_dist, 
                                step_count, base_density, fog_color, sun_direction, 
                                sun_intensity, far_clip_dist):
    # 1. Determine start distance
    t_start = froxel_max_dist if froxel_max_dist > 0 else 0.0
    
    # 2. Initialize ray state
    t = t_start
    transmittance = 1.0
    accumulated_color = [0.0, 0.0, 0.0]
    
    # Step size calculation with guard against division by zero
    if step_count <= 0:
        return [0.0, 0.0, 0.0], 1.0
    step_size = (far_clip_dist - t_start) / step_count
    if step_size <= 0:
        return [0.0, 0.0, 0.0], 1.0
    
    # 3. Marching loop
    for i in range(step_count):
        # Termination check
        if transmittance < 0.001:
            break
            
        # Current position
        pos = [camera_origin[j] + camera_direction[j] * t for j in range(3)]
        
        # Density is constant in the simplified RDR2 approach
        density = base_density
        
        # Optical depth for this step
        optical_depth = density * step_size
        
        # Update transmittance
        prev_transmittance = transmittance
        transmittance *= math.exp(-optical_depth)
        
        # Sun lighting (simplified directional integration)
        sun_factor = max(0.0, sum(camera_direction[j] * sun_direction[j] for j in range(3)))
        light_contribution = sun_intensity * sun_factor
        
        # Accumulate color using exact single-scattering approximation
        scatter = light_contribution * (1.0 - math.exp(-optical_depth)) * prev_transmittance
        for j in range(3):
            accumulated_color[j] += fog_color[j] * scatter
            
        # Advance ray
        t += step_size
        
    # 4. Blend with background (background assumed to be passed or sampled externally)
    # For this self-contained function, we return the fog contribution and opacity
    alpha = 1.0 - transmittance
    return accumulated_color, alpha
```

**Parameters:**
*   `step_count`: Number of march steps, exposed as an option when long distance fog is enabled [S1, unofficial].
*   `base_density`: Constant fog density value, exposed as an option when long distance fog is enabled [S1, unofficial].
*   `fog_color`: Base color of the fog, exposed as an option when long distance fog is enabled [S1, unofficial].
*   `froxel_max_dist`: The distance at which the local froxel fog ends. If froxel fog is disabled, this is 0 [S1, unofficial].

**Edge Cases and Pitfalls:**
*   **Mobile Performance:** Compute shaders are inefficient or unsupported on GLES3/mobile platforms [S1, unofficial].
*   **Lighting Complexity:** Global illumination and local lights must be ignored to maintain performance, especially on mobile [S1, unofficial].
*   **Fog Volumes:** Local fog volumes should be ignored or kept to a minimum to prevent performance degradation [S1, unofficial].

## Operating characteristics
*   **Time Complexity:** $O(N)$ per pixel, where $N$ is the step count [G].
*   **Memory Complexity:** $O(1)$ per pixel, requiring only a few uniform parameters and local accumulators [G].
*   **Performance:** Significantly faster than full volumetric ray marching with local lights and volumes at long range. It is efficient because it avoids complex intersection tests and restricts light integration to a single directional source [S1, unofficial].
*   **Strengths:** Seamless blending with near-range froxel fog; high performance at long distances; simple implementation [S1, unofficial].
*   **Limitations:** Cannot represent local light scattering or complex fog volume shapes; constant density assumption may look unrealistic in some scenes; quality depends heavily on step count [S1, unofficial].
*   **When to use:** Long-range atmospheric fog and clouds where local detail is not required [S1, unofficial].
*   **When not to use:** Near-range fog requiring local light interaction, or scenes with many distinct fog volumes [S1, unofficial].

## Background
The method is based on the system used in *Red Dead Redemption 2* (RDR2) for rendering long-range fog and clouds [S1, unofficial]. It was proposed as an extension to the Godot Engine's existing froxel-based volumetric fog system to provide high-quality volumetrics at distances beyond the froxel buffer's range [S1, unofficial]. The approach is particularly noted for its efficiency on mobile platforms when froxel fog is disabled or simplified [S1, unofficial].

## Sources
[S1] Implement ray marched volumetric fog as an extension of the current froxel-based solution, https://github.com/godotengine/godot-proposals/issues/8580, fetched 2026-10-26 (unofficial)
