# Multiple Scattering via Spatial Spreading and Ray Marching

Also called: Path Integral Based Multiple Scattering, Practical Multiple Scattering

## Overview
This method renders multiple scattering effects in volumetric media by approximating the spatial spreading of light using a point spread function (PSF) derived from path integral analysis, rather than simulating individual photon paths [S1, unofficial]. It distinguishes itself from Monte Carlo ray marching by offering significantly faster rendering times for qualitative effects like spatial blurring and shadowing, at the cost of higher memory usage and reduced quantitative accuracy regarding phase function shape [S1, unofficial].

## How it works
**Inputs and Outputs:**
*   **Input:** A volume density grid $\rho(\mathbf{x})$, absorption cross-section $C_{abs}$, scattering cross-section $C_{sca}$, precomputed light attenuation volumes (light volume pyramid) for each light source, and camera parameters [S1, unofficial].
*   **Output:** A rendered image with multiple scattering effects [S1, unofficial].

**Data Structures:**
1.  **Density Grid:** Stores $\rho(\mathbf{x})$ [S1, unofficial]. For a $128^3$ grid, this requires 8 Mb [S1, unofficial].
2.  **Light Volume Pyramid:** Stores reduced intensity/light attenuation for each light source [S1, unofficial]. Requires 32 Mb for the tested scene [S1, unofficial].
3.  **Precomputed $\ell_2$ Grid:** Stores the path length component associated with the light source part of the path [S1, unofficial]. Requires 8 Mb [S1, unofficial].

**Method Steps:**

1.  **Compute Scattering Coefficients:**
    Calculate the absorption coefficient $a(\mathbf{x})$ and scattering coefficient $b(\mathbf{x})$ for each voxel using the density $\rho(\mathbf{x})$:
    $$ a(\mathbf{x}) = C_{abs}\rho(\mathbf{x}) $$
    $$ b(\mathbf{x}) = C_{sca}\rho(\mathbf{x}) $$
    Where $C_{abs}$ is the absorption cross-section and $C_{sca}$ is the scattering cross-section [S1, unofficial].

2.  **Ray Marching Setup:**
    Initialize ray parameters and track $\ell_1$, the path length component associated with the camera part of the path (distance $s_1$), as the ray steps into the volume [S1, unofficial].
    *   Access the precomputed light volume pyramid to sample reduced intensity at the current position [S1, unofficial].

3.  **Adaptive Step Size Selection:**
    Determine the step size $dt$ based on the scattering regime [S1, unofficial]:
    *   **Single Scattering:** Use a small step size to resolve fine features of the participating media [S1, unofficial]. The single-scattering computation dominates the rendering time [S1, unofficial].
    *   **Multiple Scattering:** Use a progressively larger step size as the ray moves further away from the camera [S1, unofficial]. This is valid because the blur size (spatial spreading) monotonically increases with distance [S1, unofficial].

4.  **Accumulation Loop:**
    While the ray is within the volume and accumulated opacity is below threshold:
    a. Compute $a(\mathbf{p})$ and $b(\mathbf{p})$ from local density $\rho(\mathbf{p})$ using the cross-section formulas [S1, unofficial].
    b. Sample the precomputed light volume pyramid for reduced intensity at the current position [S1, unofficial].
    c. Compute the contribution of single scattering and multiple scattering [S1, unofficial].
    d. Update $\ell_1$ (camera path length) [S1, unofficial].
    e. Advance the ray: $\mathbf{p}_{new} = \mathbf{p} + dt \cdot \mathbf{d}$ [G].
    f. Update step size $dt$ for the next iteration based on distance from camera for the multiple scattering component [S1, unofficial].

5.  **Termination:**
    Stop when the ray exits the volume or accumulated alpha exceeds a threshold [G].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def render_multiple_scattering(ray_origin, ray_direction, density_grid, light_volume_pyramid, C_abs, C_sca, max_distance, samples_per_pixel=9):
    accumulated_color = [0.0, 0.0, 0.0]
    accumulated_alpha = 0.0
    
    # Ray initialization [G]
    p = list(ray_origin)
    l1 = 0.0
    base_dt = 0.01  # Base step size for single scattering [G]
    scale_factor = 10.0  # Scaling factor for adaptive step size [G]
    
    # Precompute direction normalization [G]
    d_len = math.sqrt(ray_direction[0]**2 + ray_direction[1]**2 + ray_direction[2]**2)
    dx, dy, dz = ray_direction[0]/d_len, ray_direction[1]/d_len, ray_direction[2]/d_len
    
    for _ in range(max_distance * 100):  # Safety loop bound [G]
        if l1 > max_distance:
            break
            
        # Adaptive step size: increases with distance for multiple scattering [S1, unofficial]
        dt = base_dt * (1.0 + l1 / scale_factor)
        
        # Sample density and compute coefficients [S1, unofficial]
        rho = density_grid.sample(p)
        a = C_abs * rho
        b = C_sca * rho
        
        # Sample reduced intensity from light volume pyramid [S1, unofficial]
        incident_intensity = light_volume_pyramid.sample(p)
        
        # Beer-Lambert transmittance and alpha contribution [G]
        extinction = (a + b) * dt
        transmittance = math.exp(-extinction)
        alpha_contribution = 1.0 - transmittance
        
        # Front-to-back accumulation [G]
        if alpha_contribution > 0.0:
            color_contribution = incident_intensity * alpha_contribution
            accumulated_color[0] += color_contribution[0] * (1.0 - accumulated_alpha)
            accumulated_color[1] += color_contribution[1] * (1.0 - accumulated_alpha)
            accumulated_color[2] += color_contribution[2] * (1.0 - accumulated_alpha)
            accumulated_alpha += alpha_contribution * (1.0 - accumulated_alpha)
            
            if accumulated_alpha >= 0.99:
                break
        
        # Update path length and advance ray [G]
        l1 += dt
        p[0] += dx * dt
        p[1] += dy * dt
        p[2] += dz * dt
        
    return accumulated_color
```

**Parameters:**
*   **Volume Grid Resolution:** $128^3$ voxels was used in the reference implementation [S1, unofficial].
*   **Samples per Pixel:** 9 samples per pixel were used for the complex scene [S1, unofficial].

**Edge Cases and Pitfalls:**
*   **Quantitative Accuracy:** The method considers only the overall statistics of the phase function, not its particular shape [S1, unofficial]. This results in quantitative differences compared to Monte Carlo simulations (e.g., Monte Carlo images may be slightly brighter) [S1, unofficial].
*   **Light Attenuation:** Computing multiply scattered light attenuation is not straightforward in this approximation [S1, unofficial].
*   **Memory vs. Time Trade-off:** Precomputing light attenuation volumes for each light source is expensive in terms of memory and preprocessing time, especially for scenes with many light sources [S1, unofficial].

## Operating characteristics
*   **Time Complexity:** Significantly faster than Monte Carlo ray marching [S1, unofficial]. For a complex inhomogeneous scene (800x800 resolution, 9 samples/pixel), rendering took ~30 minutes on a 1 GHz Powerbook G4 [S1, unofficial]. For a rising smoke example, it took ~10 minutes compared to ~3 hours for Monte Carlo [S1, unofficial].
*   **Memory Complexity:** Higher than Monte Carlo [S1, unofficial]. Total memory usage was ~48 Mb (8 Mb density, 32 Mb light volume pyramid, 8 Mb precomputed $\ell_2$) compared to ~8 Mb for Monte Carlo [S1, unofficial].
*   **Strengths:** Captures qualitative features like spatial blurring and shadowing efficiently [S1, unofficial]. Allows for adaptive step sizes that increase with distance for the multiple scattering component, speeding up computation [S1, unofficial].
*   **Limitations:** Less accurate quantitatively than Monte Carlo [S1, unofficial]. Precomputation cost scales with the number of light sources [S1, unofficial].
*   **When to Use:** When qualitative multiple scattering effects are desired and rendering speed is critical, and memory is not a severe constraint [S1, unofficial].
*   **When Not to Use:** When high quantitative accuracy is required, or when the scene has a very large number of light sources making precomputation prohibitive [S1, unofficial].

## Background
The method addresses the computational expense of simulating multiple scattering in participating media, which is typically done via Monte Carlo methods [S1, unofficial]. The approach leverages path integral analysis to derive a point spread function for spatial spreading, allowing for a more efficient approximation of multiple scattering effects [S1, unofficial]. Authors and publication year are not given in the sources.

## Sources
[S1] Practical Rendering of Multiple Scattering Effects in Participating Media, https://www.cs.cornell.edu/courses/cs667/2005sp/readings/premoze04.pdf, fetched 2026-10-28 (unofficial)
