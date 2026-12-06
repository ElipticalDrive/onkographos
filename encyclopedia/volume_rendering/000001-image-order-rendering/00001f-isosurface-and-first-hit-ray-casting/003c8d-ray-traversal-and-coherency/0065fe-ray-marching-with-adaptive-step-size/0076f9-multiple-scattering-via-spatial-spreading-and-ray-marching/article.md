# Multiple Scattering via Spatial Spreading and Ray Marching

Also called: Path Integral Based Multiple Scattering, Practical Multiple Scattering

## Overview
This method renders multiple scattering effects in volumetric media by approximating the spatial spreading of light using a point spread function (PSF) derived from path integral analysis, rather than simulating individual photon paths [S1, unofficial]. It distinguishes itself from Monte Carlo methods by capturing qualitative features like spatial blurring and shadowing significantly faster, at the cost of higher memory usage and reduced quantitative accuracy regarding phase function shape [S1, unofficial].

## How it works
**Inputs and Outputs:**
*   **Input:** A volume grid storing density $\rho(\mathbf{x})$; absorption cross-section $C_{abs}$; scattering cross-section $C_{sca}$; precomputed light attenuation volumes (light volume pyramid) for each light source; camera parameters [S1, unofficial].
*   **Output:** Final image color for each pixel [G].

**Data Structures:**
1.  **Density Grid:** Stores $\rho(\mathbf{x})$ [S1, unofficial]. For a $128^3$ voxel grid, this requires 8 Mb [S1, unofficial].
2.  **Light Volume Pyramid:** Stores reduced intensity/light attenuation for each light source [S1, unofficial]. Requires 32 Mb [S1, unofficial].
3.  **Precomputed $\ell_2$ Volume:** Stores precomputed values for the light path component [S1, unofficial]. Requires 8 Mb [S1, unofficial].
*   **Total Memory:** Approximately 48 Mb for the described setup [S1, unofficial].

**Scattering Coefficients:**
The extinction coefficient $a(\mathbf{x})$ and scattering coefficient $b(\mathbf{x})$ are computed from density:
$$ a(\mathbf{x}) = C_{abs}\rho(\mathbf{x}) $$
$$ b(\mathbf{x}) = C_{sca}\rho(\mathbf{x}) $$
where $\rho(\mathbf{x})$ is the density at point $\mathbf{x}$ [S1, unofficial].

**Algorithm Steps:**
1.  **Preprocessing:** Construct the light volume pyramid and precompute $\ell_2$ values for all light sources [S1, unofficial]. This step is performed once per light source [S1, unofficial].
2.  **Ray Marching Setup:** For each pixel, cast a ray from the camera into the volume [G]. Initialize the camera path length $s_1 = 0$ and the associated light transport term $\ell_1 = 1.0$ [G].
3.  **Adaptive Step Sizing:** Determine the step size for the current sample [G].
    *   **Single Scattering Component:** Use a small, fixed step size to resolve fine features of the participating media [S1, unofficial].
    *   **Multiple Scattering Component:** Use a progressively larger step size as the ray moves further from the camera [S1, unofficial]. This is valid because the blur size (spatial spreading) monotonically increases with distance [S1, unofficial].
4.  **Sample Integration:** At each step along the ray:
    *   Sample the density $\rho(\mathbf{x})$ and compute $a(\mathbf{x})$ and $b(\mathbf{x})$ [S1, unofficial].
    *   **Camera Path ($\ell_1$):** Update $\ell_1$ based on the transmittance along the camera path segment $s_1$ [S1, unofficial].
    *   **Light Path ($\ell_2$):** Retrieve the precomputed $\ell_2$ value from the light volume pyramid for the current position [S1, unofficial].
    *   **Multiple Scattering Contribution:** Apply the spatial spreading (blurring) approximation using the PSF derived from path integral analysis to the incident radiance [S1, unofficial]. This approximates the effect of light scattering multiple times before reaching the camera [S1, unofficial].
    *   **Accumulation:** Accumulate the color contribution using front-to-back compositing, combining single scattering (computed with fine steps) and multiple scattering (computed with adaptive, coarser steps) [S1, unofficial].
5.  **Termination:** Stop when the ray exits the volume or the accumulated transmittance falls below a threshold [G].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def render_multiple_scattering(volume_grid, light_volumes, camera_ray):
    # Standard ray marching initialization [G]
    s1 = 0.0
    l1 = 1.0
    step_size = 0.01  # Initial step size [G]
    color = (0.0, 0.0, 0.0)
    
    while s1 < volume_grid.max_distance:
        pos = camera_ray.origin + camera_ray.direction * s1
        rho = volume_grid.sample(pos)
        
        # Compute coefficients from density [S1, unofficial]
        a = 1.0 * rho  # C_abs assumed 1.0 for example [G]
        b = 1.0 * rho  # C_sca assumed 1.0 for example [G]
        
        # Single scattering integration requires fine steps [S1, unofficial]
        # ... (Standard single scattering integration) ...
        
        # Multiple scattering component uses adaptive larger steps [S1, unofficial]
        l2_total = 0.0
        for light_idx in range(len(light_volumes)):
            l2_total += light_volumes[light_idx].sample(pos)
            
        # Source does not specify exact PSF blur implementation [Comment]
        # blur_width = calculate_blur_width(s1, a, b)
        # blurred_radiance = apply_psf_blur(l2_total, blur_width)
        blurred_radiance = l2_total  # Placeholder for PSF application [Comment]
        
        multiple_scatter_term = b * blurred_radiance * l1
        color += multiple_scatter_term * step_size
        
        transmittance = exp(-a * step_size)
        l1 *= transmittance
        
        # Step size grows with distance s1 as blur size increases [S1, unofficial]
        # Source does not specify exact adaptive step function [Comment]
        step_size = step_size * 1.1  # Example growth [G]
        
        s1 += step_size
        
    return color
```

**Edge Cases and Pitfalls:**
*   **Phase Function Approximation:** The method considers only the overall statistics of the phase function, not its particular shape [S1, unofficial]. This results in quantitative differences compared to Monte Carlo simulations [S1, unofficial].
*   **Attenuation Calculation:** The computation of multiply scattered light attenuation is not straightforward and may require further investigation for high accuracy [S1, unofficial].
*   **Light Source Count:** Precomputing light attenuation volumes for each light source becomes expensive in terms of time and space if there are many light sources [S1, unofficial].

## Operating characteristics
*   **Time Complexity:** Significantly faster than Monte Carlo methods [S1, unofficial]. For a complex inhomogeneous scene (800x800 resolution, 9 samples per pixel), rendering took approximately 30 minutes on a 1 GHz Powerbook G4 [S1, unofficial]. For a rising smoke example, it took ~10 minutes compared to ~3 hours for Monte Carlo [S1, unofficial].
*   **Memory Complexity:** Higher than Monte Carlo [S1, unofficial]. The described implementation uses ~48 Mb (8 Mb density, 32 Mb light volume pyramid, 8 Mb precomputed $\ell_2$) compared to ~8 Mb for Monte Carlo [S1, unofficial].
*   **Scaling:** Performance scales with the number of light sources due to the precomputation of light volumes [S1, unofficial].
*   **Strengths:** Captures qualitative features like spatial blurring and shadowing efficiently; much faster than Monte Carlo for qualitative results [S1, unofficial].
*   **Limitations:** Less quantitative accuracy than Monte Carlo; high memory usage; precomputation cost for many lights [S1, unofficial].
*   **When to Use:** When qualitative multiple scattering effects (glow, blurring) are desired and computational time is a constraint, and memory is available [S1, unofficial].
*   **When Not to Use:** When quantitative accuracy of phase function effects is critical, or when memory is severely constrained [S1, unofficial].

## Background
The method was presented by Preim et al. in "Practical Rendering of Multiple Scattering Effects in Participating Media" [S1, unofficial]. It addresses the high computational cost of direct numerical simulation of multiple scattering (e.g., via Monte Carlo ray marching) by leveraging spatial spreading [S1, unofficial]. The core innovation is the derivation of a point spread function (PSF) from path integral analysis, which allows for the approximation of multiple scattering effects through blurring rather than explicit path tracing [S1, unofficial]. This approach was shown to be effective for both homogeneous and inhomogeneous media, such as clouds and smoke [S1, unofficial].

## Sources
[S1] PDF Practical Rendering of Multiple Scattering Effects in ParticipatingMedia, https://www.cs.cornell.edu/courses/cs667/2005sp/readings/premoze04.pdf, fetched 2026-10-28 (unofficial)
