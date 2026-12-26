# Hybrid Surface-Volume Rendering

Also called: Gas Visualization System, Gaseous volume rendering, Realistic volumetric gas rendering

## Overview
Hybrid Surface-Volume Rendering is a method for visualizing Computational Fluid Dynamics (CFD) data that combines physically-based atmospheric attenuation and illumination models for low-albedo gases with surface-based rendering techniques [S1, unofficial]. Unlike traditional isosurface rendering which captures only a small fraction of data, this system displays the entirety of the three-dimensional data [S1, unofficial]. It sets itself apart from siblings like [Empirical Translucent Volume Shading](4109-empirical-translucent-volume-shading.md) by explicitly integrating a fast scanline-buffer algorithm for surface objects with a dedicated gaseous volume rendering pass, aiming for photo-realistic images of transparent media [S1, unofficial].

## How it works
The method operates on a per-scanline basis, combining surface fragments and volume contributions into a unified z-buffer [S1, unofficial].

**Inputs and Outputs**
*   **Inputs:** A scene containing surface-defined objects and volumetric data (procedural or CFD grid); camera parameters; rendering flags (e.g., self-shadowing) [S1, unofficial].
*   **Outputs:** Final color image [S1, unofficial].

**Data Structures**
*   **Z-buffer fragment list:** A list per pixel containing fragments that partially or fully cover the pixel, sorted by average z-depth [S1, unofficial].
*   **Solid shadow table:** A data structure storing shadowing information for solid objects, used when self-shadowing is enabled [S1, unofficial].

**Algorithm Steps**
1.  **Surface Z-buffer Creation:** Create the z-buffer for a scanline and populate a list for each pixel with all fragments from surface-defined objects that partially or fully cover the pixel [S1, unofficial].
2.  **Volume Extent Determination:** If a volume is active for a pixel, determine the extent of volume rendering needed [S1, unofficial].
3.  **Volume Rendering Pass:** Perform volume rendering for the active volume sections, creating z-buffer fragments for the separate sections of the volumes [S1, unofficial]. Volume rendering ceases once full coverage of the pixel by volume or surface-defined elements is achieved [S1, unofficial].
4.  **Fragment Sorting:** Sort the z-buffer fragments into the z-buffer fragment list based on their average z-depth values [S1, unofficial].
5.  **Final Compositing:** Render the sorted z-buffer fragment list to produce the final color of the pixel [S1, unofficial].

**Pseudocode**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import random

def render_gas_section(ray_origin, ray_direction, step_size, self_shadowing, shadow_table, gas_sections):
    for section in gas_sections:
        final_color = [0.0, 0.0, 0.0]
        sum_density = 0.0
        transparency = 1.0
        sample_point = ray_origin
        # Determine ray bounds for this section [G]
        t_min, t_max = compute_section_bounds(section, sample_point, ray_direction)
        t = t_min
        while t < t_max:
            color, density, opacity = get_element_properties(sample_point, section)
            shadow = 1.0
            if self_shadowing:
                shadow = shadow_table.retrieve(sample_point)
            illumination = calculate_gas_illumination(opacity, density, shadow)
            final_color = [c + i for c, i in zip(final_color, illumination)]
            sum_density += density
            transparency = 1.0 - sum_density
            if transparency < 0.01:
                break
            # Monte Carlo sampling to reduce aliasing [G]
            jitter = random.uniform(0.0, step_size)
            sample_point = ray_origin + ray_direction * (t + jitter)
            t += step_size
            # Create z-buffer fragment for this volume section [S1, unofficial]
        return final_color
```

**Formulas**
The opacity approximates the integral of density along the ray [S1, unofficial]. The optical depth $\tau$ is defined as [S1, unofficial]:

$$ \tau = \int_{s_0}^{s_1} \rho(s) ds $$

Where:
*   $\tau$ is the optical depth of the material [S1, unofficial].
*   $\rho(s)$ is the density of the material at position $s$ [S1, unofficial].
*   $s_0$ is the starting point for the volume tracing [S1, unofficial].
*   $s_1$ is the ending point [S1, unofficial].

In discrete sampling, the opacity for an increment is the density obtained from evaluating a volume density function multiplied by the step-size [S1, unofficial]. The final increment along the ray may be smaller, so its opacity is scaled proportionally [S1, unofficial].

**Parameters**
*   **Transparency Threshold:** Tracing stops if transparency $< 0.01$ [S1, unofficial].
*   **Shadowing:** Optional flag for self-shadowing [S1, unofficial].

**Edge Cases and Pitfalls**
*   **Boundaries:** The final increment along the ray may be smaller than the standard step size, requiring proportional scaling of opacity to avoid artifacts [S1, unofficial].
*   **Coverage:** Volume rendering ceases once full coverage is achieved, which requires careful determination of the extent of volume rendering needed for each pixel [S1, unofficial].

## Operating characteristics
*   **Time Complexity:** Not given in the sources.
*   **Memory Complexity:** Not given in the sources.
*   **Measured Performance:** Rendering time for the gas visualization system is approximately 83 seconds on a HP 9000 Series Workstation model 735 for the sophisticated illumination model [S1, unofficial]. Simpler models took 64 seconds and 27 seconds respectively [S1, unofficial].
*   **Strengths:** Displays the entirety of 3D CFD data; provides perceptual cues for complex data; combines surface and volume rendering efficiently [S1, unofficial].
*   **Limitations:** Computationally expensive for high-quality illumination; relies on specific hardware for the reported performance times [S1, unofficial].
*   **When to use:** When visualizing low-albedo gases in CFD simulations where photo-realism and full data visibility are required [S1, unofficial].

## Background
Hybrid Surface-Volume Rendering was described in a paper by David S. Ebert, Roni Yagel, James N. Scott, and Yair Kurzion at IEEE Visualization '94, October 17-21, 1994 [S1, unofficial]. It was developed to address the limitations of surface-based rendering techniques (stream-lines, contour plots) which capture only a small fraction of 3D simulation data, often hiding important information [S1, unofficial]. The system was applied to visualize turbo-jet compressor data from CFD simulations [S1, unofficial].

## Sources
[S1] Volume Rendering Methods for Computational Fluid Dynamics Visualization, https://www.researchgate.net/profile/David-Ebert-4/publication/220943451_Volume_Rendering_Methods_for_Computational_Fluid_Dynamics_Visualization/links/00b7d51a73e2892e23000000/Volume-Rendering-Methods-for-Computational-Fluid-Dynamics-Visualization.pdf, fetched 2026-10-27 (unofficial)
