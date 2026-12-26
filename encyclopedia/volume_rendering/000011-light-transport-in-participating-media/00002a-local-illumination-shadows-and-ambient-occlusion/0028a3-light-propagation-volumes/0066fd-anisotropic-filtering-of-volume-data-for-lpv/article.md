# Anisotropic Filtering of Volume Data for LPV

Also called: Central Differencing for LPV Light Leaks, Radiance Gradient Dampening

## Overview
Anisotropic filtering of volume data for Light Propagation Volumes (LPV) is a post-processing mitigation technique applied during the LPV lighting stage to reduce light bleeding (leaks) through walls [S1, unofficial]. It uses a central difference scheme on Spherical Harmonic (SH) coefficients to detect if radiance is flowing away from the surface normal and dampens the sampled radiance if so [S1, unofficial].

## How it works
The method mitigates light leaks by comparing the directional derivative of radiance along the surface normal against the actual radiance distribution [S1, unofficial]. If the derivative indicates that light intensity drops sharply when moving into the wall (opposite the normal), the radiance is dampened [S1, unofficial].

### Inputs and Outputs
*   **Input:** Surface position $x$, surface normal $n$, LPV grid data containing Spherical Harmonic (SH) coefficients, cell size $h$ [S1, unofficial].
*   **Output:** Dampened radiance value $L_{out}$ [S1, unofficial].

### Data Structures
The LPV grid stores SH coefficients per cell [S1, unofficial]. LPV typically maintains three separate SH sets for RGB color channels [S1, unofficial].

### Steps
1.  **Evaluate Radiance at Current Position:** Evaluate the SH coefficients at the current surface location $x$ using the surface normal $n$ to obtain a scalar radiance value $c(x)$ [S1, unofficial].
2.  **Compute Radiance Gradient:** Compute the radiance gradient (directional derivative) along the surface normal $n$ using a central difference scheme [S1, unofficial]. This involves sampling SH coefficients at positions offset from the current cell center by half the cell size in the direction of $n$ and $-n$, denoted as $c(x + n/2)$ and $c(x - n/2)$ [S1, unofficial].
3.  **Detect Leak Direction:** Compare the computed gradient with the actual radiance direction [S1, unofficial]. If the differential implies that light flow is going away from the current normal (i.e., the radiance is diminishing in the direction opposed to the normal, indicating a leak into the wall), apply a dampening factor [S1, unofficial].
4.  **Apply Dampening:** Down-tone the sampled radiance using an empirical factor based on the differential [S1, unofficial]. This reduces the intensity of the leaked light [S1, unofficial].
5.  **Mitigate Hue Shifts:** To prevent hue shifts (e.g., pink or green artifacts) caused by the central difference yielding different results for individual RGB color channels, evaluate the central difference dampener using greyscale lightness instead of individual color channels [S1, unofficial]. Apply a common reduction factor to all color channels [S1, unofficial].

### Formulas
The gradient $G$ is computed as:
$$ G = c(x + \frac{n}{2}) - c(x - \frac{n}{2}) $$
The sign of this gradient indicates if radiance increases or decreases in the direction of the normal $n$ [S1, unofficial].

### Parameters
*   **Constant Ambient Weight:** A suggested mitigation strategy is to mix LPV output with a constant ambient term [S1, unofficial]. A typical weight is 0.5 for the constant term and 0.5 for LPV [S1, unofficial].
*   **Cell Size Offset:** The offset for the central difference is half the cell size ($h/2$) [S1, unofficial].

### Edge Cases and Pitfalls
*   **Black Holes:** Applying this technique carelessly can create 'black holes' (dark artifacts) or hue shifts (pink, green) on very dark areas containing light leaks [S1, unofficial].
*   **Hue Shifts:** Because LPV uses 3 separate SH sets for colors, the central difference tends to give different results for each channel [S1, unofficial].
*   **DC Component Artifacts:** Without this technique, LPV with 2-band SH often produces strong DC components that cause powerful leaks [S1, unofficial]. The technique mitigates this but does not eliminate it [S1, unofficial].
*   **Geometry Dependency:** LPV remains impractical for geometries not tightly controlled by an LPV-aware artist [S1, unofficial].

### Pseudocode
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def anisotropic_filter_lpv(surface_pos, surface_normal, lpv_grid, cell_size):
    # Evaluate scalar radiance c(x) using SH coefficients at surface_pos and normal [G]
    c_x = lpv_grid.evaluate_sh_scalar(surface_pos, surface_normal)
    
    # Compute central difference gradient along normal
    offset = surface_normal * (cell_size / 2.0)
    pos_fwd = surface_pos + offset
    pos_bwd = surface_pos - offset
    
    c_fwd = lpv_grid.evaluate_sh_scalar(pos_fwd, surface_normal)
    c_bwd = lpv_grid.evaluate_sh_scalar(pos_bwd, surface_normal)
    
    gradient = c_fwd - c_bwd
    
    # Evaluate dampener on greyscale lightness to prevent hue shifts [S1, unofficial]
    lightness_x = 0.2126 * c_x.x + 0.7152 * c_x.y + 0.0722 * c_x.z
    lightness_fwd = 0.2126 * c_fwd.x + 0.7152 * c_fwd.y + 0.0722 * c_fwd.z
    lightness_bwd = 0.2126 * c_bwd.x + 0.7152 * c_bwd.y + 0.0722 * c_bwd.z
    
    gradient_lightness = lightness_fwd - lightness_bwd
    
    # Apply empirical dampening factor based on differential [G]
    dampening_factor = max(0.0, 1.0 - gradient_lightness)
    
    # Apply uniform reduction to all color channels
    return c_x * dampening_factor
```

## Subtopics

### Octree Light Propagation Volumes
Uses an octree structure instead of a uniform grid to improve spatial coherence and reduce leaks by adapting resolution to geometry [G]. Choose when geometry is sparse or highly detailed [G]. [Link](12437-octree-light-propagation-volumes.md)

## Operating characteristics
*   **Time Complexity:** $O(1)$ per surface point, as it requires a constant number of SH evaluations (3 positions: current, forward, backward) [G].
*   **Memory Complexity:** $O(1)$ additional memory, as it does not require storing extra data structures [G].
*   **Measured Performance:** The source notes that the technique works in approximately 70% of cases [S1, unofficial].
*   **Strengths:** Simple to implement; effectively reduces light bleeding through walls without modifying the core LPV data structure [G].
*   **Limitations:** Does not eliminate leaks entirely; prone to creating black holes or hue shifts if applied carelessly; requires tight geometric control (e.g., minimum wall thickness) to be effective [S1, unofficial].
*   **When to Use:** When using standard LPV with 2-band SH and encountering light leaks through thin walls [S1, unofficial].
*   **When Not to Use:** When high-fidelity indirect illumination is required for complex, uncontrolled geometry; LPV remains impractical here and requires artist-controlled geometry or blocker walls instead [S1, unofficial].

## Background
The central difference technique was introduced by an AMD paper during a demo featuring crystals flying in a tunnel [S1, unofficial]. It was developed as a heuristic to address the limitations of 2-band SH in LPV, which often produce strong DC components leading to powerful light leaks [S1, unofficial]. Square Enix has been noted to use manually designed blocker walls to kill leaks, similar to the geometry volume approach, indicating industry adoption of complementary mitigation strategies [S1, unofficial].

## Sources
[S1] Light Propagation Volumes: Anisotropic filtering of volume data, https://gamedev.stackexchange.com/questions/68017, fetched 2026-10-29 (unofficial)
