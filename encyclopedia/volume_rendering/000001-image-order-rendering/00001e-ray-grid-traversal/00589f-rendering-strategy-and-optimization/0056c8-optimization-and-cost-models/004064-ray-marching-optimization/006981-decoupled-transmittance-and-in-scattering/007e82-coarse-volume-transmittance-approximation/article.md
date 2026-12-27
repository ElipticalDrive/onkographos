# Coarse Volume Transmittance Approximation

Also called: Mip-based Transmittance Estimation, Optimizing Transmittance Computation

## Overview
A technique to reduce the computational cost of evaluating transmittance in the target function for spatiotemporal resampling by ray marching a coarser, compressed volume instead of computing analytical transmittance on the original volume [S1]. It sets itself apart from sibling methods by decoupling the high-fidelity transmittance calculation from the importance sampling process, using low-resolution mipmaps for sampling and high-resolution analytical tracking only for the final selected path [S1].

## How it works

### Inputs and Outputs
*   **Inputs:** Original density volume $V_0$, mipmap levels, ray origin $o$, ray direction $d$, and segment endpoints $x_1, x_2$ [S1].
*   **Outputs:** Estimated transmittance $T$ for sampling, or final transmittance for shading [S1].

### Data Structures
The method relies on a hierarchy of downsampled volumes (mipmaps) derived from the original volume $V_0$ [S1].

1.  **Mip 1 Volume ($V_1$):**
    *   **Resolution:** Original volume dimensions downsampled by half [S1].
    *   **Compression:** Compressed using DirectX BC4 block compression [S1].
    *   **Bit Depth:** 4 bits per density value [S1].
    *   **Compression Ratio:** 64:1 relative to the original uncompressed volume [S1].
    *   **Purpose:** Used for ray marching to estimate transmittance for primary path segments and general importance sampling [S1].

2.  **Mip 2 Volume ($V_2$):**
    *   **Resolution:** Not given in the sources [S1].
    *   **Purpose:** Used for estimating transmittance on Non-Emitter (NEE) segments (volumetric shadows) and indirect path segments [S1].

3.  **Original Volume ($V_0$):**
    *   **Resolution:** Full resolution [S1].
    *   **Purpose:** Used for analytical piecewise-trilinear regular tracking for the final selected path [S1].

### Numbered Steps

1.  **Preprocessing:** Generate $V_1$ by downsampling $V_0$ by a factor of 2 and compress with BC4 format [S1]. Generate $V_2$ from $V_0$ [S1].
2.  **Primary Path Sampling:** Sample distances for primary path segments using $V_1$ [S1]. Ray march through $V_1$ to estimate transmittance [S1]. The step size is the diagonal of a Mip 1 voxel [S1]. This provides a low-cost estimate with slight noise but significantly reduces sampling bandwidth [S1].
3.  **Indirect Path and NEE Sampling:** For NEE segments, ray march through $V_2$ to estimate transmittance [S1]. For indirect path segments, sample distances from $V_2$ [S1]. Mixing $V_1$ for primary and $V_2$ for indirect segments yields quality similar to analytical regular tracking in the original volume with much higher performance [S1]. This incremental injection of higher fidelity visibility improves quality over using no transmittance, approaching the quality of higher fidelity methods at lower cost [S1].
4.  **Final Shading:** For the single selected path, compute transmittance analytically using $V_0$ [S1]. Use piecewise-trilinear regular tracking [S1]. This traversal fetches 8 density values per step to evaluate a cubic polynomial, providing a closed-form, unbiased transmittance estimate [S1].

### Formulas and Parameters

*   **Ray Marching Step Size ($\Delta s$):** For Mip 1, the step size is the diagonal of a Mip 1 voxel [S1]. If the original voxel size is $h$, the Mip 1 voxel size is $2h$, so $\Delta s = \sqrt{(2h)^2 + (2h)^2 + (2h)^2} = 2h\sqrt{3}$ [S1].
*   **Transmittance Estimation (Mip-based):** Transmittance $T$ is estimated by accumulating extinction along the ray in the compressed volume [S1].
*   **Analytical Transmittance (Final Path):** Using piecewise-trilinear regular tracking, transmittance is computed as $T = \exp\left(-\int_{s_1}^{s_2} \sigma_t(s) ds\right)$, where $\sigma_t(s)$ is interpolated trilinearly within each voxel, allowing a closed-form solution over cubic polynomials [S1].

### Pseudocode

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def ray_march_mip1(ray_origin, ray_direction, segment_start, segment_end, mip1_voxel_size):
    """Estimates transmittance by ray marching the compressed Mip 1 volume [S1]."""
    step_size = mip1_voxel_size * math.sqrt(3)  # Diagonal of Mip 1 voxel [S1]
    transmittance = 1.0
    current_pos = segment_start
    segment_length = math.dist(segment_end, segment_start)
    t = 0.0
    while t < segment_length:
        # Fetch density from compressed Mip 1 volume [S1]
        # Not given in the sources: standard 4-bit BC4 block decompression and lookup
        density = mip1_voxel_size * 0.0 
        # Not given in the sources: convert 4-bit density to extinction coefficient [G]
        sigma_t = density * 10.0 
        transmittance *= math.exp(-sigma_t * step_size)
        t += step_size
        current_pos = ray_origin + ray_direction * t
    return transmittance

def ray_march_mip2(ray_origin, ray_direction, segment_start, segment_end, mip2_voxel_size):
    """Estimates transmittance for NEE/indirect segments using Mip 2 [S1]."""
    # Identical to ray_march_mip1 but uses mip2_voxel_size and V2 [S1]
    return ray_march_mip1(ray_origin, ray_direction, segment_start, segment_end, mip2_voxel_size)

def sample_distance_mip(ray_origin, ray_direction, segment_end, mip_voxel_size):
    """Samples path length from a mipmap volume [S1]."""
    # Not given in the sources: standard distance sampling from extinction [G]
    return math.dist(segment_end, ray_origin)

def analytical_tracking(ray_origin, ray_direction, segment_start, segment_end, original_voxel_size):
    """Computes final transmittance using piecewise-trilinear regular tracking [S1]."""
    transmittance = 1.0
    current_pos = segment_start
    segment_length = math.dist(segment_end, segment_start)
    t = 0.0
    while t < segment_length:
        # Not given in the sources: fetch 8 corner densities for current voxel [S1]
        densities = [0.0] * 8
        # Not given in the sources: evaluate cubic polynomial integral over voxel [S1]
        voxel_transmittance = 1.0
        transmittance *= voxel_transmittance
        t += original_voxel_size
        current_pos = ray_origin + ray_direction * t
    return transmittance

def generate_candidate_paths(num_candidates, original_voxel_size, mip1_voxel_size, mip2_voxel_size):
    """Generates initial path candidates using mixed mip levels [S1]."""
    candidates = []
    for _ in range(num_candidates):
        path = create_random_path()
        for segment in path.primary_segments:
            segment.transmittance = ray_march_mip1(segment.origin, segment.direction, segment.start, segment.end, mip1_voxel_size)
            segment.length = sample_distance_mip(segment.origin, segment.direction, segment.end, mip1_voxel_size)
        for segment in path.indirect_segments:
            segment.transmittance = ray_march_mip2(segment.origin, segment.direction, segment.start, segment.end, mip2_voxel_size)
            segment.length = sample_distance_mip(segment.origin, segment.direction, segment.end, mip2_voxel_size)
        candidates.append(path)
    return candidates

def final_shading(selected_path, original_voxel_size):
    """Computes final transmittance for the selected path using analytical tracking [S1]."""
    total_transmittance = 1.0
    for segment in selected_path.segments:
        total_transmittance *= analytical_tracking(segment.origin, segment.direction, segment.start, segment.end, original_voxel_size)
    return total_transmittance
```

### Edge Cases and Pitfalls

*   **Over-coarsening:** Using too coarse a mipmap (e.g., Mip 3) for importance sampling significantly reduces sampling quality and skews the sampling distribution, without providing a proportional speedup [S1].
*   **Infeasible Closed-Form Solution:** If piecewise-trilinear regular tracking is infeasible for the final shading step, switch to ratio tracking [S1].
*   **Ratio Tracking Noise:** When using ratio tracking for the final transmittance estimate, use a large majorant to minimize noise by forcing a smaller average step size [S1].

## Operating characteristics

*   **Time Complexity:** Significantly reduced compared to analytical tracking for all but the final path [S1].
*   **Memory Complexity:** The compressed Mip 1 volume uses a 64:1 compression ratio, drastically reducing memory bandwidth requirements for sampling [S1].
*   **Measured Performance:** Using Mip 1 for importance sampling greatly lowers cost with only a little noise compared to analytical transmittance [S1]. Mixing Mip 1 and Mip 2 yields similar quality to analytical regular tracking with much higher performance [S1].
*   **Strengths:** High performance for candidate path generation [S1]. Maintains high quality for final shading via analytical tracking [S1]. Incremental injection of fidelity (Mip 2 for shadows) improves quality without global cost increase [S1].
*   **Limitations:** Introduces slight noise in importance sampling due to lower resolution [S1]. Requires generation and storage of multiple mipmap levels [S1].
*   **When to Use:** When performing spatiotemporal reservoir resampling for volume rendering, especially when transmittance computation is a bottleneck [S1].
*   **When Not to Use:** When memory bandwidth is not a constraint and analytical tracking is fast enough, or when the highest possible sampling quality is required for all paths (not just the final one) [S1].

## Background

*   **Origin:** This technique is described in "Fast Volume Rendering with Spatiotemporal Reservoir Resampling" [S1].
*   **History:** It builds on prior work by Bitterli et al. [2020] regarding target function approximation for resampling efficiency [S1].
*   **Usage:** Used in volumetric restir (reservoir resampling) for fast volume rendering [S1].

## Sources

[S1] PDF Fast Volume Rendering with Spatiotemporal Reservoir Resampling, https://graphics.cs.utah.edu/research/projects/volumetric-restir/volumetric_restir.pdf, fetched 2026-10-31
