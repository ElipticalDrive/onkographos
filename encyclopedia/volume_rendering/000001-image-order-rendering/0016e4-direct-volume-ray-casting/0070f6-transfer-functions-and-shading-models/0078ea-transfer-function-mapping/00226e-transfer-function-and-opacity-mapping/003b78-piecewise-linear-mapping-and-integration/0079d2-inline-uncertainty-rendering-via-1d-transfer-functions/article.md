# Inline Uncertainty Rendering via 1D Transfer Functions

Also called: Inline processing (1D), Uncertainty-to-opacity mapping

## Overview
This method incorporates uncertainty information directly into the volume rendering process by mapping primary field values (e.g., salinity, temperature) to the color emission function and uncertainty values (e.g., Monte-Carlo ensemble variance) to the differential opacity function [S1]. It differs from standard volume rendering, which typically uses a single scalar field for both emission and opacity, by employing two separate 1D transfer functions to independently control color and visibility [S1].

## How it works
**Inputs and Outputs:**
*   **Inputs:** A 3D scalar grid for the primary field (e.g., salinity) and a 3D scalar grid for the uncertainty field (e.g., variance) [S1].
*   **Outputs:** A 2D color image composited onto a black background with white grid lines [S1].

**Data Structures:**
*   Two 3D scalar grids of identical dimensions [S1].
*   Two 1D transfer functions: $TF_E$ maps normalized primary values to color emission $E$, and $TF_\delta$ maps normalized uncertainty values to differential opacity $\delta$ [G].

**Formulas:**
The rendering equation follows the classic volume rendering integral [S1]:

$$C(a, b) = \int_a^b E(s) e^{-\int_a^s \delta(x) dx} ds$$

Where:
*   $C(a, b)$ is the color intensity contribution through a line from position $a$ to $b$ [S1].
*   $E(s)$ is the color emission at position $s$, derived from the primary field value [S1].
*   $\delta(x)$ is the differential opacity at position $x$, derived from the uncertainty value [S1].

**Steps:**
1.  **Normalize Data:** Normalize both primary field values and uncertainty values to lie between 0 and 1 [S1].
2.  **Map Emission:** For each sample point along the ray, retrieve the primary field value and map it to an emission color $E$ using $TF_E$ [S1].
3.  **Map Opacity:** For each sample point, retrieve the uncertainty value and map it to a differential opacity $\delta$ using $TF_\delta$ [S1].
4.  **Composite:** Integrate the equation along the ray to produce the final pixel color [S1].

**Parameters:**
*   **Opacity Thresholds:** Specific thresholds determine when uncertainty is considered "high" [S1].
    *   One experiment maps uncertainty values above 0.2 to high opacity [S1].
    *   Another experiment maps uncertainty values above 0.5 to high opacity [S1].
*   **Mapping Direction:** The default experiment maps increasing uncertainty to increasing opacity [S1].

**Pitfalls:**
*   **Occlusion:** Regions with low uncertainty do not automatically appear more transparent because they may be occluded by accumulated opacities from other viewing angles or higher opacity regions along the ray [S1].
*   **Detail Loss:** Mapping increasing uncertainty to decreasing opacity (making high uncertainty regions transparent) can wash out fine structural details in the uncertainty field and create ambiguity due to varying volume thickness and depth [S1].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def intersect_box(origin, direction, bounds):
    """Standard slab method ray-box intersection. bounds = [min_x, min_y, min_z, max_x, max_y, max_z]"""
    t_min = -float('inf')
    t_max = float('inf')
    for i in range(3):
        if direction[i] == 0.0:
            if origin[i] < bounds[i] or origin[i] > bounds[i + 3]:
                return None, None
        else:
            t1 = (bounds[i] - origin[i]) / direction[i]
            t2 = (bounds[i + 3] - origin[i]) / direction[i]
            t_min = max(t_min, min(t1, t2))
            t_max = min(t_max, max(t1, t2))
    if t_max < 0.0 or t_min > t_max:
        return None, None
    return t_min, t_max

def sample_3d(grid, pos):
    """Trilinear interpolation from a 3D grid [G]"""
    # grid is a list of lists of lists: grid[z][y][x]
    # pos is [x, y, z] in grid coordinates
    x, y, z = pos
    ix = int(math.floor(x))
    iy = int(math.floor(y))
    iz = int(math.floor(z))
    fx = x - ix
    fy = y - iy
    fz = z - iz
    
    # Clamp indices to grid bounds
    dx = min(ix + 1, len(grid[0][0]) - 1)
    dy = min(iy + 1, len(grid[0]) - 1)
    dz = min(iz + 1, len(grid) - 1)
    ix = max(ix, 0)
    iy = max(iy, 0)
    iz = max(iz, 0)
    
    c00 = grid[iz][iy][ix] * (1 - fx) + grid[iz][iy][dx] * fx
    c01 = grid[iz][iy + 1][ix] * (1 - fx) + grid[iz][iy + 1][dx] * fx
    c10 = grid[iz + 1][iy][ix] * (1 - fx) + grid[iz + 1][iy][dx] * fx
    c11 = grid[iz + 1][iy + 1][ix] * (1 - fx) + grid[iz + 1][iy + 1][dx] * fx
    
    c0 = c00 * (1 - fy) + c01 * fy
    c1 = c10 * (1 - fy) + c11 * fy
    
    return c0 * (1 - fz) + c1 * fz

def normalize(value, min_val, max_val):
    """Min-max scaling to [0, 1] [G]"""
    if max_val == min_val:
        return 0.0
    return max(0.0, min(1.0, (value - min_val) / (max_val - min_val)))

def render_inline_uncertainty(primary_field, uncertainty_field, tf_emission, tf_opacity, 
                              ray_origin, ray_direction, bounds, step_size, 
                              primary_min, primary_max, uncertainty_min, uncertainty_max):
    """Renders a volume using inline uncertainty mapping."""
    t_min, t_max = intersect_box(ray_origin, ray_direction, bounds)
    if t_min is None:
        return [0.0, 0.0, 0.0]
    
    # Clamp start to 0.0 if ray origin is inside the volume
    t = max(t_min, 0.0)
    
    color_accum = [0.0, 0.0, 0.0]
    transmittance = 1.0
    
    while t < t_max:
        pos = [ray_origin[i] + ray_direction[i] * t for i in range(3)]
        
        primary_val = sample_3d(primary_field, pos)
        uncertainty_val = sample_3d(uncertainty_field, pos)
        
        norm_primary = normalize(primary_val, primary_min, primary_max)
        norm_uncertainty = normalize(uncertainty_val, uncertainty_min, uncertainty_max)
        
        E = tf_emission(norm_primary)  # Returns [r, g, b]
        delta = tf_opacity(norm_uncertainty)
        
        # Discrete segment opacity from differential opacity delta
        alpha_seg = 1.0 - math.exp(-delta * step_size)
        
        # Front-to-back compositing matching the integral form
        color_accum = [color_accum[i] + E[i] * alpha_seg * transmittance for i in range(3)]
        transmittance *= (1.0 - alpha_seg)
        
        t += step_size
        
        # Early termination when ray is fully occluded
        if transmittance < 1e-6:
            break
            
    return color_accum
```

## Subtopics

### Piecewise Density Approximation for Reparameterized Sampling
Not given in the sources. [1139-piecewise-density-approximation-for-reparameterized-sampling.md]

### Piecewise Linear Opacity Mapping with Gradient Scaling
Not given in the sources. [1335-piecewise-linear-opacity-mapping-with-gradient-scaling.md]

### Linear Opacity Interpolation
Not given in the sources. [7016-linear-opacity-interpolation.md]

### Piecewise Linear Opacity Approximation
Not given in the sources. [23186-piecewise-linear-opacity-approximation.md]

### Piecewise Quadratic Volume Rendering
Not given in the sources. [23189-piecewise-quadratic-volume-rendering.md]

## Operating characteristics
*   **Time Complexity:** Linear with respect to the number of samples along each ray, $O(N)$, where $N$ is the number of samples [S1].
*   **Memory Complexity:** Requires storage for two 3D scalar fields (primary data and uncertainty) [S1].
*   **Strengths:** Directly visualizes uncertainty as a structural component of the rendering; allows for separate tuning of color and visibility [S1].
*   **Limitations:** High uncertainty regions may occlude underlying structures if mapped to high opacity; low uncertainty regions may not appear transparent due to occlusion from other parts of the volume [S1]. Mapping uncertainty to transparency can wash out fine details [S1].
*   **When to Use:** When the goal is to highlight regions of high uncertainty in a scalar field, such as in oceanographic or meteorological forecasts [S1].
*   **When Not to Use:** When fine structural details of the uncertainty field itself are critical and need to be preserved without occlusion effects [S1].

## Background
This method was introduced in the context of visualizing oceanographic forecast data, specifically temperature and salinity fields derived from Monte-Carlo ensembles [S1]. The approach was proposed to provide accurate estimates of errors in these forecasts by directly incorporating variance information into the visualization [S1]. It was presented at the VisSym workshop [S1].

## Sources
[S1] Volume Rendering Data with Uncertainty Information, https://doi.org/10.2312/vissym/vissym01/243-252, fetched 2026-10-26
