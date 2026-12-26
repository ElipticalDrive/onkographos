# Inline Uncertainty Rendering via 1D Transfer Functions

Also called: Inline processing (1D), Uncertainty-to-opacity mapping

## Overview
This method incorporates uncertainty information directly into the volume rendering process by mapping primary field values (e.g., salinity or temperature) to the color emission function and uncertainty values (e.g., ensemble variance) to the differential opacity function [S1]. It solves the problem of visualizing scalar fields where data reliability varies spatially, allowing users to distinguish between high-confidence structures and uncertain regions [S1].

## How it works
**Inputs:**
1. Primary scalar field $V(\mathbf{p})$ representing the physical quantity (e.g., salinity or temperature) [S1].
2. Uncertainty scalar field $U(\mathbf{p})$ representing data reliability (e.g., variance of a Monte-Carlo ensemble) [S1].
3. Two 1D transfer functions: $T_E$ mapping normalized primary values to emission color $\mathbf{c}$, and $T_U$ mapping normalized uncertainty values to differential opacity $\delta$ [S1].

**Outputs:**
Rendered color intensity $C(a, b)$ for each pixel ray traversing from position $a$ to $b$ [S1].

**Data Structures:**
*   $V$: 3D scalar field of primary values [S1].
*   $U$: 3D scalar field of uncertainty values [S1].
*   $T_E$: Function mapping normalized primary values to $\mathbf{c} \in [0,1]^3$ [S1].
*   $T_U$: Function mapping normalized uncertainty values to $\delta \in [0,1]$ [S1].

**Steps:**
1. **Normalize Data:** Normalize $V$ and $U$ values to the range $[0, 1]$ for the transfer functions [S1].
2. **Map Emission:** For each sample point along the ray, evaluate $T_E(V(\mathbf{p}))$ to obtain the emission color $\mathbf{c}$ [S1].
3. **Map Opacity:** For each sample point, evaluate $T_U(U(\mathbf{p}))$ to obtain the differential opacity $\delta$ [S1].
    *   Typical mapping: Increase $\delta$ as $U$ increases [S1].
    *   Thresholds: Uncertainty values above $0.2$ or $0.5$ are mapped to high opacity depending on the desired emphasis [S1].
4. **Composite:** Integrate along the ray using the front-to-back equation:
    $$ C(a, b) = \int_a^b E(s) e^{-\int_a^s \delta(x) dx} ds $$
    where $E(s)$ is the color emission at $s$ and $\delta(x)$ is the differential opacity at $x$ [S1].
5. **Background:** Composite the result against a black background with white grid lines to accentuate transparency differences [S1].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def render_ray(V_grid, U_grid, T_E, T_U, ray_origin, ray_direction, step_size, ray_length):
    if ray_length <= 0:
        return [0.0, 0.0, 0.0]
    
    # Normalize direction to ensure step_size corresponds to physical distance
    d_len = math.sqrt(ray_direction[0]**2 + ray_direction[1]**2 + ray_direction[2]**2)
    if d_len == 0:
        return [0.0, 0.0, 0.0]
    d = [ray_direction[i] / d_len for i in range(3)]
    
    tau = 0.0
    color_acc = [0.0, 0.0, 0.0]
    t = 0.0
    
    while t < ray_length:
        p = [ray_origin[i] + d[i] * t for i in range(3)]
        v_val = V_grid.sample(p)
        u_val = U_grid.sample(p)
        c = T_E(v_val)
        delta = T_U(u_val)
        
        alpha = 1.0 - math.exp(-delta * step_size)
        transmittance = math.exp(-tau)
        
        for i in range(3):
            color_acc[i] += c[i] * alpha * transmittance
            
        tau += delta * step_size
        t += step_size
        
    return color_acc
```

**Pitfalls:**
*   Regions with low uncertainty do not automatically produce more transparent regions because of potential occlusion with accumulated opacities from different viewing angles [S1].
*   Mapping increasing uncertainty to decreasing opacity makes high uncertainty regions transparent, but this washes out fine structural details in the uncertainty field and creates ambiguity due to varying volume thickness and depth [S1].

## Operating characteristics
*   **Complexity:** Linear in the number of samples per ray, matching standard direct volume ray casting [G].
*   **Strengths:** Directly visualizes data reliability and relies on simple, standard 1D transfer functions [S1].
*   **Limitations:** Ambiguity in interpreting transparent regions due to occlusion, and potential loss of fine detail if opacity mapping is inverted [S1].

## Background
Originated in the context of visualizing oceanographic forecast data (temperature and salinity) where ensemble variances provide uncertainty estimates [S1]. The method was introduced to allow scientists to visually distinguish between confident and uncertain regions in scalar fields [S1].

## Sources
[S1] Volume Rendering Data with Uncertainty Information, https://doi.org/10.2312/vissym/vissym01/243-252, fetched 2026-10-26
