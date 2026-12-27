# Particle-Based Fused Rendering

Also called: Brightness Equation Integration, Fused PBVR, Semi-transparent PBVR for multiple irregular volumes

## Overview
Particle-Based Fused Rendering is a volume rendering technique that integrally handles multiple irregular volumes (e.g., from coupled CFD/CSM simulations) without visibility sorting [S1, book]. It solves the artifact problem where cell boundaries become visible when the footprints of different volumes intersect, a limitation of standard Object-space PBVR (O-PBVR) [S1, book]. Unlike O-PBVR, which generates opaque particles and causes visible particle boundaries, this method uses an image-space approach (similar to I-PBVR) to handle semi-transparent rendering and multiple intersecting volumes by modeling data as a stochastic distribution of particles [S1, book].

## How it works
**Inputs and Outputs**
*   **Inputs:** Multiple irregular volume datasets (e.g., tetrahedral grids); a user-specified transfer function mapping scalar values $S(x,y,z)$ to opacity $\alpha$; particle radius $r$; viewing ray parameters [S1, book].
*   **Outputs:** A rendered image with brightness values $B_0$ at the viewpoint [S1, book].

**Data Structures**
*   **Volume Data:** Irregular cells (e.g., tetrahedra) [S1, book].
*   **Transfer Function:** A mapping $\alpha = \alpha(S(x, y, z))$ [S1, book].
*   **Particle Model:** Defined by density $\rho(t)$ and radius $r$ [S1, book].

**Mathematical Foundation**
The method models volume data as a distribution of particles with density $\rho(t)$ and radius $r$ [S1, book]. The brightness $B$ is calculated by integrating emitted light $c(t)$ attenuated by optical thickness along a viewing ray [S1, book].

1.  **Probability Model:** The number of particles in a section follows a Poisson distribution with average optical thickness $\tau$ [S1, book].
    *   Probability of $k$ particles: $P(N = k) = \frac{\tau^k e^{-\tau}}{k!}$ [S1, book].
    *   Transparency (probability of zero particles): $t = P(N = 0) = e^{-\tau}$ [S1, book].
    *   Opacity: $\alpha = 1 - t = 1 - e^{-\tau}$ [S1, book].

2.  **Brightness Equation:** The differential brightness equation is derived from the particle emission model [S1, book]:
    $$ \frac{dB(t)}{dt} = (-B(t) + c(t)) \times \pi r^2 \rho(t) $$
    where $B(t)$ is radiant intensity, $c(t)$ is light emission amount per unit area, $r$ is particle radius, and $\rho(t)$ is particle density [S1, book].

3.  **Integration:** The total brightness $B_0$ at the viewpoint is the integral from the nearest intersection $t_n$ to the farthest $t_0$:
    $$ B_0 = \int_{t_n}^{t_0} c(t) \times \pi r^2 \rho(t) \times \exp\left(-\int_t^{t_0} \pi r^2 \rho(\lambda) d\lambda\right) dt $$
    [S1, book].

**Algorithm Steps**
1.  **Define Opacity from Transfer Function:** For each cell, determine the opacity $\alpha_k$ for the $k$-th integral interval based on the scalar value $S$ via the transfer function $\alpha = \alpha(S(x, y, z))$ [S1, book].
2.  **Calculate Particle Density:** Derive the particle density $\rho_k$ for the interval using the predetermined interval length $\Delta t$ and particle radius $r$:
    $$ \rho_k = \frac{\log(1 - \alpha_k)}{\pi r^2 \Delta t} $$
    [S1, book].
3.  **Handle Variable Interval Lengths:** If the actual integration interval length $\Delta t'$ differs from the predetermined $\Delta t$ used in the transfer function, correct the opacity $\alpha_k$ to $\alpha'_k$ to maintain visual consistency:
    $$ \alpha'_k = 1 - (1 - \alpha_k)^{\frac{\Delta t'}{\Delta t}} $$
    [S1, book].
4.  **Calculate Brightness Contribution:** For each interval $k$, calculate the brightness contribution $B_k$:
    $$ B_k = c_k \alpha'_k \prod_{j=1}^{k-1} (1 - \alpha'_j) $$
    where $c_k$ is the constant light emission amount in that interval [S1, book].
5.  **Sum Contributions:** The total brightness is the sum of contributions from all intervals:
    $$ B = \sum_{k=1}^n \left[ c_k \times \alpha'_k \prod_{j=1}^{k-1} (1 - \alpha'_j) \right] $$
    [S1, book].

**Parameter Adjustment**
To change opacity from $\alpha_k$ to $\alpha'_k$ while keeping density constant (avoiding expensive particle regeneration), update the particle radius $r'$:
$$ r' = r \sqrt{\frac{\log(1 - \alpha_k)}{\log(1 - \alpha'_k)}} $$
[S1, book].

**Pseudocode**
```python
def particle_based_fused_rendering(ray_origin, ray_direction, step_size, volumes, transfer_function, particle_radius, ref_step_size=1.0):
    """
    Renders multiple irregular volumes using Particle-Based Fused Rendering.
    Implements the brightness equation integration with opacity correction.
    """
    # 1. Collect intersection intervals from all volumes
    intervals = []
    for vol in volumes:
        t_n, t_0 = vol.get_intersection(ray_origin, ray_direction)
        if t_n is not None and t_0 is not None:
            intervals.append((t_n, t_0))
    if not intervals:
        return [0.0, 0.0, 0.0, 0.0]
        
    # 2. Merge overlapping intervals into a single fused timeline
    intervals.sort(key=lambda x: x[0])
    merged = [intervals[0]]
    for t_start, t_end in intervals[1:]:
        if t_start <= merged[-1][1]:
            merged[-1] = (merged[-1][0], max(merged[-1][1], t_end))
        else:
            merged.append((t_start, t_end))
            
    total_brightness = [0.0, 0.0, 0.0]
    transmittance = 1.0
    
    for t_start, t_end in merged:
        t = t_start
        while t < t_end:
            pos = ray_origin + ray_direction * t
            
            # Find active volume at current position
            active_vol = None
            for vol in volumes:
                if vol.contains_point(pos):
                    active_vol = vol
                    break
            if active_vol is None:
                t += step_size
                continue
                
            scalar_val = active_vol.get_scalar(pos)
            emission = active_vol.get_emission(pos)
            
            # Compute raw opacity from transfer function
            alpha_raw = transfer_function(scalar_val)
            
            # Correct opacity for integration step size (Eq. 11)
            alpha_corrected = 1.0 - (1.0 - alpha_raw) ** (step_size / ref_step_size)
            
            # Brightness contribution: B_k = c_k * alpha_k * product(1 - alpha_j)
            contribution = emission * alpha_corrected * transmittance
            total_brightness[0] += contribution[0]
            total_brightness[1] += contribution[1]
            total_brightness[2] += contribution[2]
            
            # Update transmittance (product of (1 - alpha_j))
            transmittance *= (1.0 - alpha_corrected)
            
            # Early exit if fully occluded
            if transmittance < 1e-6:
                break
                
            t += step_size
            
    # Add background transmittance
    total_brightness.append(1.0 - transmittance)
    return total_brightness
```

## Subtopics

### [I-PBVR (Implicit Particle-Based Volume Rendering)](24054-i-pbvr-implicit-particle-based-volume-rendering.md)
I-PBVR is a stochastic volume rendering method for multiple irregular volume data (e.g., tetrahedral grids) that projects cells as triangles and rasterizes them with opacity-controlled probability, avoiding visibility sorting artifacts. It differs from O-PBVR by generating particles in image space via projected tetrahedra rather than in volume space, with the particle radius implicitly defined by the pixel scale.

### [O-PBVR](24055-o-pbvr.md)
O-PBVR is a particle-based volume rendering technique that generates particles consistent with a density function derived from a transfer function, projects them onto the image plane using a Z-buffer for occlusion, and achieves semi-transparent appearance through an ensemble average. It sets itself apart from its sibling [I-PBVR](24054-i-pbvr-implicit-particle-based-volume-rendering.md) by explicitly modeling particle density and size based on opacity, whereas I-PBVR decomposes cells into tetrahedra and triangles. It solves the artifact problem of visible cell boundaries in [Particle-Based Fused Rendering](24049-particle-based-fused-rendering.md) by treating volume data as a stochastic distribution of opaque particles.

## Operating characteristics
*   **Time Complexity:** Not given in the sources. [S1, book]
*   **Memory Complexity:** Not given in the sources. [S1, book]
*   **Measured Performance:** Not given in the sources. [S1, book]
*   **Strengths:** Integrally handles multiple irregular volumes without visibility sorting; solves cell boundary artifacts when footprints intersect; allows opacity changes without particle regeneration by adjusting radius. [S1, book]
*   **Limitations:** Requires stochastic modeling; relies on Poisson distribution assumption. [S1, book]
*   **When to use:** When rendering multiple irregular volumes (e.g., coupled CFD/CSM) where cell boundaries should not be visible. [S1, book]

## Background
The method originates from the work of Koji Koyamada and Naohisa Sakamoto [S1, book]. It builds on the particle emission model proposed by Sabella in 1988, which treats particles as radiators rather than just reflectors [S1, book]. The assumption that particle numbers follow a Poisson distribution was introduced by Blinn in the context of Saturn's ring modeling, leading to the definition of opacity in volume rendering [S1, book].

## Sources
[S1] Particle-Based Fused Rendering, https://doi.org/10.5772/intechopen.81191, fetched 2026-10-26 (book)
