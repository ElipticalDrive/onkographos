# Soft Shadows via Area Lights

Also called: Area Light Shadow Sampling, Area Light Shadows, Partial Occlusion, Shadow Occlusion

## Overview
This method models shadows cast by light sources with spatial extent, allowing points in space to be partially occluded rather than fully binary [S2, unofficial]. It replaces a single boolean shadow test with area sampling to produce natural soft shadows [S1, unofficial].

## How it works
**Inputs and Outputs:**
*   **Input:** A shading point $\mathbf{p}$, an area light definition, and the volume extinction field $\sigma_t(\mathbf{x})$ [G].
*   **Output:** The transmittance $T$ or received radiance from the light to $\mathbf{p}$ [G].

**Data Structures:**
*   **Area Light:** Defined by a parametric surface or polygon, treated as a distribution of emission points for sampling [G].
*   **Volume:** Represented as a grid or distance field supporting density queries [G].

**Steps:**
1.  Sample $N$ points $\mathbf{l}_i$ uniformly across the light source area [G].
2.  For each sample, compute the direction $\mathbf{d}_i = \text{normalize}(\mathbf{l}_i - \mathbf{p})$ [G].
3.  Cast a shadow ray from $\mathbf{p}$ along $\mathbf{d}_i$ and integrate $\sigma_t$ to compute transmittance $T_i = \exp\left(-\int_{\mathbf{p}}^{\mathbf{l}_i} \sigma_t(\mathbf{x}) \, d\mathbf{x}\right)$ [G].
4.  Average the transmittances to get the final illumination factor $T = \frac{1}{N} \sum_{i=1}^N T_i$ [G].

**Parameters:**
*   **Number of Samples ($N$):** Controls soft shadow quality and noise [G].

**Edge Cases and Pitfalls:**
*   **Aliasing:** Insufficient $N$ causes noise; stratified or jittered sampling reduces aliasing [G].
*   **Performance:** Combining this with other global illumination sampling techniques causes exponential ray count growth [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def compute_area_light_shadow(p, light_origin, light_u, light_v, volume, num_samples, step_size, max_dist):
    """
    Computes soft shadow for point p from a rectangular area light using num_samples.
    light_u and light_v are orthogonal basis vectors defining the light's plane and scale.
    """
    total_transmittance = 0.0
    
    for _ in range(num_samples):
        # Sample a point on the light area (uniform over unit disk, scaled and transformed) [G]
        theta = random.uniform(0, 2 * math.pi)
        r = math.sqrt(random.uniform(0, 1))
        u = r * math.cos(theta)
        v = r * math.sin(theta)
        light_sample = light_origin + u * light_u + v * light_v
        
        dist = math.dist(light_sample, p)
        if dist < 1e-6:
            total_transmittance += 1.0
            continue
            
        direction = (light_sample - p) / dist
        
        # Ray march to compute transmittance [G]
        optical_depth = 0.0
        t = 0.0
        while t < max_dist:
            pos = p + t * direction
            density = volume.query(pos)
            optical_depth += density * step_size
            t += step_size
            if optical_depth > 10.0:
                break
                
        total_transmittance += math.exp(-optical_depth)
        
    return total_transmittance / num_samples
```

## Subtopics

### [Soft Shadows via Ray Tracing](5136-soft-shadows-via-ray-tracing.md)
This method generates soft shadows from area light sources by tracing coherent packets of secondary rays from primary ray hit points to multiple samples on the light source. It differs from hard shadow casting by producing smooth penumbra transitions.

### [Point Light Shadow Shader](13086-point-light-shadow-shader.md)
A shader function that applies shadow rays from surface points to a point light, handling plane intersections and soft shadows via Gaussian filtering.

## Operating characteristics
*   **Time Complexity:** Linear with respect to the number of samples $N$ and the number of ray-march steps $S$, yielding $O(N \cdot S)$ [G].
*   **Memory Complexity:** Constant $O(1)$ beyond the volume storage itself [G].
*   **Strengths:** Produces physically plausible soft shadows with smooth penumbrae [G].
*   **Limitations:** Computationally expensive due to multiple shadow rays per shading point [G].
*   **When to use:** When realistic soft shadows are required and the performance budget allows multiple shadow rays per pixel [G].
*   **When not to use:** When real-time performance is critical and hard shadows or filtered approximations suffice [G].

## Background
Soft shadows from spatially extended lights contrast with the sharp shadows of point sources [S2, unofficial]. Raster engines typically use distance-based low-pass filtering on shadow maps [S2, unofficial]. Raymarching renderers approximate soft shadows directly using the distance field or volume density by sampling the light area instead of performing a single boolean occlusion test [S1, unofficial][S2, unofficial].

## Sources
[S1] Interactive volume ray tracing, https://doi.org/10.22028/d291-25931, fetched 2026-10-26 (unofficial)
[S2] (PDF) Raymarching Distance Fields with CUDA - ResearchGate, https://www.researchgate.net/publication/356081826_Raymarching_Distance_Fields_with_CUDA, fetched 2026-10-27 (unofficial)
