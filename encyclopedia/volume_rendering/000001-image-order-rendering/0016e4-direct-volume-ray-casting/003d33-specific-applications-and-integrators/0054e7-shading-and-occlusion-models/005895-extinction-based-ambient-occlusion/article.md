# Extinction-based Ambient Occlusion

Also called: AO via extinction summation, Local AO

## Overview
Extinction-based Ambient Occlusion (AO) approximates the attenuation of diffusely reflected ambient light through local volume occlusion by summing extinction coefficients rather than tracing shadow rays [S1, unofficial]. It differs from standard DVR by replacing the constant ambient term with a spatially varying occlusion factor derived from a local neighborhood integral, and from full global illumination by ignoring multi-bounce scattering and relying on a precomputed aggregate structure for speed [S1, unofficial].

## How it works
**Inputs and Outputs:**
*   **Input:** Volume dataset with extinction coefficients $\tau(t)$ and color $C_{RGB}(t)$; constant ambient light intensity $I_A$; local neighborhood definition $N(s)$ (typically a sphere or box centered at sample point $s$) [S1, unofficial].
*   **Output:** Occluded ambient intensity $I_{AO}(s)$ and final reflected light $E_i$ for each sample point [S1, unofficial].

**Data Structures:**
*   **3D Summed Area Table (SAT):** A precomputed 3D array storing the cumulative sum of extinction coefficients, enabling $O(1)$ retrieval of the sum of $\tau$ over any axis-aligned bounding box [S1, unofficial]. The SAT is constructed by accumulating $\tau$ values across the volume dimensions [G].

**Numbered Steps:**
1.  **Precompute SAT:** Construct a 3D Summed Area Table from the volume's extinction coefficient field $\tau$ [S1, unofficial].
2.  **Define Neighborhood:** For a sample point $s$, define the local neighborhood $N(s)$, approximated by an aggregate query volume $\Omega_{A,L}$ (e.g., a sphere or box) [S1, unofficial].
3.  **Aggregate Extinction:** Query the SAT to compute the sum of extinction coefficients $\sum_{\Omega_{A,L}} \Delta^{\tau_j}$ over the neighborhood $\Omega_{A,L}$ [S1, unofficial].
4.  **Compute Occlusion Factor:** Calculate the local ambient occlusion intensity $I_{AO}(s)$ using the exponential attenuation model [S1, unofficial]. The source approximates the integral $\int_{t \in \mathbb{N}(s)} \frac{\tau(t)}{|s-t|^2} dt$ by applying a constant weighting factor $w_{A,L} = r^{-2}$ (the inverse square of the aggregate query radius) to the aggregated sum [S1, unofficial].
5.  **Compute Reflected Light:** Calculate the final reflected light $E_i$ for the voxel by combining the occlusion factor with ambient intensity and voxel color [S1, unofficial].

**Formulas:**
*   **Local AO Intensity:** $I_{AO}(s) \approx I_A \cdot e^{-\int_{t \in \mathbb{N}(s)} \frac{\tau(t)}{|s-t|^2} dt}$, where $I_A$ is the constant ambient light intensity incident over the neighborhood boundary, $\tau(t)$ is the extinction coefficient at position $t$, and $|s-t|$ is the distance from sample $s$ to $t$ [S1, unofficial].
*   **Reflected Light:** $E_i = I_{A,L} \cdot e^{-w_{A,L} \sum_{\Omega_{A,L}} \Delta^{\tau_j} \cdot k} \cdot C_{RGB}$, where $I_{A,L}$ is the ambient or light intensity, $C_{RGB}$ is the voxel color, and $k$ is a normal/gradient dependent local illumination model factor [S1, unofficial].
*   **Weighting Function:** $w_{A,L} = r^{-2}$, where $r$ is the radius of the aggregate query $\Omega_{A,L}$ [S1, unofficial].

**Parameters:**
*   **Neighborhood Size ($r$):** The radius of the aggregate query $\Omega_{A,L}$ [S1, unofficial].
*   **Ambient Intensity ($I_A$):** Proportional to the sum of all lights [S1, unofficial].
*   **Illumination Factor ($k$):** Normal/gradient dependent [S1, unofficial].

**Edge Cases and Pitfalls:**
*   **Precision:** The exponential function can underflow if the extinction sum is large, resulting in black pixels [G]. Clamp the exponent or use log-space arithmetic if necessary [G].
*   **Boundary Conditions:** The SAT query must handle cases where the neighborhood extends beyond the volume bounds [G]. Clamp the query coordinates to the volume dimensions [G].
*   **Approximation Error:** The use of a constant weight $r^{-2}$ for the entire neighborhood introduces error, especially for large neighborhoods or non-spherical shapes, though the source notes virtually no difference in image quality compared to individually sampled neighborhoods [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def compute_extinction_ao(volume, sat, s, r, I_A, k):
    """
    Compute extinction-based ambient occlusion for sample point s.
    
    Args:
        volume: 3D array of extinction coefficients tau and color C_RGB.
        sat: 3D Summed Area Table of tau.
        s: Sample point (x, y, z).
        r: Radius of the aggregate query neighborhood.
        I_A: Ambient light intensity.
        k: Illumination factor.
        
    Returns:
        E_i: Reflected light intensity.
    """
    # Define bounding box for aggregate query Omega_A,L [S1, unofficial]
    W, H, D = volume.shape
    x_min, x_max = max(0, s[0] - r), min(W - 1, s[0] + r)
    y_min, y_max = max(0, s[1] - r), min(H - 1, s[1] + r)
    z_min, z_max = max(0, s[2] - r), min(D - 1, s[2] + r)
    
    # Query SAT for sum of tau in the box [G]
    sum_tau = sat[x_max, y_max, z_max]
    if x_min > 0: sum_tau -= sat[x_min - 1, y_max, z_max]
    if y_min > 0: sum_tau -= sat[x_max, y_min - 1, z_max]
    if z_min > 0: sum_tau -= sat[x_max, y_max, z_min - 1]
    if x_min > 0 and y_min > 0: sum_tau += sat[x_min - 1, y_min - 1, z_max]
    if x_min > 0 and z_min > 0: sum_tau += sat[x_min - 1, y_max, z_min - 1]
    if y_min > 0 and z_min > 0: sum_tau += sat[x_max, y_min - 1, z_min - 1]
    if x_min > 0 and y_min > 0 and z_min > 0: sum_tau -= sat[x_min - 1, y_min - 1, z_min - 1]
    
    # Approximate integral using constant weight w_A,L = r^-2 [S1, unofficial]
    w_A_L = 1.0 / (r * r) if r > 0 else 0.0
    exponent = w_A_L * sum_tau * k
    
    # Compute reflected light [S1, unofficial]
    I_A_L = I_A
    C_RGB = volume[s[0], s[1], s[2]]
    return I_A_L * math.exp(-exponent) * C_RGB
```

### Subtopics
*   **Cinematic Rendering:** Focuses on high-fidelity global illumination and soft shadows using path tracing, which is more expensive than extinction-based AO [G]. Choose when offline quality is prioritized over speed [G]. [Cinematic Rendering](9473-cinematic-rendering.md).
*   **Directional Occlusion Shading:** Integrates in-scattered radiance approximations using cone-shaped phase functions during slice traversal [G]. Choose when directional shadow approximation is needed [G]. [Directional Occlusion Shading](10970-directional-occlusion-shading.md).
*   **Directional Filtering for Occlusion Reduction:** Filters directional occlusion to reduce harsh artifacts [G]. Choose when smoothing occlusion shadows is required [G]. [Directional Filtering for Occlusion Reduction](14417-directional-filtering-for-occlusion-reduction.md).
*   **ISMOS:** Implements a specific occlusion shading model for volume rendering [G]. Choose when its specific shading formulation matches the scene requirements [G]. [ISMOS](15205-ismos.md).
*   **PRT-based Volume Rendering Approximation:** Uses precomputed radiance transfer to solve the multi-dimensional rendering equation for complex light transport [G]. Choose when global illumination effects are critical [G]. [PRT-based Volume Rendering Approximation](19776-prt-based-volume-rendering-approximation.md).

## Operating characteristics
*   **Time Complexity:** $O(1)$ per sample point for the AO calculation after $O(N)$ precomputation of the SAT, where $N$ is the number of voxels [G]. Aggregate sampling is over 45 times faster than individually sampled neighborhoods (0.22s vs 10s) [S1, unofficial].
*   **Memory Complexity:** $O(N)$ for the SAT, where $N$ is the number of voxels [G].
*   **Measured Performance:** On the tested hardware and resolution, aggregate sampling took 0.22s compared to 10s for individual sampling, with virtually no difference in image quality [S1, unofficial].
*   **Strengths:** Fast approximation of local occlusion; suitable for interactive volume rendering; simple to implement with SAT [S1, unofficial].
*   **Limitations:** Approximation error due to constant weight assumption; does not account for multi-bounce scattering or complex light transport; quality depends on neighborhood size and shape approximation [S1, unofficial].
*   **When to use:** When interactive performance is required and local occlusion effects are desired without the cost of full global illumination [S1, unofficial].
*   **When not to use:** When physical accuracy is required, or when global illumination effects like color bleeding (beyond local approximation) are critical [S1, unofficial].

## Background
Extinction-based Ambient Occlusion was introduced as a fast approximation for local illumination in volume rendering, avoiding the cost of shadow ray tracing [S1, unofficial]. It builds on the concept of ambient occlusion in surface rendering but adapts it to volumes by using extinction coefficients as a proxy for opacity [S1, unofficial]. The method was developed to provide a useful approximation of the effect of occlusion on diffusely reflected ambient light, which is otherwise computationally expensive to simulate with full global illumination models [S1, unofficial].

## Sources
[S1] PDF Extinction-based Shading and Illumination in GPU Volume Ray-Casting - UZH, https://www.ifi.uzh.ch/dam/jcr:ffffffff-9e7f-2af5-ffff-ffffcf9259bb/FastShadows.pdf, fetched 2026-10-30 (unofficial)
