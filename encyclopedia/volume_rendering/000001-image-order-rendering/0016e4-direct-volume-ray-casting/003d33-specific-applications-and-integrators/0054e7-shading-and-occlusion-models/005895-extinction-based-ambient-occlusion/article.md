# Extinction-based Ambient Occlusion

Also called: AO via extinction summation, Local AO

## Overview
Extinction-based Ambient Occlusion approximates the attenuation of diffusely reflected ambient light through occlusion in a local neighborhood by summing extinction coefficients, avoiding the cost of shadow ray tracing [S1, unofficial]. It sets itself apart from siblings like Cinematic Rendering [9473-cinematic-rendering.md] and PRT-based Volume Rendering Approximation [19776-prt-based-volume-rendering-approximation.md] by using a deterministic, local aggregate query on a Summed Area Table rather than stochastic path tracing or precomputed radiance transfer, offering a significant speedup with negligible quality loss [S1, unofficial].

## How it works
**Inputs and Outputs:**
*   **Input:** A 3D volume dataset with extinction coefficients $\tau(t)$ and colors $C_{RGB}$; a local neighborhood definition $N(s)$ around sample point $s$; constant ambient light intensity $I_A$ [S1, unofficial].
*   **Output:** The local ambient occlusion intensity $I_{AO}(s)$ and the final reflected light $E_i$ for the sample [S1, unofficial].

**Data Structures:**
*   **3D Summed Area Table (SAT):** A precomputed 3D array where each entry stores the cumulative sum of extinction coefficients $\tau$ over a rectangular region, enabling $O(1)$ retrieval of the sum over any axis-aligned box [S1, unofficial].

**Steps:**
1.  **Precompute SAT:** Construct a 3D SAT from the volume's extinction coefficient field $\tau$ [S1, unofficial]. For a standard SAT, $SAT(x,y,z) = \sum_{i=0}^{x}\sum_{j=0}^{y}\sum_{k=0}^{z} \tau(i,j,k)$ [G].
2.  **Define Neighborhood:** For each sample point $s$ during ray casting, define the local neighborhood $N(s)$ (e.g., a sphere of radius $R$) [S1, unofficial].
3.  **Aggregate Extinction:** Query the SAT to compute the sum of extinction coefficients $\sum_{\Omega_{A,L}} \Delta^{\tau_j}$ over the neighborhood volume $\Omega_A = N(s)$ [S1, unofficial].
4.  **Compute AO Intensity:** Calculate the local ambient occlusion intensity using the exponential attenuation model: $I_{AO}(s) \approx I_A \cdot e^{-\int_{t \in N(s)} \frac{\tau(t)}{|s-t|^2} dt}$ [S1, unofficial]. In discrete form using the SAT sum $S$ and weight factor $w_{A,L}$: $I_{AO}(s) \approx I_A \cdot e^{-w_{A,L} \cdot S}$ [S1, unofficial].
5.  **Compute Reflected Light:** Combine $I_{AO}(s)$ with the voxel color $C_{RGB}$ and a local illumination factor $k$ (e.g., gradient-based shading): $E_i = I_{A,L} \cdot e^{-w_{A,L} \sum_{\Omega_{A,L}} \Delta^{\tau_j} \cdot k} \cdot C_{RGB}$ [S1, unofficial]. Here, $w_{A,L}$ is the weight factor, defined as the inverse square of the radius for AO [S1, unofficial].

**Parameters:**
*   **Neighborhood Radius:** Determines the size of $N(s)$ [S1, unofficial].
*   **Weight Factor $w_{A,L}$:** For AO, typically $r^{-2}$ where $r$ is the distance [S1, unofficial].

**Edge Cases and Pitfalls:**
*   **Boundary Conditions:** SAT queries near volume boundaries must handle out-of-bounds accesses by clamping or padding [G].
*   **Approximation Error:** Approximating a spherical neighborhood with a box introduces error in the integral, though the sources note "virtually no difference in image quality" compared to individual sampling [S1, unofficial].
*   **Precision:** Summing large numbers of small extinction coefficients may suffer from floating-point precision issues; use high-precision accumulation if necessary [G].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def compute_extinction_ao(s, volume, sat, neighborhood_radius):
    """Compute extinction-based ambient occlusion for sample point s."""
    # Define AABB for the neighborhood sphere centered at s
    min_x = max(0, s.x - neighborhood_radius)
    max_x = min(volume.width - 1, s.x + neighborhood_radius)
    min_y = max(0, s.y - neighborhood_radius)
    max_y = min(volume.height - 1, s.y + neighborhood_radius)
    min_z = max(0, s.z - neighborhood_radius)
    max_z = min(volume.depth - 1, s.z + neighborhood_radius)
    
    # Standard 3D SAT query for box (min_x, min_y, min_z) to (max_x, max_y, max_z)
    def sat_query(x1, y1, z1, x2, y2, z2):
        return (sat[x2][y2][z2] - sat[x1-1][y2][z2] - sat[x2][y1-1][z2] - sat[x2][y2][z1-1]
                + sat[x1-1][y1-1][z2] + sat[x1-1][y2][z1-1] + sat[x2][y1-1][z1-1]
                - sat[x1-1][y1-1][z1-1])
                
    aggregated_extinction = sat_query(min_x, min_y, min_z, max_x, max_y, max_z)
    
    # Weight factor w_A is inverse square of radius
    w_A = (1.0 / neighborhood_radius) ** 2
    
    # Compute AO intensity
    I_A = 1.0  # Constant ambient light intensity
    I_AO = I_A * math.exp(-w_A * aggregated_extinction)
    
    return I_AO
```

## Subtopics
*   **Cinematic Rendering [9473-cinematic-rendering.md]:** Uses full global illumination and path tracing for physically accurate lighting, including soft shadows and color bleeding [G]. Choose when photorealism is critical and performance is less constrained [G].
*   **Directional Occlusion Shading [10970-directional-occlusion-shading.md]:** Approximates occlusion by considering the directionality of light sources, often using precomputed kernels [G]. Choose when directional effects are more important than local ambient occlusion [G].
*   **Directional Filtering for Occlusion Reduction [14417-directional-filtering-for-occlusion-reduction.md]:** Applies filtering to reduce the "noisy" or "dark" appearance of AO in translucent volumes [G]. Choose when AO results are too dark or artifact-prone [G].
*   **ISMOS [15205-ismos.md]:** A method for interactive shading and occlusion using multi-scale structures [G]. Choose for large datasets requiring multi-scale analysis [G].
*   **PRT-based Volume Rendering Approximation [19776-prt-based-volume-rendering-approximation.md]:** Uses Precomputed Radiance Transfer to approximate global illumination [G]. Choose for static scenes where precomputation is feasible [G].

## Operating characteristics
*   **Time Complexity:** $O(1)$ per sample for the SAT query after $O(N)$ precomputation of the SAT, where $N$ is the number of voxels [G].
*   **Memory Complexity:** $O(N)$ for the SAT, requiring additional memory proportional to the volume size [G].
*   **Measured Performance:** Aggregate sampling is over 45 times faster than individually sampled neighborhoods (0.22s vs 10s) with virtually no difference in image quality [S1, unofficial].
*   **Strengths:** Extremely fast; suitable for interactive volume rendering; simple to implement with GPU SATs [S1, unofficial].
*   **Limitations:** Approximate; does not account for global illumination or complex light transport; quality depends on neighborhood size and SAT resolution [S1, unofficial].
*   **When to Use:** Interactive visualization of large volumes where performance is critical and approximate AO is sufficient [G].
*   **When Not to Use:** When physically accurate global illumination or color bleeding is required [G].

## Background
Extinction-based AO was introduced as a fast approximation for ambient occlusion in volume rendering, avoiding the cost of shadow ray tracing [S1, unofficial]. It builds on the concept of ambient occlusion as an approximation of diffusely reflected ambient light [S1, unofficial]. The method leverages Summed Area Tables (SATs) for efficient aggregation, a technique common in image processing [S1, unofficial].

## Sources
[S1] PDF Extinction-based Shading and Illumination in GPU Volume Ray-Casting - UZH, https://www.ifi.uzh.ch/dam/jcr:ffffffff-9e7f-2af5-ffff-ffffcf9259bb/FastShadows.pdf, fetched 2026-10-30 (unofficial)
