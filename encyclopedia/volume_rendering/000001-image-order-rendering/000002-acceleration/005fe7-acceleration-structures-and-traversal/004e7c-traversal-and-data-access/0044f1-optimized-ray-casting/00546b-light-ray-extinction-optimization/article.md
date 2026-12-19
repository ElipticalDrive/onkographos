# Light Ray Extinction Optimization
## Overview
Light Ray Extinction Optimization accelerates direct illumination computation in Monte Carlo volume rendering by estimating extinction values between a scatter vertex $y$ and a point on the light source [S1]. While [Optimized Ray Casting](11373-optimized-ray-casting.md) focuses on visibility along camera rays, this method extends the optimization to light transport paths [S1]. It differs from camera-ray optimization because stochastic scattering locations prevent data structure reuse across frames, requiring a full rebuild for each set of light rays [S1].
## How it works
**Inputs:** scattering vertex $y$, light source position, volume density field [G], and the camera-ray visibility optimization data structure [S1].
**Outputs:** optimized extinction coefficient $\mu'_*(y)$ and transmittance estimates between the scattering vertex and the light source [S1].
**Data Structures:** The method reuses the hierarchical segment data structure from camera-ray visibility optimization [S1]. This structure maintains segments representing extinction intervals and supports `insert`, `merge`, and `evaluate` operations [S1].

**Algorithm Steps:**
1. For camera rays, use delta tracking to sample tentative collisions [S1].
2. Evaluate the data structure at collision locations to compute the optimized extinction coefficient $\mu'_*(y)$ (Eq. 8) [S1].
3. Use $\mu'_*(y)$ to compute decision probabilities for the delta tracking algorithm [S1].
4. For direct illumination, for each ray from a scatter vertex $y$ to a light source point, draw a fixed number of stratified samples [S1].
5. Insert the stratified samples into the data structure where merging operations take place [S1].
6. Build the data structure from scratch for each set of light rays because scattering locations change stochastically [S1].
7. Splitting segments or discarding samples is only required for progressive updates and can be omitted for standard per-pass builds [S1].
8. During transmittance estimation with ratio tracking [NSJ14], multiple vertices are produced, each requiring an optimized extinction query [S1].
9. For multiple scattering, sample an additional ray at new scattering locations according to the phase function and account for their contributions [S1].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def build_light_ray_structure(scattering_vertex, light_source_pos, num_samples=200):
    # 1. Define ray from scattering vertex to light source
    ray_dir = normalize(light_source_pos - scattering_vertex)
    ray_len = distance(scattering_vertex, light_source_pos)
    
    # 2. Generate stratified samples along the ray [G]
    samples = [scattering_vertex + ray_dir * (i + 0.5) * ray_len / num_samples for i in range(num_samples)]
    
    # 3. Evaluate raw extinction at sample positions [G]
    segments = []
    for pos in samples:
        density = volume_density_field.sample(pos) # Standard volume texture query [G]
        segments.append((pos, density))
        
    # 4. Merge adjacent segments [G]
    if not segments:
        return []
    segments.sort(key=lambda s: s[0])
    merged = [segments[0]]
    for curr_start, curr_val in segments[1:]:
        prev_start, prev_val = merged[-1]
        if curr_start <= prev_start:
            merged[-1] = (prev_start, max(prev_val, curr_val))
        else:
            merged.append((curr_start, curr_val))
    return merged

def query_optimized_extinction(position, structure):
    # Evaluate structure to compute optimized extinction coefficient mu'_*(y) [S1]
    if not structure:
        return volume_density_field.sample(position) # Standard volume texture query [G]
    # Linear scan for segment containing position [G]
    for start, val in structure:
        if position <= start:
            return val
    return structure[-1][1]
```

**Parameters:**
*   **Number of samples:** 200 samples per light ray is recommended as a good trade-off between accuracy and speed [S1].
*   **Progressive Updates:** Splitting of segments or discarding of samples is optional and only required for progressive rendering updates [S1].

**Edge Cases and Pitfalls:**
*   **Stochastic Scattering Locations:** Because scattering vertices are determined stochastically, the data structure cannot be reused across frames and must be rebuilt from scratch for each set of light rays [S1].
*   **Long Transport Paths:** Optimizing extinction along very long transport paths (e.g., multiple scattering events far from the camera) is computationally costly and yields no visual improvement [S1].
*   **Memory Allocation:** The method requires a static allocation for light ray optimization independent of resolution (e.g., 156MB) plus per-pixel allocations for structure sizes and offsets [S1].

## Subtopics

### Sample Reduction via Visibility Observations
A method to reduce sampling operations by applying two observations: only visible samples receive illumination, and only samples visible from the light source need to be illuminated [S2, unofficial]. It determines the interval of samples for illumination computation defined by $x_l$ (where visibility becomes zero) and $x_f$ (first point hit in camera space) [S2, unofficial]. It connects $x_f$ and $x_l$ through line segments and projects them into light space to determine the minimal set of entry points for light view rays [S2, unofficial]. It casts light rays only from these optimized entry points to ensure only samples visible from the camera are illuminated [S2, unofficial].

## Operating characteristics
*   **Time Complexity:** The cost is dominated by building the data structure for each light ray [S1]. On the HEPTANE dataset with 5000 samples per pixel, render times dropped from 51.7s for the reference to 21.47s, 27.17s, 28.2s, and 37s for varying numbers of optimization samples [S1].
*   **Memory Complexity:** Requires a static allocation independent of resolution (e.g., 156MB) plus per-pixel allocations for the data structure [S1].
*   **Strengths:** Improves visualization when important regions are shadowed [S1].
*   **Limitations:** Optimizing along longer transport paths is costly with no visual improvement [S1].
*   **When to Use:** When direct illumination optimization improves visualization in shadowed regions [S1].
*   **When Not to Use:** When optimizing along longer transport paths, as it is costly with no visual improvement [S1].

## Background
Light Ray Extinction Optimization was introduced in the context of view-dependent visibility optimization for Monte Carlo volume visualization [S1]. It builds upon the idea of optimizing camera-ray visibility by extending the same hierarchical data structure techniques to light rays [S1]. The method addresses the challenge of efficiently computing transmittance in participating media, where standard delta tracking can be inefficient due to high variance in dense regions [S1]. By optimizing the extinction coefficient estimates, the method allows for more efficient sampling of light transport paths [S1].

## Sources
[S1] View‐Dependent Visibility Optimization for Monte Carlo Volume Visualization, https://doi.org/10.1111/cgf.70064, fetched 2026-11-05
[S2] Multimodal Volume Illumination, https://www.uni-ulm.de/fileadmin/website_uni_ulm/iui.inst.100/institut/Papers/viscom/2015/sunden15multimodal.pdf, fetched 2026-10-29 (unofficial)
