# Soft Shadows via Ray Tracing

Also called: Packet-based Soft Shadow Ray Tracing

## Overview
This method generates soft shadows from area light sources by tracing coherent packets of secondary rays from primary ray hit points to multiple samples on the light source [S1, S2]. It differs from hard shadow casting by producing smooth penumbra transitions that provide visual cues about relative object positioning and distance [S1, S2]. Unlike rasterization-based impostor approaches, this technique leverages the underlying ray tracing basis to easily integrate global illumination effects [S1].

## How it works
**Inputs and Outputs:**
*   **Input:** Primary ray hit point $P$, area light source geometry (defined by samples or spherical approximation), and a user-controlled number of shadow rays $N$ [S1, S2].
*   **Output:** Shadow factor $S$ (occlusion value) for the hit point, used to modulate incoming light [S1, S2].

**Data Structures:**
*   **Ray Packet:** A collection of $N$ rays sharing a common origin $P$ but having different directions $\vec{d}_i$ targeting samples on the light source [S1].
*   **Light Samples:** Multiple points distributed over the area light source, with the count controlled interactively by the user [S1]. For spherical lights, samples are drawn randomly [S2].

**Steps:**
1.  **Generate Shadow Ray Packet:** For each primary ray hit point $P$, generate $N$ shadow rays [S1]. Each ray $i$ originates at $P$ and targets a sample point $L_i$ on the area light source [S1].
2.  **Traverse Rays:** Traverse the shadow ray packet through the scene geometry [S1]. Since all rays in the packet share the common origin $P$, they can be traversed in a manner identical to primary ray packets, allowing for coherent traversal optimizations [S1].
3.  **Evaluate Occlusion:** For each shadow ray, determine if it intersects any occluder between $P$ and the light sample $L_i$ [G].
    *   If an intersection occurs before $L_i$, the ray is occluded [G].
    *   If no intersection occurs, the ray reaches the light [G].
4.  **Integrate (Monte Carlo):** Compute the shadow factor $S$ as the ratio of unoccluded rays to total rays:
    $$ S = \frac{1}{N} \sum_{i=1}^{N} \text{visible}(L_i) $$
    Where $\text{visible}(L_i)$ is 1 if ray $i$ is unoccluded, and 0 otherwise [S2]. When sampling a spherical light source, samples should be proportional to the cosine term from the rendering equation to avoid noise where the light is partially below the horizon [S2].
5.  **Apply Shadow Factor:** Modulate the incoming light contribution at $P$ by $S$ [S1, S2].

**Parameters:**
*   **Number of Shadow Rays ($N$):** Controls the trade-off between performance and quality [S1]. Typical values vary by context; 16 rays are used for SH Glyphs [S2]. The user can control this interactively [S1].
*   **Light Source Size:** The spatial extent of the light source, which determines the penumbra width [G]. This is also controllable by the user [S1].

**Edge Cases and Pitfalls:**
*   **Horizon Noise:** When the light source is partially below the horizon relative to the hit point, standard uniform sampling can introduce noise [G]. Sampling proportional to the cosine term mitigates this [S2].
*   **Degenerate Input:** If $N=0$, the shadow factor is undefined [G]. If the light source has zero area, the method degrades to hard shadows [G].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def compute_shadow_factor(hit_point, light_samples, scene):
    unoccluded_count = 0
    for sample in light_samples:
        direction = normalize(sample - hit_point)
        ray = Ray(origin=hit_point, direction=direction)
        intersection = scene.intersect(ray) # [G]
        if intersection is None or intersection.distance > length(sample - hit_point):
            unoccluded_count += 1
    return unoccluded_count / len(light_samples)
```

## Subtopics

### [Soft Shadows via Ray Packets](5179-soft-shadows-via-ray-packets.md)
Soft Shadows via Ray Packets generates soft shadows from area light sources by creating packets of coherent shadow rays. This method leverages the ray tracing basis of the underlying system to support global illumination effects that are difficult to implement in rasterization-based pipelines. It differs from hard shadow casting by tracing secondary ray packets from primary ray hit points to multiple samples on an area light source, producing smooth transitions between shadowed and unshadowed regions that provide visual cues about relative object positioning.

### Soft Shadow Rendering for SH Glyphs
Rendering soft shadows for spherical harmonic glyphs to convey spatial relationships and distance of shadow casters, avoiding the distracting hard shadows of single deterministic rays [S2]. It renders soft shadows using Monte Carlo integration with 16 random shadow rays towards a spherical light source [S2]. It samples the spherical light proportional to the cosine term from the rendering equation to avoid noise where the light is partially below the horizon [S2].

## Operating characteristics
*   **Time Complexity:** $O(N \cdot T)$, where $N$ is the number of shadow rays per hit point and $T$ is the cost of traversing the scene for one ray [G]. Since rays are coherent, traversal can be optimized, but the linear dependence on $N$ remains [S1].
*   **Memory Complexity:** Not given in the sources.
*   **Performance:** The number of shadow rays and light source size can be controlled interactively, enabling performance-for-quality trade-offs [S1].
*   **Strengths:** Easily integrated into ray tracing pipelines; provides visual cues about spatial relationships and distance via penumbra size [S1, S2].
*   **Limitations:** Requires ray tracing infrastructure; performance scales linearly with the number of shadow rays [S1].
*   **When to Use:** When soft shadows are needed for area lights and the underlying system supports ray tracing, particularly for conveying spatial relationships in scientific visualization or complex scenes [S1, S2].
*   **When Not to Use:** When hard shadows are sufficient, or when performance is critical and $N$ must be very low, leading to noisy results [S2].

## Background
The method originates from coherent grid traversal approaches for visualizing particle data, where shadow rays are generated as packets sharing a common origin to leverage coherent traversal [S1]. It has been applied to rendering spherical harmonic glyphs to improve the visualization of spatial relationships and distance of shadow casters, avoiding the distracting hard shadows of single deterministic rays [S2].

## Sources
[S1] A Coherent Grid Traversal Approach to Visualizing Particle ..., https://www.sci.utah.edu/~thiago/papers/pcgt_revised.pdf, fetched 2026-10-25
[S2] Ray Tracing Spherical Harmonics Glyphs, https://doi.org/10.2312/vmv.20231223, fetched 2026-11-02
