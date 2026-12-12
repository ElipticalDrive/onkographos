# Ray-marched Shadows

Also called: SDF Shadows, SDF Raymarching Shadows, SDF Shadow Ray Marching, Signed Distance Field Shadows

## Overview
Ray-marched shadows determine if a surface point is occluded from a light source by sphere tracing a ray from the surface point towards the light [S2, unofficial][S11, unofficial]. Unlike rasterization-based shadow maps which require separate passes and suffer from aliasing, this method computes shadows directly from the Signed Distance Field (SDF) geometry, producing hard shadows with a single additional sphere trace per light source per pixel [S2, unofficial][S13, unofficial]. It sets itself apart from [Ambient Occlusion via SDF](1631-ambient-occlusion-via-sdf.md) by targeting specific light directions rather than hemispherical ambient occlusion, and from [Soft Shadow Ray Marching](1107-soft-shadow-ray-marching.md) by returning binary occlusion results rather than continuous penumbra factors [S2, unofficial][S11, unofficial].

## How it works
**Inputs:**
*   Surface point $\mathbf{x}$ (position on the zero-isosurface of the scene SDF) [S12, unofficial].
*   Surface normal $\mathbf{n}$ (derived from $\mathbf{x}$ via gradient estimation) [G].
*   Light direction $\mathbf{r}_{Ld}$ (unit vector from $\mathbf{x}$ to the light source) [S12, unofficial].
*   Scene SDF function $f(\mathbf{p})$ returning the signed distance to the nearest surface [S12, unofficial].
*   Parameters: $\epsilon$ (intersection threshold), $t_{min}$ (initial traversal offset), $D$ (maximal ray traversal distance) [S12, unofficial].

**Outputs:**
*   Shadow factor $s \in \{0, 1\}$, where $0$ indicates the point is in shadow and $1$ indicates it is fully lit [S8, unofficial][S12, unofficial].

**Data Structures:**
*   No complex data structures required; relies on the SDF function and scalar variables for ray state [S7, unofficial].

**Steps:**
1.  **Ray Initialization:** Define the shadow ray origin as the surface point $\mathbf{x}$ and direction as $\mathbf{r}_{Ld}$. Initialize the traversal distance $t$ to $t_{min}$ [S8, unofficial][S12, unofficial].
2.  **Termination Check:** Calculate the maximum allowed traversal distance $D$. For point lights, $D$ is the distance from $\mathbf{x}$ to the light position. For directional lights, $D$ is a large arbitrary value sufficient to cover the scene [S8, unofficial][S12, unofficial]. If $t \ge D$, the ray has reached the light without obstruction; return $1$ (not in shadow) [S8, unofficial][S12, unofficial].
3.  **SDF Evaluation:** Evaluate the scene SDF at the current ray position $\mathbf{r}_S(t) = \mathbf{x} + t \mathbf{r}_{Ld}$ to obtain the distance $d = f(\mathbf{r}_S(t))$ [S8, unofficial][S12, unofficial].
4.  **Intersection Test:** If $d < \epsilon$, the ray has intersected a surface. Return $0$ (in shadow) and terminate [S8, unofficial][S12, unofficial].
5.  **Advance Ray:** Advance the traversal distance by the distance to the nearest surface: $t \leftarrow t + d$ [S8, unofficial][S12, unofficial].
6.  **Loop:** Repeat steps 2–5 until the ray terminates [S8, unofficial][S12, unofficial].

**Formulas:**
The shadow ray is defined as:
$$ \mathbf{r}_S(t) = \mathbf{x} + t \mathbf{r}_{Ld} $$
where $\mathbf{x}$ is the surface point and $\mathbf{r}_{Ld}$ is the unit vector towards the light source [S8, unofficial][S12, unofficial].

**Parameters:**
*   $\epsilon$: Intersection threshold. Typical values range from $0.001$ to $0.0001$ depending on scene scale [S8, unofficial][S11, unofficial].
*   $t_{min}$: Initial traversal distance. Must be strictly greater than $\epsilon$ (e.g., $t_{min} = 0.1$ or $t_{min} = \epsilon + \delta$) to prevent self-shadowing [S8, unofficial][S12, unofficial].
*   $D$: Maximal ray traversal distance. For directional lights, this is often a large constant (e.g., $2000$) [S4, unofficial][S12, unofficial].
*   $MAX\_MARCH\_STEPS$: Maximum number of iterations to prevent infinite loops in degenerate cases. Typical value: $255$ [S6, unofficial].

**Edge Cases and Pitfalls:**
*   **Self-Shadowing:** If $t_{min}$ is initialized to $0$, the first evaluation occurs at $\mathbf{x}$, where $f(\mathbf{x}) = 0$. This triggers the intersection condition $d < \epsilon$ immediately, incorrectly marking the point as in shadow [S8, unofficial][S12, unofficial]. Mitigation: Offset $t_{min}$ to a small positive value or offset the ray origin along the normal by a small epsilon [S3, unofficial][S9, unofficial].
*   **SDF Inaccuracy:** SDFs computed from meshes may be inaccurate at large distances from the geometry, leading to shadow artifacts [S13, unofficial].
*   **Precision:** SDFs allow sub-pixel precision, enabling lower-resolution SDF textures for shadows compared to world geometry resolution [S14, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def compute_hard_shadow(x, r_Ld, f, epsilon, t_min, D):
    """
    Computes hard shadow for a surface point using SDF ray marching.
    
    Args:
        x: Surface point position (vec3).
        r_Ld: Unit vector towards light source (vec3).
        f: Signed Distance Field function f(p) -> float.
        epsilon: Intersection threshold (float).
        t_min: Initial traversal offset (float), must be > epsilon.
        D: Maximal ray traversal distance (float).
        
    Returns:
        float: 1.0 if lit, 0.0 if in shadow.
    """
    t = t_min
    while t < D:
        # Evaluate SDF at current ray position
        d = f(x + t * r_Ld)
        
        # Check for intersection
        if d < epsilon:
            return 0.0  # In shadow
        
        # Advance ray by distance to nearest surface
        t += d
        
    return 1.0  # Not in shadow
```

## Subtopics

### [Soft Shadow Ray Marching](1107-soft-shadow-ray-marching.md)
Soft Shadow Ray Marching computes a continuous shadow factor (0.0 to 1.0) for a surface point by ray marching towards a light source and accumulating the ratio of the distance to intervening geometry relative to the distance traveled. Unlike hard shadow ray marching, which returns a binary occlusion result, this method simulates the penumbra of an area light by tracking the minimum "cone ratio" or occlusion factor along the ray. It sets itself apart from [Shadow Casting Algorithm](1657-shadow-casting-algorithm.md) by providing smooth, alias-free penumbrae without requiring separate shadow map passes or low-pass filtering.

### [Shadow Casting Algorithm](1657-shadow-casting-algorithm.md)
The Shadow Casting Algorithm computes illumination in a volumetric dataset by projecting light or texture through the medium to determine shadowed regions. It handles mixtures of geometric and volumetric data by treating the volume as a medium through which light information is cast. Unlike standard ray marching which samples the volume along the view ray for lighting, this method pre-computes light attenuation through a 3D grid using successive resampling steps, distinguishing it from sibling methods like Soft Shadow Ray Marching.

### [Volume Cloud Self-Shadowing via Ray Marching](2441-volume-cloud-self-shadowing-via-ray-marching.md)
This method computes volumetric self-shadowing by performing an additional ray march towards the light source at each sample point along the primary view ray to calculate transmittance. It is distinct from shadow mapping techniques (like Beer's Shadow Map or Transmittance Function Mapping) because it avoids precision limits associated with texture resolution, offering richer detail at the cost of higher computational overhead.

### Local Light Shadow Removal
Removal of depth-buffer ray tracing for local light shadows to fix artifacts where pixels were wrongly shadowed [S15, unofficial]. Depth-buffer ray tracing caused phantom wedges because the depth buffer only stores the nearest surface, resulting in 16% of traceable pixels being wrongly shadowed [S15, unofficial].

### Brute Force Shadow-Ray Traversal
A shadow computation technique where a shadow ray is cast for each sample towards the light source [S16]. The shadow ray is sampled until occluding matter with density above a specified threshold is encountered [S16]. The threshold defines occluding matter, and a quality slider (0-100) controls the number of samples taken during traversal [S16].

## Operating characteristics
*   **Time Complexity:** Hard shadows require only one additional sphere trace per light source per pixel, making them computationally cheap compared to rasterization shadow maps [S2, unofficial]. The number of steps depends on scene complexity and the distance to the light source [S8, unofficial].
*   **Memory Complexity:** $O(1)$ auxiliary memory per pixel, as the SDF is queried on-demand. No shadow maps or buffers are required [S7, unofficial].
*   **Performance:** Hard shadows are straightforward to implement and computationally cheap compared to rasterization shadow maps, requiring only one additional sphere trace per light source per pixel [S2, unofficial]. Soft shadows add minimal overhead ("almost for free") by modifying the accumulation logic [S11, unofficial].
*   **Strengths:** Straightforward implementation compared to rasterization, requiring only one additional sphere trace per light source per pixel [S2, unofficial]. Used as an alternative for PCF shadows, providing resolution-independent results without shadow map sampling artifacts [S13, unofficial].
*   **Limitations:** Performance degrades with complex scenes or large distances due to increased sphere tracing steps. SDF inaccuracy at large distances can cause shadow artifacts [S13, unofficial].

## Background
Ray-marched shadows originated with the development of Signed Distance Field (SDF) rendering techniques. The method was popularized by Inigo Quilez, who described hard and soft shadow algorithms for SDFs in his work on GPU ray marching [S8, unofficial][S11, unofficial]. The hard shadow algorithm (Algorithm 3.2 in [S8, unofficial]) adapts standard sphere tracing to return binary occlusion results. Soft shadows leverage the distance field to approximate penumbrae by attenuating illumination based on the ratio of the distance to the nearest surface relative to the distance to the light source [S11, unofficial]. The technique is widely used in real-time ray marching renderers, particularly for implicit surfaces and procedural geometry [S13, unofficial].

## Sources
[S1] Raymarching Distance Fields (2013), http://9bitscience.blogspot.com/2013/07/raymarching-distance-fields_14.html, fetched 2026-10-26 (unofficial)
[S2] sungiant/sdf, https://github.com/sungiant/sdf, fetched 2026-10-26 (unofficial)
[S3] skmhrk1209/Torch-Sphere-Tracer, https://github.com/skmhrk1209/Torch-Sphere-Tracer, fetched 2026-10-26 (unofficial)
[S4] haydenparker3/3D-Sphere-Tracing, https://github.com/haydenparker3/3D-Sphere-Tracing, fetched 2026-10-26 (unofficial)
[S5] viljanvr/VisualNifty, https://github.com/viljanvr/VisualNifty, fetched 2026-10-26 (unofficial)
[S6] unfinishedprogram/ray-marcher, https://github.com/unfinishedprogram/ray-marcher, fetched 2026-10-26 (unofficial)
[S7] Csabix/Interactive-SDF-Renderer, https://github.com/Csabix/Interactive-SDF-Renderer, fetched 2026-10-27 (unofficial)
[S8] GPU Ray Marching of Distance Fields, https://www2.compute.dtu.dk/pubdb/edoc/imm6392.pdf, fetched 2026-10-27 (unofficial)
[S9] trimesh33/sdf, https://github.com/trimesh33/sdf, fetched 2026-10-27 (unofficial)
[S10] (PDF) Raymarching Distance Fields with CUDA - ResearchGate, https://www.researchgate.net/publication/356081826_Raymarching_Distance_Fields_with_CUDA, fetched 2026-10-27 (unofficial)
[S11] Ray Marching with Signed Distance Fields - Scribd, https://www.scribd.com/document/831412915/1-Ray-Marching-and-Signed-Distance-Fields, fetched 2026-10-27 (unofficial)
[S12] GPU Ray Marching for Ambient Occlusion, https://www.scribd.com/document/520755804/imm6392, fetched 2026-10-28 (unofficial)
[S13] Signed Distance Field Rendering Journey pt.1 – kosmonaut's blog, https://kosmonautblog.wordpress.com/2017/05/01/signed-distance-field-rendering-journey-pt-1/, fetched 2026-10-29 (unofficial)
[S14] Fast pixelshader 2D raytracing, https://gamedev.stackexchange.com/questions/26786, fetched 2026-10-29 (unofficial)
[S15] Hearthlight: sun/moon shadows, voxel local lights, hand fixed, https://github.com/MeYashverma/Hearthlight/pull/1, fetched 2026-10-26 (unofficial)
[S16] VStudio - A Framework for Interactive Volume Visualization, https://www.cg.tuwien.ac.at/courses/Visualisierung/2008-2009/Beispiel1/Hausmair/index.html, fetched 2026-10-27
