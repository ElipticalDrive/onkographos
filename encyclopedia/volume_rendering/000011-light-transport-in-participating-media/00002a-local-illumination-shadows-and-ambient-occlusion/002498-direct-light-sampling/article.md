# Direct Light Sampling

Also called: Caustic Subdivs, Direct Illumination Estimation, Direct Illumination Sampling, Direct Subdivs, Iluminación directa, Runtime direct lighting for NIV

## Overview
Direct Light Sampling is a technique for visualizing shadows and light contributions in participating media by explicitly shooting a ray from an intersection point toward a light source [S1, unofficial]. It estimates direct illumination at runtime, relying on the assumption that direct lighting can be computed separately from pre-computed indirect irradiance [S2]. The method handles different light types and ensures the path is not blocked by other geometry [S3, unofficial].

## How it works
**Inputs and Outputs:**
*   **Input:** The current ray intersection point $\mathbf{p}$, the scene geometry (objects $\mathcal{O}$), the list of light sources $\mathcal{L}$, and the subdivision parameter $b$ (`emLightsSubdivs`) [S1, unofficial][S4].
*   **Output:** The direct light contribution (color/radiance) added to the final pixel color [S1, unofficial].

**Data Structures:**
*   **Light Source:** Defined by position, color, intensity, and type (point, directional, etc.) [S3, unofficial].
*   **Objects:** Geometric primitives capable of intersection tests [S1, unofficial].
*   **Ray:** Defined by origin $\mathbf{o}$ and direction $\mathbf{d}$ [S1, unofficial].

**Steps:**
1.  **Direction Calculation:** Calculate the direction vector $\mathbf{dl}$ from the intersection point $\mathbf{p}$ to the light source position $\mathbf{l}_{pos}$:
    $$ \mathbf{dl} = \text{normalize}(\mathbf{l}_{pos} - \mathbf{p}) $$
    [S1, unofficial]

2.  **Shadow Ray Creation:** Create a shadow ray $\mathbf{rl}$ originating at $\mathbf{p}$ with direction $\mathbf{dl}$:
    $$ \mathbf{rl} = \text{ray}(\mathbf{p}, \mathbf{dl}) $$
    [S1, unofficial]

3.  **Light Intersection Test:** Test for intersection between the shadow ray $\mathbf{rl}$ and the light source $\mathbf{l}$. Let $t_l$ be the distance to this intersection.
    $$ t_l = \text{intersection\_test}(\mathbf{rl}, \mathbf{l}) $$
    [S1, unofficial]

4.  **Occlusion Test:** Test for occlusion by scene objects. Find the minimum distance $t_o$ among all objects $\mathcal{O}$ intersected by $\mathbf{rl}$ (where $t > 0$).
    $$ t_o = \min \{ t \mid o \in \mathcal{O} \land t = \text{intersection\_test}(\mathbf{rl}, o) \land t > 0 \} $$
    [S1, unofficial]

5.  **Visibility Determination:** The light is visible if it is hit ($t_l$ is valid) and is closer than any occluding object ($t_l \le t_o$). Let $h_l$ be a boolean flag indicating if the light has been hit or if occlusion has been detected.
    $$ h_l \leftarrow h_l \lor (t_l \le t_o) $$
    [S1, unofficial]

6.  **Contribution Calculation:** If the light is visible, add its color contribution to the final color. The contribution is scaled by the material's response and the light's properties.
    $$ \text{Contribution} = \text{material\_evaluate}(\mathbf{p}, \mathbf{dl}) \times \text{light\_color} \times \text{weight} $$
    [S1, unofficial][S3, unofficial]

**Parameters:**
*   **emLightsSubdivs (Direct Subdivs):** Controls the number of rays traced from the shaded point toward the light/fire to find optical passability. The number of rays cast is the square of this value. If zero, all emissive lights are sampled, which can be slow with many lights [S4].
*   **emLightsCaustSubdivs (Caustic Subdivs):** Similar to Direct Subdivs but used specifically when calculating caustic effects [S4].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def direct_light_sampling(p, objects, lights, subdivs):
    # p: Vec3 intersection point
    # objects: list of geometric objects
    # lights: list of light sources (each with .position, .color, .intensity)
    # subdivs: integer control for ray count (N). Ray count = N^2.
    class Vec3:
        def __init__(self, x, y, z): self.x, self.y, self.z = x, y, z
        def __mul__(self, s): return Vec3(self.x*s, self.y*s, self.z*s)
        def __add__(self, o): return Vec3(self.x+o.x, self.y+o.y, self.z+o.z)
        def __sub__(self, o): return Vec3(self.x-o.x, self.y-o.y, self.z-o.z)
        def length(self): return (self.x**2 + self.y**2 + self.z**2)**0.5
        def normalized(self):
            l = self.length()
            return Vec3(self.x/l, self.y/l, self.z/l) if l > 0 else Vec3(0.0, 0.0, 0.0)

    class Ray:
        def __init__(self, origin, direction): self.origin, self.direction = origin, direction

    def intersection_test(ray, target):
        # intersection_test not given in the sources.
        return None

    total_direct_light = Vec3(0.0, 0.0, 0.0)
    num_samples = subdivs * subdivs if subdivs > 0 else len(lights)
    sample_list = lights

    if not sample_list:
        return total_direct_light

    scale_factor = len(sample_list)

    for i in range(num_samples):
        light = sample_list[i % len(sample_list)]
        dl = (light.position - p).normalized()
        rl = Ray(origin=p, direction=dl)

        t_light = intersection_test(rl, light)
        is_light_hit = t_light is not None and t_light > 0

        t_occlusion = float('inf')
        for obj in objects:
            t_obj = intersection_test(rl, obj)
            if t_obj is not None and t_obj > 0:
                if t_obj < t_occlusion:
                    t_occlusion = t_obj

        visible = is_light_hit and (t_light <= t_occlusion)

        if visible:
            # Material response and light properties [G]
            material_response = 1.0
            light_color = light.color * light.intensity
            # Power heuristic weighting from [S3, unofficial]
            total_direct_light += material_response * light_color

    total_direct_light = total_direct_light * (scale_factor / num_samples)
    return total_direct_light
```

**Edge Cases and Pitfalls:**
*   **Noise:** The noise-free assumption only holds for simple lighting and low light counts. Complex scenes require additional render passes like shadow maps [S2].
*   **Performance:** Larger ray counts (higher `emLightsSubdivs`) yield better results but render more slowly [S4].
*   **Emissive Lights:** If `emLightsSubdivs` is zero, all emissive lights are sampled, which can be quite slow with a large number of emissive lights [S4].
*   **Specular Materials:** If the material supports specular lobes, direct light sampling from a single direction may return zero contribution if the reflection direction does not align with the light, as it cannot light mirrors effectively without multiple bounces [S3, unofficial].

## Subtopics

### [Light Sampling for NEE](2616-light-sampling-for-nee.md)
Light Sampling for NEE computes direct illumination by explicitly sampling a light source and a point on its surface from a path vertex, returning the direction, probability density, and emitted radiance. It differs from [Direct Illumination Sampling with Mesh Intersection](4450-direct-illumination-sampling-with-mesh-intersection.md) by sampling emitter geometry directly rather than intersecting scene meshes [G]. It differs from [Light Ray Sampling](4885-light-ray-sampling.md) by casting rays from the light towards the vertex rather than from the vertex towards the light [G].

### [Direct Illumination Sampling with Mesh Intersection](4450-direct-illumination-sampling-with-mesh-intersection.md)
This method computes direct illumination for a surface point by sampling a light source and verifying visibility against explicit triangle meshes. It serves as the standard direct illumination integrator for polygonal scenes, distinguishing itself from SDF-based approaches by relying on geometric primitives rather than implicit distance fields. It builds on [Direct Light Sampling](3337-direct-light-sampling.md) by handling the specific geometry intersection requirements of mesh-based renderers.

### [Light Ray Sampling](4885-light-ray-sampling.md)
Light Ray Sampling is an iterative technique for computing direct illumination in participating media by marching along a ray segment to accurately capture light transmission and scattering, rather than evaluating density only at intersection points. It calculates the amount of light reaching a sample point by stepping along the light direction to the source, accumulating density, and applying phase functions. It sets itself apart from standard shadow ray casting by discretizing the volume path into segments to account for internal scattering and attenuation variations.

### [Direct Light Contribution Estimation](5411-direct-light-contribution-estimation.md)
Direct Light Contribution Estimation computes the direct illumination intensity at a specific point in a participating medium by combining local high-resolution occlusion data with global attenuation data. It solves the problem of balancing computational efficiency with visual fidelity in volume rendering, where calculating exact transmittance for every voxel is prohibitively expensive. It differs from standard global light propagation methods by explicitly separating the near-field occlusion (handled via local piecewise integration) from the far-field attenuation (handled via a Sparse Voxel Representation), ensuring that local shadows remain sharp while global lighting remains consistent.

### [MLT Path Radiance Computation](17670-mlt-path-radiance-computation.md)
Computes radiance for a camera path using direct lighting estimation at each vertex. Computes radiance for a bidirectional path (camera and light paths) including connections between vertices. Generates camera and light paths and computes their combined radiance, choosing between path tracing and bidirectional path tracing based on the bidirectional flag.

### Selective Light Sampling
Selective Light Sampling is a minor variant that filters the set of lights considered for direct illumination based on relevance or visibility before casting shadow rays [G]. This reduces computational cost by ignoring lights that are occluded or too dim to contribute significantly, optimizing the `emLightsSubdivs` process by focusing samples on the most impactful sources [G].

## Operating characteristics
*   **Time Complexity:** Not given in the sources. [G]
*   **Memory Complexity:** Not given in the sources. [G]
*   **Measured Performance:** Performance is heavily dependent on the `emLightsSubdivs` parameter [S4]. Higher values improve visual quality but increase render time quadratically, since the ray count is the square of the value [S4].
*   **Strengths:** Provides direct lighting for simple scenes and low light counts [S2].
*   **Limitations:** Becomes noisy and computationally expensive in complex scenes with many lights [S2].

## Background
The specific implementation details described here, including the use of subdivision parameters for ray counts, are documented in academic theses and real-time rendering contexts [S1, unofficial][S4].

## Sources
[S1] Estudio de la compresión y la eficiencia del Sparse Voxel Octree en el cálculo de la Iluminación Global, https://hdl.handle.net/2117/445971, fetched 2026-10-26 (unofficial)
[S2] Real-time Rendering with a Neural Irradiance Volume, https://doi.org/10.48550/arxiv.2602.12949, fetched 2026-10-26
[S3] thewildnath/PathTracer, https://github.com/thewildnath/PathTracer, fetched 2026-10-26 (unofficial)
[S4] Voxel Shader - Phoenix for Maya, https://documentation.chaos.com/space/PHX4MAYA/125768009, fetched 2026-10-29
