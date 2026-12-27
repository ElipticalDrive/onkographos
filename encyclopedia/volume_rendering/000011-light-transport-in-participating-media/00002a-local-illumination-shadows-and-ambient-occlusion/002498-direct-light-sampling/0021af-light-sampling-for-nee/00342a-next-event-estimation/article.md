# Next Event Estimation
Also called: NEE
## Overview
Next Event Estimation (NEE) is a Monte Carlo rendering technique used to reduce variance in direct illumination estimation by explicitly sampling a point on the light emitter and testing its visibility via a shadow ray [S1]. It differs from its parent [Light Sampling for NEE](2616-light-sampling-for-nee.md) by decoupling emitter sampling from path construction to establish direct light connections, and differs from [Importance-Sampled Next Event Estimation](7684-importance-sampled-next-event-estimation.md) by relying on uniform or simple emitter sampling rather than pre-computed importance structures [G].
## How it works
**Inputs and Outputs:**
*   **Input:** A path vertex (position and outgoing direction), the scene geometry/emitters, and an emitter sampling strategy [G].
*   **Output:** An estimate of the direct illumination contribution at the vertex from the sampled light point [G].

**Data Structures:**
*   **Emitter Representation:** A collection of light primitives (triangles, spheres, etc.) with associated area or power [G].
*   **Shadow Ray:** A ray originating at the path vertex in the direction toward the sampled light point [G].

**Steps:**
1. Sample a point on the emitter using the provided sampling strategy [G].
2. Compute the direction vector and distance from the path vertex to the sampled point [G].
3. Cast a shadow ray from the path vertex toward the sampled point [G].
4. Test visibility by checking for intersections between the path vertex and the sampled point [G].
5. If visible, compute the direct illumination estimate; otherwise, return zero [G].

**Formulas:**
The estimator computes the direct illumination term as:
$$L_o = \frac{L_e(\omega_i) \cdot f_r(\omega_i, \omega_o) \cdot \cos\theta \cdot T}{p(u)}$$
where $L_e(\omega_i)$ is the emitted radiance from the sampled point toward the vertex, $f_r$ is the BRDF at the vertex, $\cos\theta = \max(0, \mathbf{n} \cdot \omega_i)$ is the cosine of the angle between the surface normal $\mathbf{n}$ and the light direction $\omega_i$, $T$ is the transmittance along the shadow ray, $p(u)$ is the probability density of the sampled point $u$, and $L_o$ is the estimated radiance [G].

**Parameters:**
*   **Near-plane offset:** A small epsilon value to prevent self-intersection [G]. Not given in the sources.

**Edge Cases and Pitfalls:**
*   **Refractive Boundaries:** NEE is not suitable for participating media with refractive boundaries because shadow rays may refract and miss the light source or require complex manifold exploration [S1].
*   **Precision:** Shadow ray intersection precision requires careful near-plane offset tuning to avoid acne or false occlusions [G].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def next_event_estimation(vertex_position, vertex_normal, vertex_out_direction, scene_emitters, emitter_sampler):
    epsilon = 1e-4  # Near-plane offset to prevent self-intersection [G]
    # 1. Sample a point on the emitter
    light_point, pdf = emitter_sampler.sample(scene_emitters)
    # 2. Compute direction and distance
    direction_vector = light_point - vertex_position
    distance = length(direction_vector)
    if distance < epsilon:
        return 0.0
    direction = direction_vector / distance
    # 3. Cast shadow ray and test visibility
    ray_origin = vertex_position + direction * epsilon
    # Perform ray-scene intersection [G]
    hit_distance = None
    # ... standard intersection logic ...
    if hit_distance is not None and hit_distance < distance:
        return 0.0  # Light is occluded
    # 4. Estimate contribution
    emitted_radiance = scene_emitters.get_radiance(light_point, -direction)
    brdf = vertex_normal.material.brdf(vertex_normal, direction, vertex_out_direction)
    cos_theta = max(0.0, dot(vertex_normal, direction))
    transmittance = 1.0  # Vacuum assumption; media requires null-scattering [S2]
    contribution = (emitted_radiance * brdf * cos_theta * transmittance) / pdf
    return contribution
```
## Subtopics

### [Importance-Sampled Next Event Estimation](7684-importance-sampled-next-event-estimation.md)
Importance-Sampled Next Event Estimation (NEE) is a Monte Carlo technique that reduces variance in direct illumination estimation by decoupling the sample budget from ray casting and using pre-computed importance structures to guide sampling of light paths. It differs from standard [Next Event Estimation](7209-next-event-estimation.md) by explicitly sampling high-frequency boundary light paths using grid-based or proxy structures rather than uniform emitter sampling, and differs from [Random-Walk Subsurface Scattering](9028-random-walk-subsurface-scattering.md) by focusing on direct boundary interactions rather than volumetric scattering.

### [Random-Walk Subsurface Scattering](9028-random-walk-subsurface-scattering.md)
Random-walk subsurface scattering is a Monte Carlo technique for rendering translucent materials like skin, wax, or marble by simulating light transport within a mesh volume. It differs from standard volume rendering by restricting the random walk to the interior of the geometry and terminating at a surface vertex, making it more efficient and easier to control for thin or bounded translucent objects. Unlike [Importance-Sampled Next Event Estimation](7684-importance-sampled-next-event-estimation.md), which samples the light directly, this method samples the scattering path within the material to handle multiple scattering events that single-bounce approximations miss.

### [Grouped Next Event Estimation](23270-grouped-next-event-estimation.md)
Grouped Next Event Estimation is a Monte Carlo light transport optimization that selects the next interaction kernel $j$ for a current kernel $i$ by grouping kernels and sampling hierarchically. It solves the $O(N^2)$ complexity of constructing the full probability matrix for next event estimation by rewriting the single summation of light transport interactions into a double summation over groups and kernels, enabling importance sampling at the group level. It builds on [Next Event Estimation](7209-next-event-estimation.md) and differs from [Importance-Sampled Next Event Estimation](7684-importance-sampled-next-event-estimation.md) by explicitly clustering kernels to reduce the search space complexity, and from [Random-Walk Subsurface Scattering](9028-random-walk-subsurface-scattering.md) by focusing on direct light sampling selection rather than path traversal.

### Next-Event Estimation with Null-Scattering
A technique that connects path vertices to light sources [S2]. In this formulation, it can use ratio-tracked shadow connections, which are more efficient than delta tracking in dense media [S2]. The routine performs next-event estimation and uses ratio tracking for shadow ray transmittance estimation in dense media [S2]. Compared to delta tracking along shadow rays (used in directional MIS), ratio tracking is more expensive but more efficient in dense media, leading to better accuracy [S2].

### Zero NEE
An acceleration strategy where secondary shadow rays (next-event estimation) trace only against the Gaussian level, ignoring the Gabor kernels, because most energy is in the Gaussian level [S3]. This yields substantial performance gain in exchange for some error, which is acceptable in some situations, whereas tracing against Gaussians only in the primary path after recursions is another explored alternative [S3].

## Operating characteristics
*   **Time Complexity:** Not given in the sources.
*   **Memory Complexity:** Not given in the sources.
*   **Measured Performance:** Not given in the sources.
*   **Scaling:** Not given in the sources.
*   **Strengths:** Reduces variance in direct illumination estimation [S1].
*   **Limitations:** Not suitable for participating media with refractive boundaries [S1].
*   **When to use:** When direct illumination variance is high [S1].
*   **When not to use:** In participating media with refractive boundaries [S1].
## Background
Next Event Estimation (NEE) is a fundamental technique in Monte Carlo rendering, introduced to reduce the variance of direct illumination estimates [S1]. Hanika et al. proposed Manifold Next Event Estimation (MNEE) to handle refractive boundaries, and Koerner et al. improved this by searching for points in the volume satisfying Fermat's principle [S1].
## Sources
[S1] A survey on rendering homogeneous participating media, https://doi.org/10.1007/s41095-021-0249-1, fetched 2026-10-26
[S2] PDF A null-scattering path integral formulation of light transport, https://cs.dartmouth.edu/~wjarosz/publications/miller19null.pdf, fetched 2026-10-29
[S3] Gabor Fields: Orientation-Selective Level-of-Detail for Volume Rendering, https://arxiv.org/abs/2602.05081, fetched 2026-10-27
