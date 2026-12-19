# Light Sampling for NEE

Also called: sampleDirectionToLight

## Overview
Light Sampling for NEE computes direct illumination by explicitly sampling a light source and a point on its surface from a path vertex, returning the direction, probability density, and emitted radiance [S2, unofficial]. It differs from [Direct Illumination Sampling with Mesh Intersection](4450-direct-illumination-sampling-with-mesh-intersection.md) by sampling emitter geometry directly rather than intersecting scene meshes [G]. It differs from [Light Ray Sampling](4885-light-ray-sampling.md) by casting rays from the light towards the vertex rather than from the vertex towards the light [G].

## How it works
**Inputs:**
- `pos`: 3D position of the path vertex.
- `sampler`: Random number generator.
- `scene`: Scene containing light sources.

**Outputs:**
- `light_surf`: Sampled point on the light surface (position, normal `ns`, radiance).
- `pdf`: Probability density of the sampled direction.
- `Le`: Emitted radiance from the light towards the vertex.

**Data Structures:**
- `Light`: Represents a light source.
  - `samplePoint(sampler, pdf)`: Returns a point on the light surface and its area PDF [S2, unofficial].
  - `Le(point, direction)`: Returns emitted radiance [S2, unofficial].

**Steps:**
1. **Select Light Source:** Choose a light and its selection probability $p_{light}$ [S2, unofficial].
2. **Sample Light Surface:** Sample a point on the light and its area PDF $p_{surf}$ [S2, unofficial].
3. **Calculate Direction:** Compute vector from vertex to light [S2, unofficial].
4. **Calculate Distance:** Compute distance [S2, unofficial].
5. **Calculate Cosine:** Compute cosine between light normal and direction to vertex [S2, unofficial].
6. **Calculate Directional PDF:** Combine selection probability, area PDF, and geometric term [S2, unofficial].
7. **Return Radiance:** Get radiance towards vertex [S2, unofficial].

**Formulas:**
$$ \vec{d} = \text{normalize}(\text{light\_surf.position} - \text{pos}) $$
$$ d = \|\text{light\_surf.position} - \text{pos}\| $$
$$ \cos\theta = |\text{dot}(-\vec{d}, \text{light\_surf.ns})| $$
$$ p(\vec{d}) = p_{light} \cdot \frac{d^2}{\cos\theta} \cdot p_{surf} $$
$$ L_e = \text{light.Le}(\text{light\_surf}, -\vec{d}) $$
where $p_{light}$ corresponds to the light selection probability and $p_{surf}$ corresponds to the area PDF of the sampled point [S2, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def sample_direction_to_light(pos, sampler, scene):
    # Step 1: Select light source and selection probability
    light, light_choose_prob = scene.sampleLight(sampler)
    # Step 2: Sample point on light surface and area PDF
    light_surf, light_pos_pdf = light.samplePoint(sampler)
    # Step 3: Direction from vertex to light
    dir_vec = normalize(light_surf.position - pos)
    # Step 4: Distance to light
    dist_to_light = length(light_surf.position - pos)
    # Step 5: Cosine of angle between light normal and direction to vertex
    cos_theta = abs(dot(-dir_vec, light_surf.ns))
    # Step 6: Directional PDF (solid angle PDF)
    pdf = light_choose_prob * (dist_to_light**2 / cos_theta * light_pos_pdf)
    # Step 7: Emitted radiance towards vertex
    Le = light.Le(light_surf, -dir_vec)
    return Le, pdf, dir_vec, dist_to_light
```

**Parameters:**
- `light_choose_prob`: Probability of selecting the light source [S2, unofficial].
- `light_pos_pdf`: PDF of the sampled point relative to the light's surface area [S2, unofficial].

**Edge Cases and Pitfalls:**
- **Zero Cosine:** If $\cos\theta \approx 0$, the geometric term $d^2/\cos\theta$ becomes unstable [G]. Clamp $\cos\theta$ to a small epsilon or skip the sample [G].
- **Zero Distance:** If the vertex lies on the light surface, $d \approx 0$ causes division by zero or numerical noise [G]. Offset the vertex slightly along the normal or handle as a boundary case [G].
- **PDF Mismatch:** The directional PDF formula assumes the area PDF $p_{surf}$ is defined per unit area; ensure consistency with the light's sampling distribution [G].

## Subtopics

### Importance-Weighted Light Sampling with MIS
Selects per-vertex lights proportional to each light's estimated contribution (`Light::importance`) plus a 15% uniform floor [S3, unofficial]. The same probability mass function (PMF) is reused for Multiple Importance Sampling (MIS) when a BSDF ray hits an emitter [S3, unofficial]. The scene maps hit shapes to light indices to enable O(1) emitter PDF calculation via `Light::pdfLiHit`, eliminating dynamic casts over all lights [S3, unofficial]. The uniform floor weight is fixed at 15% of the total probability mass [S3, unofficial].

### Importance Sampling of Multiple Light Sources
Attempts to use importance sampling to choose which light source to sample (e.g., sun vs. sky) to reduce noise [S4, unofficial]. In practice, this approach increased visual noise because the darker sky was rarely sampled but carried a very high weight when sampled, producing bright blue pixels amidst unaffected ones [S4, unofficial]. The effect was tested with 16 and 64 samples per light [S4, unofficial].

## Operating characteristics
- **Time Complexity:** $O(1)$ per sample when light selection and PDF calculation are direct [S3, unofficial]. Without shape-to-light mapping, selection scales with the number of lights [S3, unofficial].
- **Memory Complexity:** Not given in the sources.
- **Limitations:** Poorly calibrated importance weights can increase variance, as seen when sampling dark lights with high weights [S4, unofficial].

## Background
Described in volumetric path tracing implementations that sample lights and surfaces to compute direct illumination [S2, unofficial]. Variants addressing light selection strategies and importance weighting have been documented in rendering engine development and academic projects [S3, unofficial][S4, unofficial].

## Sources
[S1] Visualization of Smoke and Fire Data Based on the Fire Dynamics Simulation Model, https://doi.org/10.13016/m2bm1b, fetched 2026-10-26 (unofficial)
[S2] GitHub - yumcyaWiz/volpt: Volumetric path tracer written in C++, https://github.com/yumcyaWiz/volpt, fetched 2026-10-27 (unofficial)
[S3] Add volumetric rendering, advanced materials, and imager effects, https://github.com/MihrimatriX/photon-engine/pull/3, fetched 2026-10-28 (unofficial)
[S4] CS348b Final Project - Rendering Underwater Scenes, http://www.graphics.stanford.edu/courses/cs348b-competition/cs348b-04/underwater/index.html, fetched 2026-10-30 (unofficial)
