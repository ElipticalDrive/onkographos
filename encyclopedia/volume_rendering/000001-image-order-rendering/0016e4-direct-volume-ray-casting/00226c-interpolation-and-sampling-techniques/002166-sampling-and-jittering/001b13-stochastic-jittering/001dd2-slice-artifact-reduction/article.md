# Slice Artifact Reduction

Also called: Initial rays’ start positions randomization, Ray Start Position Randomization, Ray start jittering, Ray start jittering with solidity check, Surface smoothing, Wood grain artifact reduction

## Overview
Slice Artifact Reduction is a technique used in direct volume ray casting to mitigate "wood grain" or staircase artifacts caused by the regular alignment of ray start positions with the underlying voxel grid [S1][S2, unofficial][S3, unofficial]. It sets itself apart from sibling techniques like [Ray Direction Jitter](14475-ray-direction-jitter.md) by perturbing the ray origin along the view direction rather than the viewing angle, and from [Temporal Filtering and Jittering](2762-temporal-filtering-and-jittering.md) by relying on spatial jittering or frame accumulation to break regularity [S2, unofficial][S3, unofficial].

## How it works
**Inputs and Outputs:**
- Input: Volume dataset, transfer function threshold, ray start position, ray direction vector (`stepVector`), a noise texture, and a maximum ray distance [S2, unofficial][S3, unofficial].
- Output: A rendered pixel color with reduced slice-boundary artifacts [S2, unofficial][S3, unofficial].

**Data Structures:**
- `Noise`: A 2D texture (e.g., 256x256) containing random values, sampled using fragment coordinates [S2, unofficial].
- `Threshold`: A scalar value defining the minimum voxel value for opacity and lighting contribution [S2, unofficial].
- `stepVector`: The displacement vector for one ray step [S2, unofficial].

**Steps:**
1. **Jitter Ray Start:** Calculate the initial ray start position by adding a random offset derived from the noise texture to the base ray start [S2, unofficial][S3, unofficial].
   $$ \text{rayStart}_{\text{jittered}} = \text{rayStart} + \text{stepVector} \times \text{Noise}(\frac{\text{frag\_coord.xy}}{256}).r $$ [S2, unofficial]
2. **Ray Marching Loop:** Iterate along the ray [G]. For each sample position `pos`:
   a. Sample the volume value $V = \text{lookup}(\text{pos})$ [S2, unofficial].
   b. If $V > \text{Threshold}$:
      i. **Solidity Check:** Perform a binary search-like check to verify the voxel is truly solid and not a boundary artifact [S2, unofficial].
         - Move back by half-step: $s = -\text{stepVector} \times 0.5$ [S2, unofficial].
         - Update position: $\text{pos} \leftarrow \text{pos} + s$ [S2, unofficial].
         - Sample $V = \text{lookup}(\text{pos})$ [S2, unofficial].
         - If $V > \text{Threshold}$, the voxel is solid; move forward by quarter-step ($s \leftarrow s \times 0.5$) [S2, unofficial].
         - Else, move backward by quarter-step ($s \leftarrow s \times -0.5$) [S2, unofficial].
         - Update position: $\text{pos} \leftarrow \text{pos} + s$ [S2, unofficial].
         - Sample $V = \text{lookup}(\text{pos})$ again [S2, unofficial].
      ii. **Lighting:** If the re-sampled $V > \text{Threshold}$, compute lighting (e.g., diffuse shading using normal estimation) and accumulate color [S2, unofficial].
      iii. **Break:** Exit the loop for this ray after the first solid hit for surface rendering [S2, unofficial].
   c. Advance ray: $\text{pos} \leftarrow \text{pos} + \text{stepVector}$ [S2, unofficial].

**Pseudocode:**
```python
def render_slice_artifact_reduction(ray_start, step_vector, threshold, lookup, noise_texture, normal_matrix, light_position, diffuse_material, max_distance, frag_coord):
    # frag_coord is a vec2 representing the pixel coordinate [G]
    # Standard volume sampling function [G]
    noise_val = noise_texture.sample(frag_coord / 256.0).r
    pos = ray_start + step_vector * noise_val
    dst_color = vec4(0.0)
    ray_length = max_distance

    while ray_length > 0 and dst_color.a < 1.0:
        V = lookup(pos)
        if V > threshold:
            s = -step_vector * 0.5
            pos += s
            V = lookup(pos)
            if V > threshold:
                s = s * 0.5
            else:
                s = s * -0.5
            pos += s
            V = lookup(pos)
            if V > threshold:
                L = length(step_vector)
                E = lookup(pos + vec3(L, 0, 0))
                N_val = lookup(pos + vec3(0, L, 0))
                U = lookup(pos + vec3(0, 0, L))
                normal = normalize(normal_matrix * vec3(E - V, N_val - V, U - V))
                light_dir = normalize(light_position)
                df = abs(dot(normal, light_dir))
                color = df * diffuse_material
                src = vec4(color, 1.0)
                dst_color = (1.0 - dst_color.a) * src + dst_color
                break
        pos += step_vector
        ray_length -= length(step_vector)
    return dst_color
```

**Parameters:**
- `Noise Texture`: Typically 256x256 [S2, unofficial].
- `Threshold`: A scalar threshold for voxel solidity [S2, unofficial].
- `Step Length`: The magnitude of `stepVector`; smaller steps reduce artifacts but increase cost, while jittering allows larger steps [S2, unofficial].

**Edge Cases and Pitfalls:**
- If the volume has smoothly changing albedos, neighboring voxel clusters may have clear boundaries yielding visible seams if jittering is not applied to the clustering itself [S4].
- Frame accumulation requires a static viewpoint to converge and average out the noise [S3, unofficial].

## Subtopics

### [Ray Start Position Jittering](7198-ray-start-position-jittering.md)
A technique used in direct volume ray casting to reduce aliasing artifacts by varying the starting distance of the rays. It improves rendering quality when using a low number of ray casting steps by breaking the regularity of ray sampling planes. Choose this when using a low number of ray casting steps to improve quality without excessive performance cost. See [Ray Start Position Jittering](7198-ray-start-position-jittering.md).

### Jittered Voxel Clustering for Seam Reduction
A technique to ease visible seams in inputs with continuously changing albedos by slightly jittering the voxel clusters so their boundaries become fuzzier [S4]. It sets itself apart by applying jitter to the clustering structure rather than the ray origin [S4]. Choose this when rendering micro-appearance models or volumes with smooth albedo gradients where cluster boundaries are visible [S4].

## Operating characteristics
- **Time Complexity:** Adds a constant overhead per ray for noise sampling and the solidity check (2-3 extra lookups) [S2, unofficial].
- **Memory Complexity:** Requires storage for a noise texture (e.g., 256x256) [S2, unofficial].
- **Performance:** Reduces the need for extremely small step sizes, allowing for faster rendering with acceptable quality [S2, unofficial].
- **Strengths:** Effectively removes "wood grain" artifacts; simple to implement in shaders [S2, unofficial][S3, unofficial].
- **Limitations:** May introduce temporal noise if frames are not accumulated; requires static viewpoint for accumulation to converge [S3, unofficial].
- **When to use:** When wood grain artifacts are visible due to regular ray start positions [S3, unofficial].
- **When not to use:** When high precision is required at exact boundaries without smoothing [S4].

## Background
The technique originated as a practical solution for volume rendering artifacts, notably discussed in "Volumetric Splatting at The Little Grasshopper" [S2, unofficial] and "General Implementation Aspects of the GPU-..." [S3, unofficial]. It is widely used in medical visualization tools like 3D Slicer, where it is exposed as a "Surface smoothing" checkbox [S1]. The concept of accumulating random frames to average out noise was also highlighted in early GPU volume rendering implementations [S3, unofficial].

## Sources
[S1] Volume rendering — 3D Slicer documentation, https://slicer.readthedocs.io/en/5.0/user_guide/modules/volumerendering.html, fetched 2026-10-27
[S2] Volumetric Splatting at The Little Grasshopper, https://prideout.net/blog/old/blog/index.html%40p%3D60.html, fetched 2026-10-28 (unofficial)
[S3] GENERAL IMPLEMENTATION ASPECTS OF THE GPU- ..., http://sv-journal.org/2011-1/02/, fetched 2026-10-30 (unofficial)
[S4] Downsampling scattering parameters for rendering anisotropic media, https://doi.org/10.1145/2980179.2980228, fetched 2026-10-28
