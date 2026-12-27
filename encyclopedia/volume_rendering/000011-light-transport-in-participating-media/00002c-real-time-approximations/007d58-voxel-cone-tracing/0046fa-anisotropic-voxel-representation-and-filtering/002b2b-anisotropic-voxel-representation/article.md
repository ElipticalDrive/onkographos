# Anisotropic Voxel Representation

Also called: Anisotropic MIP-mapping, Directional Voxel Representation

## Overview
Anisotropic Voxel Representation is a storage format for non-leaf octree nodes in voxel cone tracing that replaces the single scalar value with six directional values corresponding to the major axes ($+X, -X, +Y, -Y, +Z, -Z$) [S1]. It solves the "two red-green wall problem" and opacity under-estimation caused by isotropic averaging, which incorrectly mixes opaque surfaces with different colors or under-estimates opacity in half-filled voxel clusters, leading to light leaking during large cone traces [S1]. It differs from isotropic MIP-mapping by preserving directional coherence during pre-integration, allowing accurate interpolation at render time without the artifacts of simple averaging [S1].

## How it works
**Inputs:** Irradiance or color values for leaf voxels and the octree structure [S1].
**Outputs:** An octree where non-leaf nodes store 6 directional values per property, while leaf nodes (the last octree level) store a single scalar value per property [S1].

**Data Structures:**
*   **Leaf Node:** Stores a single scalar value (e.g., irradiance, color) per property [S1].
*   **Non-Leaf Node:** Stores an array of 6 values per property, indexed by direction $d \in \{+X, -X, +Y, -Y, +Z, -Z\}$ [S1].
*   **Memory Layout:** The directional values are stored contiguously or in separate textures (bricks) to allow efficient sampling [S1]. The base level of the mipmap is identical for all directions and can be shared, reducing the storage cost from 6x to 1.5x [G].

**Mipmap Generation (Pre-Integration):**
The representation is constructed during the MIP-mapping process when building or updating the octree [S1]. For each non-leaf voxel and for each of the 6 major directions:
1.  Perform a step of volumetric integration in depth along that specific direction [S1].
2.  This involves compositing the 8 child voxels front-to-back along the axis [G].
3.  Average the 4 directional values to produce the final directional value for the parent voxel [S1].

**Runtime Sampling:**
During cone tracing, the voxel value is retrieved by linearly interpolating the values from the three closest directions with respect to the view direction $\vec{d}$ [S1].
1.  Identify the three major axes whose directions have the highest squared dot product with the trace direction $\vec{d}$ [G].
2.  Compute weights for these three directions:
    $$ w_i = \text{dot}(\vec{d}, \vec{a}_i)^2 $$
    where $\vec{a}_i$ is the unit vector of the $i$-th major axis [G].
3.  Normalize the weights and linearly interpolate the stored directional values using these weights [G].

**Parameters:**
*   Number of directional channels: 6 [S1].
*   Number of directions interpolated at render time: 3 [S1].
*   Scope: Directional values are only computed and used for voxels not located in the last octree level (not at full resolution) [S1].

**Edge Cases and Pitfalls:**
*   **Two Red-Green Wall Problem:** Averaging opaque voxels with different colors in upper octree levels mixes them as if semi-transparent, causing light leaking [S1].
*   **Opacity Under-estimation:** If a 2x2x2 set of voxels is half opaque and half transparent, the averaged voxel becomes half-transparent, causing light leaking for large cones [S1].
*   **Memory Overhead:** Storing directional values for all properties increases memory consumption by 1.5x compared to isotropic storage [S1].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

# Major axes directions
AXES = [
    (1.0, 0.0, 0.0), (-1.0, 0.0, 0.0),
    (0.0, 1.0, 0.0), (0.0, -1.0, 0.0),
    (0.0, 0.0, 1.0), (0.0, 0.0, -1.0)
]

def alpha_blend(v0, v1):
    """Standard alpha compositing: v0 is behind v1. v=(color, alpha)."""
    a0 = v0[1]
    a1 = v1[1] * (1.0 - a0)
    color = tuple(c0 * a0 + c1 * a1 for c0, c1 in zip(v0[0], v1[0]))
    alpha = a0 + a1
    return (color, alpha)

def generate_aniso_mip(source_data, dest_data, resolution, mip_level):
    """Compute shader equivalent for anisotropic mipmap generation.
    Processes a 2x2x2 block of child voxels to produce 6 directional parent voxels.
    source_data and dest_data are 3D arrays representing the texture mip levels.
    Each texel is a tuple: (color_rgb, alpha).
    """
    # Voxel offsets for the 8 corners of a 2x2x2 block relative to block origin
    voxel_offsets = [
        (1,1,1), (1,1,0), (1,0,1), (1,0,0),
        (0,1,1), (0,1,0), (0,0,1), (0,0,0)
    ]

    # Iterate over all parent voxel positions
    for x in range(resolution):
        for y in range(resolution):
            for z in range(resolution):
                write_pos = (x, y, z)
                block_pos = (x * 2, y * 2, z * 2)

                # Fetch 8 child texels from the source texture at the given mip level
                children = []
                for i in range(8):
                    children.append(source_data[block_pos[0] + voxel_offsets[i][0],
                                               block_pos[1] + voxel_offsets[i][1],
                                               block_pos[2] + voxel_offsets[i][2]])

                # Direction 0: -X (composite from +X to -X)
                res_x_neg = (alpha_blend(children[0], children[4]) +
                             alpha_blend(children[1], children[5]) +
                             alpha_blend(children[2], children[6]) +
                             alpha_blend(children[3], children[7])) / 4.0
                dest_data[write_pos, 0] = res_x_neg

                # Direction 1: +X (composite from -X to +X)
                res_x_pos = (alpha_blend(children[4], children[0]) +
                             alpha_blend(children[5], children[1]) +
                             alpha_blend(children[6], children[2]) +
                             alpha_blend(children[7], children[3])) / 4.0
                dest_data[write_pos, 1] = res_x_pos

                # Direction 2: -Y (composite from +Y to -Y)
                res_y_neg = (alpha_blend(children[0], children[2]) +
                             alpha_blend(children[1], children[3]) +
                             alpha_blend(children[5], children[7]) +
                             alpha_blend(children[4], children[6])) / 4.0
                dest_data[write_pos, 2] = res_y_neg

                # Direction 3: +Y (composite from -Y to +Y)
                res_y_pos = (alpha_blend(children[2], children[0]) +
                             alpha_blend(children[3], children[1]) +
                             alpha_blend(children[7], children[5]) +
                             alpha_blend(children[6], children[4])) / 4.0
                dest_data[write_pos, 3] = res_y_pos

                # Direction 4: -Z (composite from +Z to -Z)
                res_z_neg = (alpha_blend(children[0], children[1]) +
                             alpha_blend(children[2], children[3]) +
                             alpha_blend(children[4], children[5]) +
                             alpha_blend(children[6], children[7])) / 4.0
                dest_data[write_pos, 4] = res_z_neg

                # Direction 5: +Z (composite from -Z to +Z)
                res_z_pos = (alpha_blend(children[1], children[0]) +
                             alpha_blend(children[3], children[2]) +
                             alpha_blend(children[5], children[4]) +
                             alpha_blend(children[7], children[6])) / 4.0
                dest_data[write_pos, 5] = res_z_pos

def sample_anisotropic_voxel(directional_values, trace_direction):
    """Samples the voxel value for a given trace direction."""
    # Compute squared dot products for all 6 directions
    scores = {}
    for axis, val in directional_values.items():
        dot_prod = sum(t1 * t2 for t1, t2 in zip(trace_direction, axis))
        scores[axis] = dot_prod ** 2

    # Select the 3 directions with the highest scores
    top_3_axes = sorted(scores.keys(), key=lambda k: scores[k], reverse=True)[:3]

    # Linearly interpolate the values from the three closest directions [S1]
    total_weight = sum(scores[axis] for axis in top_3_axes)
    result_color = (0.0, 0.0, 0.0)
    result_alpha = 0.0
    for axis in top_3_axes:
        weight = scores[axis] / total_weight
        val = directional_values[axis]
        # Interpolate color and alpha separately
        result_color = tuple(r + w * v for r, w, v in zip(result_color, weight, val[0]))
        result_alpha += weight * val[1]
    return (result_color, result_alpha)
```

## Operating characteristics
*   **Time Complexity:** Mipmap generation requires 6 integration passes per non-leaf node, increasing build time compared to isotropic MIP-mapping [G]. Runtime sampling involves computing dot products and interpolating 3 values, which is slightly more expensive than single-value lookup but remains efficient [G].
*   **Memory Complexity:** Increases memory consumption by 1.5x for non-leaf levels compared to isotropic storage [S1]. The base level is shared, reducing the theoretical maximum overhead from 6x to 1.5x [G].
*   **Performance:** Delivers interactive to real-time framerates on complex scenes (e.g., Sponza, 280K triangles, 9-level octree) on hardware such as NVIDIA GTX 480 and Intel Core 2 Duo E6850 [S1].
*   **Strengths:** Prevents light leaking and color mixing artifacts; simple to implement and store in bricks; fully interpolatable [S1].
*   **Limitations:** Increased memory usage; requires careful handling of the last octree level (leaf nodes remain isotropic) [S1].

## Background
The method was introduced in the context of Interactive Indirect Illumination Using Voxel Cone Tracing [S1]. It was chosen over more complicated representations because it can be fully interpolated and easily stored in bricks [S1]. The approach addresses specific quality problems in voxel cone tracing, such as the two red-green wall problem, which were not adequately solved by isotropic MIP-mapping [S1].

## Sources
[S1] Interactive Indirect Illumination Using Voxel Cone Tracing, https://doi.org/10.1111/j.1467-8659.2011.02063.x, fetched 2026-10-26
