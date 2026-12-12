# Normal Integrator

Also called: SDF Normal Integrator

## Overview
The Normal Integrator is a visualization technique that renders surface normals as RGB colors by mapping normal vector components from the range $[-1, 1]$ to $[0, 1]$ (or $[0, 255]$ for 8-bit storage) [S1, S4, unofficial]. It solves the problem of debugging and inspecting surface orientation in ray-traced scenes by providing a direct, color-coded representation of the geometry's shading normals [S2, S3, unofficial]. Unlike [Laplacian Shading](1832-laplacian-shading.md) which visualizes curvature, or [Spin Shader](1959-spin-shader.md) which visualizes orientation relative to a view-dependent frame, the Normal Integrator outputs the absolute surface normal adjusted to face the camera [S4, unofficial].

## How it works
**Inputs:**
*   A scene containing geometry (e.g., an SDF or triangle mesh) capable of providing surface normals at intersection points [S1, S4, unofficial].
*   A set of primary rays, one per pixel, generated from the camera [S1, S4, unofficial].
*   Image dimensions: width $W$, height $H$ [S1, S3, unofficial].

**Outputs:**
*   An image buffer where each pixel stores an RGB color representing the surface normal [S1, S3, S4, unofficial].

**Data Structures:**
*   **VoxelData** (if using voxel-based SDFs): A struct containing a `morton` code (`uint64_t`), a `normal` vector (`vec3`, `float`), and a `color` vector (`vec3`, `float`) [S1, unofficial].
*   **SurfaceInteraction3f**: An object holding intersection details, including the hit point and the surface normal `n` [S4, unofficial].
*   **Ray**: Provided by the camera or ray generator, containing `origin` and `direction` fields [G].

**Algorithm Steps:**
1.  **Ray Generation and Traversal:** For each pixel $(x, y)$, generate a primary ray [S1, S4, unofficial]. Traverse the scene structure (e.g., octree or SDF grid) to find the closest intersection [S1, S4, unofficial]. If using an octree, traverse nodes until a leaf with data is found, ensuring the intersection distance $t > 0$ [S1, S4, unofficial]. If using an SDF, perform ray marching or analytical intersection to find the hit point and retrieve the normal [S4, unofficial]. If no intersection is found, assign a background color (e.g., black) [S2, S4, unofficial].
2.  **Normal Retrieval and Normalization:** Obtain the surface normal $\mathbf{n}$ at the intersection point [S1, S4, unofficial]. Normalize the normal: $\mathbf{n}_{norm} = \frac{\mathbf{n}}{\|\mathbf{n}\|}$ [S1, S3, unofficial].
3.  **Orientation Adjustment:** Ensure the normal points against the ray direction [S4, unofficial]. If $\mathbf{n} \cdot \mathbf{d} > 0$, negate the normal: $\mathbf{n}_{final} = -\mathbf{n}_{norm}$ [S4, unofficial].
4.  **Coordinate System Adjustment:** Adjust the normal components to match the desired color mapping convention by negating the X and Z components: $\mathbf{n}_{adj} = (-\mathbf{n}_{final}.x, \mathbf{n}_{final}.y, -\mathbf{n}_{final}.z)$ [S4, unofficial].
5.  **Color Mapping:** Map the adjusted normal components from $[-1, 1]$ to $[0, 1]$ [S2, S4, unofficial]. For each component $c \in \{x, y, z\}$: $C_c = \frac{\mathbf{n}_{adj}.c + 1.0}{2.0}$ [S2, S4, unofficial]. For 8-bit integer storage, scale and clamp: $C_c = \text{clamp}(\text{round}(255 \times C_c), 0, 255)$ [S1, S3, unofficial].
6.  **Writing:** Write the resulting RGB values to the framebuffer or pixel array [S1, S3, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
class Vector3:
    def __init__(self, x, y, z):
        self.x = x
        self.y = y
        self.z = z
    def __neg__(self):
        return Vector3(-self.x, -self.y, -self.z)
    def __add__(self, v):
        return Vector3(self.x + v.x, self.y + v.y, self.z + v.z)
    def __truediv__(self, s):
        return Vector3(self.x / s, self.y / s, self.z / s)
    def dot(self, v):
        return self.x * v.x + self.y * v.y + self.z * v.z

def normalize(v):
    length_sq = v.x**2 + v.y**2 + v.z**2
    if length_sq == 0:
        return Vector3(0, 0, 0)
    length = length_sq**0.5
    return Vector3(v.x / length, v.y / length, v.z / length)

def clamp(val, min_val, max_val):
    if val < min_val: return min_val
    if val > max_val: return max_val
    return val

def render_normals(scene, camera, width, height, output_buffer):
    for y in range(height):
        for x in range(width):
            ray = camera.get_ray(x, y)
            hit = scene.ray_intersect(ray)
            if not hit.is_hit():
                output_buffer[y, x] = (0, 0, 0)
                continue
            n = normalize(hit.normal)
            if n.dot(ray.direction) > 0:
                n = -n
            n_adj = Vector3(-n.x, n.y, -n.z)
            r = (n_adj.x + 1.0) / 2.0
            g = (n_adj.y + 1.0) / 2.0
            b = (n_adj.z + 1.0) / 2.0
            r = clamp(r, 0.0, 1.0)
            g = clamp(g, 0.0, 1.0)
            b = clamp(b, 0.0, 1.0)
            r_int = int(round(r * 255))
            g_int = int(round(g * 255))
            b_int = int(round(b * 255))
            output_buffer[y, x] = (r_int, g_int, b_int)
```

**Parameters:**
*   **Clamping:** Normal components are clamped to $[0, 1]$ after mapping to prevent artifacts from floating-point inaccuracies [S3, unofficial].
*   **Background:** Default background color is black $(0,0,0)$ [S2, S4, unofficial].

**Edge Cases and Pitfalls:**
*   **Degenerate Normals:** If the normal vector is zero (e.g., at singularities in SDFs), normalization fails. Guard against this by checking $\|\mathbf{n}\|^2 < \epsilon$ [G].
*   **Orientation Ambiguity:** SDFs do not inherently define an "inside" vs "outside" normal direction without additional context. The dot product check with the ray direction is crucial for consistent visualization [S4, unofficial].
*   **Coordinate System Mismatch:** The negation of X and Z components [S4, unofficial] is specific to certain renderer conventions. If the camera or world space differs, the color mapping may appear inverted or rotated [G].

### Subtopics
#### Laplacian Shading
*   **What it is:** Visualizes surface curvature by computing the Laplacian of the SDF or geometry.
*   **Difference:** Shows curvature (convex/concave) rather than absolute normal direction.
*   **When to choose:** When debugging mesh smoothness or SDF quality.
*   **Link:** [Laplacian Shading](1832-laplacian-shading.md)

#### Spin Shader
*   **What it is:** Visualizes normals relative to a view-dependent spin axis.
*   **Difference:** Provides orientation relative to the camera/view, useful for detecting winding order or twist.
*   **When to choose:** When debugging complex deformations or winding issues.
*   **Link:** [Spin Shader](1959-spin-shader.md)

#### Normals Shader
*   **What it is:** A general term for shaders that output normals, often including tangent space or bitangent information.
*   **Difference:** May output more than just the surface normal (e.g., TBN matrix).
*   **When to choose:** When debugging tangent space mapping or normal maps.
*   **Link:** [Normals Shader](7710-normals-shader.md)

## Operating characteristics
*   **Time Complexity:** Not given in the sources. The method performs per-pixel ray intersection and simple vector arithmetic [S1, S2, S4, unofficial].
*   **Memory Complexity:** Not given in the sources. The scene data structure (octree/SDF) is loaded once, and an output buffer of size $W \times H$ is allocated [S1, S3, unofficial].
*   **Performance:** Very fast, as it involves no lighting calculations, only geometric queries and simple arithmetic [S1, S4, unofficial].
*   **Strengths:** Immediate visual feedback on surface orientation; useful for debugging SDFs and meshes [S2, S4, unofficial].
*   **Limitations:** Not given in the sources.
*   **When to use:** Debugging phase, verifying SDF correctness, or artistic visualization of geometry [S2, S4, unofficial].
*   **When not to use:** Not given in the sources.

## Background
The Normal Integrator is used in voxel raycasting pipelines [S1, unofficial] and differentiable SDF rendering frameworks [S4, unofficial]. It maps normals to RGB colors for debugging and artistic purposes [S2, S3, unofficial]. The specific implementation details, such as the negation of X and Z components and ray-direction-based orientation checks, appear in modern differentiable SDF rendering code [S4, unofficial].

## Sources
[S1] cpu_voxel_raycaster, https://github.com/Forceflow/cpu_voxel_raycaster, fetched 2026-10-24 (unofficial)
[S2] Volumetric-Path-Tracing, https://github.com/ainagutierrez01/Volumetric-Path-Tracing-, fetched 2026-10-26 (unofficial)
[S3] mini.q, https://github.com/bsegovia/mini.q, fetched 2026-10-26 (unofficial)
[S4] relaxed-boundary, https://github.com/zichenwang01/relaxed-boundary, fetched 2026-10-27 (unofficial)
