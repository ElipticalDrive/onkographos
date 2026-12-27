# Gradient-Based Diffuse Shading

Also called: Dynamic Normal Approximation for Voxel Lighting, Smooth gradient shading using interpolation

## Overview
Gradient-Based Diffuse Shading computes approximate lighting on voxelized surfaces by estimating surface normals dynamically during the rendering pass, rather than pre-computing them during data structure construction [S1, unofficial]. It solves the memory overhead of storing explicit normal vectors in volume data by deriving them from the spatial gradient of the surface position [S1, unofficial]. Unlike methods that rely on pre-computed normal maps or analytic derivatives of signed distance fields, this approach samples adjacent pixels in screen space to form a local triangle, making it particularly suited for image-order rendering of binary or thresholded voxel data [S1, unofficial].

## How it works
**Inputs:**
1. **Position Texture:** A 3D texture or 2D slice stack storing the 3D world coordinates $(x, y, z)$ of the surface intersection for each ray/pixel [S1, S2, unofficial].
2. **Light Source Position:** Defined by $(L_x, L_y, L_z)$ [S2, unofficial].
3. **View Parameters:** View matrix, projection matrix, and screen resolution (width $W$, height $H$) [S1, S2, unofficial].
4. **Flags:** `isGradientInterpolation` (boolean) and `BONE_VALUE` (threshold constant) [S2, unofficial].

**Outputs:**
1. **Illumination Value:** A scalar intensity $I \in [0, 1]$ for each pixel [S1, S2, unofficial].

**Data Structures:**
* **Position Texture:** Stores 3D vectors and is accessed via texture lookup [S1, unofficial]. The texture contains the 3D coordinates of the first intersection with the voxel surface [S1, unofficial].
* **Light Source:** Defined as a uniform vector [S2, unofficial]. In the reference implementation, $L_y = \text{ctScan.getCT\_z\_axis()} / 4$ and $L_z = \text{ctScan.getCT\_x\_axis()}$, while $L_x$ is a user-controlled slider [S2, unofficial].

**Steps:**
1. **Sample Adjacent Positions:** For the current pixel at screen coordinates $(u, v)$, retrieve the 3D surface intersection position $P_0$ from the position texture [S1, unofficial]. Retrieve the positions $P_1$ and $P_2$ from two adjacent pixels [S1, unofficial]. Typically, these are neighbors in the screen-space grid (e.g., $(u+1, v)$ and $(u, v+1)$) [S1, unofficial].
2. **Estimate Surface Normal:** Compute two edge vectors of the triangle formed by $P_0, P_1, P_2$: $E_1 = P_1 - P_0$ and $E_2 = P_2 - P_0$ [S1, unofficial]. Compute the unnormalized normal $N_{raw}$ via the cross product: $N_{raw} = E_1 \times E_2$ [S1, unofficial]. Normalize to get the surface normal $N = N_{raw} / \|N_{raw}\|$ [S1, unofficial].
3. **Optional Sub-voxel Interpolation:** If `isGradientInterpolation` is true, `currentVoxel != BONE_VALUE`, and $z > 0$: find exact intersection depth $z_{exact}$ via linear interpolation along the ray, recalculate intersection position $P_{exact}$ at $z_{exact}$, and recalculate normal $N$ using $P_{exact}$ and its adjacent neighbors [S2, unofficial]. [G] Linear interpolation along the ray solves for the exact parameter $t$ where the ray crosses the threshold, then evaluates $P_{exact} = \text{rayOrigin} + t \cdot \text{rayDirection}$.
4. **Compute Light Direction:** Define the light source position $L = (L_x, L_y, L_z)$ [S2, unofficial]. Compute the vector from the surface point $P$ (or $P_{exact}$) to the light source: $V_{light} = L - P$ [S2, unofficial]. Normalize the light direction: $L_{dir} = V_{light} / \|V_{light}\|$ [S2, unofficial].
5. **Calculate Diffuse Illumination:** Compute the dot product between the normalized surface normal $N$ and the normalized light direction $L_{dir}$: $I = \max(0, N \cdot L_{dir})$ [S1, S2, unofficial]. Since both vectors are unitary, this is equivalent to the cosine of the angle between them [S1, unofficial].

**Formulas:**
$$N = \frac{(P_1 - P_0) \times (P_2 - P_0)}{\|(P_1 - P_0) \times (P_2 - P_0)\|}$$
$$L_{dir} = \frac{L - P}{\|L - P\|}$$
$$I = \max(0, N \cdot L_{dir})$$

**Parameters:**
* `lightSourceX`: X-axis position of the light source, controlled by a user slider [S2, unofficial].
* `isGradientInterpolation`: Boolean flag enabling smooth gradient shading via sub-voxel intersection estimation [S2, unofficial].
* `BONE_VALUE`: Threshold constant used to distinguish surface voxels from background or non-surface data [S2, unofficial].

**Edge Cases and Pitfalls:**
* **Low Resolution Artifacts:** If the model resolution is insufficient, a single voxel may occupy multiple pixels, causing the dynamic normal estimation to be too specific and revealing the voxel structure (cubes) in the lighting [S1, unofficial].
* **Cube Display:** If the goal is to explicitly display voxels as cubes, the gradient method is inappropriate, and the normal should be chosen from the six possible face normals [S1, unofficial].
* **Degenerate Triangles:** If adjacent pixels sample the same point (e.g., in flat regions or occlusions), the cross product yields a zero vector, requiring a guard clause [G].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def gradient_based_diffuse_shading(u, v, position_texture, light_source_pos, is_gradient_interpolation, bone_value, prev_voxel_depth, ray_origin, ray_direction):
    """
    Computes diffuse shading for a single pixel using gradient-based normal estimation.
    Args:
        u, v: Screen coordinates.
        position_texture: Texture storing 3D world positions of surface intersections.
        light_source_pos: World position of the light source.
        is_gradient_interpolation: Flag to enable sub-voxel interpolation.
        bone_value: Threshold value distinguishing surface from background.
        prev_voxel_depth: Depth of the previous voxel along the ray.
        ray_origin, ray_direction: Ray parameters for interpolation.
    Returns:
        float: Diffuse illumination intensity [0, 1].
    """
    # 1. Sample positions from current and adjacent pixels
    p0 = position_texture.sample(u, v)
    p1 = position_texture.sample(u + 1, v)
    p2 = position_texture.sample(u, v + 1)
    current_z = p0.z

    # 3. Optional Sub-voxel Interpolation
    if is_gradient_interpolation and current_z > 0:
        # [G] Linear interpolation along the ray to find exact surface intersection depth
        t = (bone_value - prev_voxel_depth) / (current_z - prev_voxel_depth)
        exact_z = prev_voxel_depth + t * (current_z - prev_voxel_depth)
        # Recalculate intersection position at exact_z
        p0 = ray_origin + ray_direction * exact_z
        # Recalculate normal using refined p0
        e1 = p1 - p0
        e2 = p2 - p0
        normal_raw = cross(e1, e2)
    else:
        # 2. Estimate Surface Normal
        e1 = p1 - p0
        e2 = p2 - p0
        normal_raw = cross(e1, e2)

    # Guard for degenerate triangles
    norm_len = length(normal_raw)
    if norm_len < 1e-6:
        return 0.0
    normal = normal_raw / norm_len

    # 4. Compute Light Direction
    light_dir_vec = light_source_pos - p0
    light_dir = light_dir_vec / length(light_dir_vec)

    # 5. Calculate Diffuse Illumination
    illumination = dot(normal, light_dir)
    return max(0.0, illumination)
```

## Subtopics

### [Binary Gradient Shading](16370-binary-gradient-shading.md)
Calculates light intensity by approximating normals using 6-connected neighbors in binary data, allowing 5-bit normal encoding and LUT-based lighting. Chose when memory is constrained and data is strictly binary.

## Operating characteristics
* **Time Complexity:** $O(1)$ per pixel, as it involves a constant number of texture lookups and vector operations [G].
* **Memory Complexity:** $O(1)$ additional memory per pixel, as normals are not stored but computed on the fly [G].
* **Measured Performance:**
  * Hardware: NVIDIA GTX 960, AMD R7 240.
  * Resolution: 640×480, 1280×720.
  * Model Size: $256^3$, $1024^3$ voxels.
  * FPS (GTX 960, 640×480, $256^3$): 176.0 [S1, unofficial].
  * FPS (GTX 960, 640×480, $1024^3$): 23.6 [S1, unofficial].
  * FPS (GTX 960, 1280×720, $256^3$): 36.7 [S1, unofficial].
  * FPS (GTX 960, 1280×720, $1024^3$): 116.0 [S1, unofficial].
  * FPS (AMD R7 240, 640×480, $256^3$): 13.2 [S1, unofficial].
  * FPS (AMD R7 240, 640×480, $1024^3$): 38.9 [S1, unofficial].
  * FPS (AMD R7 240, 1280×720, $256^3$): 77.8 [S1, unofficial].
  * FPS (AMD R7 240, 1280×720, $1024^3$): 11.3 [S1, unofficial].
* **Strengths:** No need to store normal maps; dynamic adaptation to surface geometry; simple implementation [S1, S2, unofficial].
* **Limitations:** Sensitive to resolution; can reveal voxel artifacts; less accurate than analytic SDF normals; requires position texture [S1, unofficial].
* **When to use:** Real-time visualization of voxel data where memory is limited and approximate lighting is acceptable [S1, unofficial].
* **When not to use:** High-fidelity rendering requiring smooth, continuous normals; low-resolution models where voxel artifacts are unacceptable [S1, unofficial].

## Background
The method originates from research into efficient voxel rendering techniques that avoid the memory overhead of storing explicit surface normals [S1, unofficial]. It was developed as part of a tree-based structure for volume rendering that does not store surface information during construction, deferring normal approximation to the rendering phase [S1, unofficial]. The approach leverages the spatial coherence of adjacent pixels to estimate the local tangent plane [S1, unofficial].

## Sources
[S1] UNIVERSIDADE FEDERAL DE SANTA CATARINA, https://repositorio.ufsc.br/bitstream/handle/123456789/202673/TCC.pdf?sequence=1&isAllowed=y, fetched 2026-10-24 (unofficial)
[S2] joshcodd/volume-rendering, https://github.com/joshcodd/volume-rendering, fetched 2026-10-26 (unofficial)
