# Shader Clip Plane Setup

Also called: Clip Plane Uniform Setup, Custom Clip Plane Uniform, Exclusion Plane Clipping

## Overview
A clipping technique using user-defined planes to cut away parts of a volume, enabling the visualization of interior structures by excluding points on the positive side of the plane [S1, unofficial]. It differs from fixed hardware clipping by passing a 4D homogeneous plane equation to a shader as a uniform, allowing dynamic, per-frame updates of the clipping boundary without rebuilding geometry [S2, unofficial].

## How it works
**Inputs and Outputs:**
*   **Input:** A set of active exclusion planes, passed to the shader as a uniform or uniform array [S1, unofficial][S2, unofficial].
*   **Output:** A rendered volume where fragments or voxels on the excluded side of the plane are discarded [S1, unofficial].

**Data Structures:**
The plane is represented as a 4-component vector (often `vec4` in GLSL/HLSL) [S1, unofficial][S3, unofficial].
*   **Format A (Homogeneous/Standard):** `(A, B, C, D)` representing the plane equation $Ax + By + Cz + D = 0$ [S2, unofficial]. The fourth component is defined as $D = -\text{dot}(\text{normal}, \text{point})$ [S1, unofficial].
*   **Format B (Normal/Distance):** `(nx, ny, nz, w)` where $(nx, ny, nz)$ is the plane normal and $w$ is the signed distance from the origin to the plane along that normal [S3, unofficial].

**Numbered Steps:**
1.  **Bind Shader:** Retrieve the uniform location for the clip plane equation (e.g., `clip_eqn`) from the target shader program [S2, unofficial].
2.  **Upload Data:** Pass the 4 components of the plane equation as floats to the uniform [S2, unofficial].
3.  **Shader Evaluation (Per Point/Voxel):**
    *   For each intersection point $p_{\text{world}}$, iterate through all active exclusion planes up to `MAX_EXCLUSION_PLANES` [S1, unofficial].
    *   **Check Condition:**
        *   If using **Format A**: Calculate the dot product of the point (using homogeneous coordinate $w=-1$) and the plane equation [S1, unofficial]. If $\text{dot} > 0$, the point is on the "cut" side [S1, unofficial]. Mark `plane_test_passed = false` and break [S1, unofficial].
        *   If using **Format B**: Calculate $d = \text{dot}(p, \text{vec3}(nx,ny,nz))$ [S3, unofficial]. If $d \ge w$ (or $> w$), the point is outside the valid region [S3, unofficial]. Mark `plane_test_passed = false` and break [S3, unofficial].
    *   If `plane_test_passed` is false, skip the current layer/fragment (continue to next iteration) [S1, unofficial].

**Formulas:**
*   **Format A (Homogeneous):**
    $$ \text{plane} = \text{vec4}(\text{normal}.x, \text{normal}.y, \text{normal}.z, -\text{dot}(\text{normal}, \text{point})) $$
    Discard if $\text{dot}(p_{\text{world}}, \text{plane}) > 0$ [S1, unofficial].
*   **Format B (Normal/Distance):**
    $$ \text{clip\_test} = \text{dot}(p, \text{clippingPlane}_{xyz}) $$
    Discard if $\text{clip\_test} \ge \text{clippingPlane}_w$ [S3, unofficial].

**Parameters:**
*   `clip_eqn`: 4-component float uniform representing the plane equation $(Ax + By + Cz + D = 0)$, passed as `_clip_eqn[0..3]` [S2, unofficial].
*   `MAX_EXCLUSION_PLANES`: Maximum number of planes supported in the shader loop [S1, unofficial].

**Edge Cases and Pitfalls:**
*   **Precision:** Floating-point precision errors near the plane boundary may cause flickering or artifacts. [G] It is common practice to add a small epsilon bias to the comparison or the plane distance to stabilize the boundary.
*   **Normal Direction:** The "positive" side definition depends on the normal direction [S1, unofficial]. The normal must be oriented consistently with the exclusion condition (`dot > 0` for Format A, `dot >= w` for Format B) [S1, unofficial][S3, unofficial].
*   **Early-Out Optimization:** The loop breaks on the first failure, making the order of plane checks irrelevant for correctness but critical for performance when many points are clipped [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def evaluate_clip_planes(points, clip_planes):
    """
    Evaluates clipping planes for a list of points using Format A.
    points: list of (x, y, z) tuples (world space coordinates)
    clip_planes: list of (A, B, C, D) tuples (Format A: [A, B, C, D])
    Returns: list of booleans (True if inside, False if clipped)
    """
    results = []
    for p in points:
        plane_test_passed = True
        for plane in clip_planes:
            # S1: Use homogeneous coordinate w=-1 for the point
            p_homogeneous = (p[0], p[1], p[2], -1.0)
            dot_product = p_homogeneous[0]*plane[0] + p_homogeneous[1]*plane[1] + p_homogeneous[2]*plane[2] + p_homogeneous[3]*plane[3]
            if dot_product > 0.0:
                plane_test_passed = False
                break
        results.append(plane_test_passed)
    return results
```

## Subtopics

### Vector4 Plane Representation
A method to represent a clipping plane using a 4D vector where the first three components (xyz) define the plane's normal vector and the fourth component (w) defines the signed distance from the origin to the plane along that normal [S3, unofficial]. It is simpler than managing three separate planes or using sine/cosine rotations for X and Y axes, allowing rotation in all directions (X, Y, and Z) through a single plane definition [S3, unofficial]. The core check is `dot(point, clippingPlane.xyz) < clippingPlane.w` [S3, unofficial].

## Operating characteristics
*   **Time Complexity:** $O(N \cdot P)$, where $N$ is the number of fragments/voxels processed and $P$ is the number of active exclusion planes [G]. The check is a simple dot product per plane [S1, unofficial].
*   **Memory Complexity:** $O(1)$ additional memory on the GPU for the uniform storage [S2, unofficial].
*   **Performance:** Very fast as it avoids geometry reconstruction. Performance depends on the number of active planes and the cost of the volume ray-marching loop. [G] Early-out in the plane loop helps if many points are clipped.
*   **Strengths:** Dynamic, per-frame updates; no geometry rebuild; works with any volume rendering technique (ray marching, splatting) that supports fragment/voxel discard [S1, unofficial][S2, unofficial].
*   **Limitations:** Requires shader modification or specific uniform support; not all volume rendering engines expose a generic clip plane uniform [S2, unofficial].
*   **When to use:** When interactive, dynamic cropping is needed without the overhead of modifying the underlying volume data structure or geometry [S1, unofficial].

## Background
This method is implemented in point splatting and volume rendering tools to allow dynamic slicing without geometry modification [S2, unofficial]. It is commonly used in scientific visualization frameworks (e.g., Godot volume layers, Three.js extensions) to let users interactively cut away volume parts [S1, unofficial][S3, unofficial].

## Sources
[S1] blackears/godot_volume_layers, https://github.com/blackears/godot_volume_layers, fetched 2026-10-26 (unofficial)
[S2] qqdiguo/CloudRender-PointSplatting, https://github.com/qqdiguo/CloudRender-PointSplatting, fetched 2026-10-28 (unofficial)
[S3] Multiple Angle Clipping in Volume - Questions - three.js forum, https://discourse.threejs.org/t/multiple-angle-clipping-in-volume/9242, fetched 2026-10-29 (unofficial)
