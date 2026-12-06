# Perspective Voxel-Driven Splatting

Also called: Perspective Splatting

## Overview
Perspective Voxel-Driven Splatting is an object-order volume rendering technique that computes the 2D screen-space footprint of 3D voxels under perspective projection [S1]. It solves the problem of efficiently mapping 3D voxel kernels to the image plane when the projection is non-linear, which prevents the direct use of incremental arithmetic for the polygon-to-screen mapping step [S1]. Unlike orthographic splatting, which allows simple linear scaling, this method explicitly constructs a footprint polygon in object space, projects its vertices to screen space to determine the bounding box, and then uses an incremental scheme to map affected pixels back to the footprint table [S1]. It is distinct from ray-driven approaches by accumulating contributions per-voxel rather than per-pixel [S1].

## How it works
**Inputs:**
*   Voxel center coordinates $v_{x,y,z}$ in object space [S1].
*   Eye point position (camera origin) [S1].
*   Voxel kernel radius or extent parameters [S1]. Typical values are Not given in the sources. [G]

**Outputs:**
*   A rectangular screen-space bounding box ($Ext_{Left}, Ext_{Right}$) defining the region of pixels to update [S1].
*   Incremental parameters for the inner loop to map image pixels to footprint table entries [S1].

**Data Structures:**
*   **Footprint Table:** A 2D texture or array storing precomputed kernel values [S1].
*   **Footprint Polygon:** Defined by four vertices in object space [S1].

**Steps:**

1.  **Coordinate System Fixation:** Fix the coordinate system at the eye point. Compute the vector from the eye to the voxel center: $\vec{c} = \text{eye} - v_{x,y,z}$ [S1].
2.  **Plane Equation:** Compute the plane equation coefficients for the footprint polygon using the normalized center ray $\hat{c} = \frac{\vec{c}}{|\vec{c}|}$ [S1].
3.  **Basis Vectors:** Compute two orthogonal vectors $\mathbf{u}$ and $\mathbf{w}$ lying on the footprint plane. These vectors are chosen such that they project onto the two major axes of the image [S1].
4.  **Vertex Computation:** Compute the spatial $x,y,z$ positions of the four footprint polygon vertices in object space using $\mathbf{u}$ and $\mathbf{w}$ and the voxel's kernel extent [S1].
5.  **Perspective Projection:** Perspectively project the four vertices onto the image plane. This yields the rectangular extent of the footprint image, aligned with the image axes, denoted as $Ext_{Left}$ and $Ext_{Right}$ [S1].
6.  **Incremental Mapping Setup:** Express the intersections of pixel rays with the footprint polygon parametrically. Set up an incremental scheme to relate the image pixels within the bounding box to the texture map entries of the footprint table [S1].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def perspective_voxel_splat(voxel_center, eye_point, kernel_radius, image_dims):
    # Step 1: Fix coordinate system at eye point
    vec = eye_point - voxel_center
    dist = length(vec)
    if dist == 0:
        return None # Degenerate case: voxel at eye point [G]

    # Step 2: Compute plane equation coefficients
    normal = vec / dist

    # Step 3: Compute two orthogonal vectors u and w on the plane
    # Align with image axes as required [G]
    up = [0, 1, 0]
    u = cross(normal, up)
    u_len = length(u)
    if u_len == 0:
        up = [1, 0, 0]
        u = cross(normal, up)
        u_len = length(u)
    u = u / u_len
    w = cross(normal, u)
    u = u * kernel_radius
    w = w * kernel_radius

    # Step 4: Compute spatial positions of the four footprint polygon vertices
    v1 = voxel_center + u + w
    v2 = voxel_center - u + w
    v3 = voxel_center - u - w
    v4 = voxel_center + u - w

    # Step 5: Perspectively project the four vertices onto the image plane
    def project(p):
        p_vec = p - eye_point
        z = p_vec[2]
        if z == 0:
            return [0.0, 0.0]
        scale = 1.0 / z
        return [p_vec[0] * scale, p_vec[1] * scale]

    p1 = project(v1)
    p2 = project(v2)
    p3 = project(v3)
    p4 = project(v4)

    # Determine bounding box in screen space
    min_x = min(p1[0], p2[0], p3[0], p4[0])
    max_x = max(p1[0], p2[0], p3[0], p4[0])
    min_y = min(p1[1], p2[1], p3[1], p4[1])
    max_y = max(p1[1], p2[1], p3[1], p4[1])

    # Step 6: Set up incremental scheme for inner loop
    # The source states that intersections of pixel rays with the footprint polygon
    # are expressed parametrically to set up an incremental scheme [S1].
    # Exact incremental formulas for x and y traversal are derived from these
    # parametric equations and are not explicitly detailed in the source [S1].
    # Standard parametric setup [G]:
    # For each pixel (px, py), compute ray direction, intersect with plane,
    # then map to footprint table coordinates using incremental updates.
    incremental_params = {
        "dx": (max_x - min_x) / image_dims[0],
        "dy": (max_y - min_y) / image_dims[1]
    }

    return {
        "bounding_box": (min_x, min_y, max_x, max_y),
        "incremental_params": incremental_params
    }
```

**Parameters:**
*   **Kernel Radius:** Determines the size of the footprint polygon [S1]. Typical values are Not given in the sources. [G]
*   **Voxel Culling Threshold:** Voxels can be culled if their projected footprint is outside the view frustum or too small to affect any pixel, reducing the $O(N)$ cost [S1].

**Edge Cases and Pitfalls:**
*   **Position Indexing Error:** The footprint polygon is orthogonal to the center ray, but other rays (e.g., $r'$) intersect it at an angle $\alpha$. This causes a position indexing error in the lookup table given by $dr' - dr = dr(1 - \cos\alpha)$ [S1]. This error is small unless voxels are close to the image plane and viewed at large angles [S1].
*   **Non-Linearity:** The perspective transform is non-linear, so incremental arithmetic cannot be used for mapping the footprint polygon to the image plane. This requires explicit projection of vertices [S1].
*   **Degenerate Input:** If the voxel center coincides with the eye point, the center ray is undefined. This must be handled as a degenerate case [G].

## Operating characteristics
*   **Time Complexity:** Mapping the footprint polygon to the image plane is $O(N)$ and the mapping operation footprint image to footprint table is $O(n)$ for each voxel [S1]. The computational effort to map a footprint polygon onto the screen and to set up the incremental mapping of the pixels into the footprint table is quite large: Almost 100 multiplications, additions, and divisions, and two square root operations are necessary [S1]. The source also reports about 10 additions and multiplications in the outer loop and 7 such operations in the inner loop, indicating a discrepancy in the reported operation counts [S1]. The inner loop requires 10 additions, multiplications, and divisions, and is therefore still reasonably fast [S1]. Two divisions per pixel are required for the mapping operation [S1].
*   **Memory Complexity:** Requires storage for the footprint table and the voxel data [S1]. No significant additional memory per voxel is needed beyond the incremental parameters [S1].
*   **Measured Performance:** Perspective splatting is approximately 4 times more expensive than orthographic splatting when using X-ray type summation rendering [S1].
*   **Strengths:** Efficient inner loop due to incremental arithmetic for pixel-to-table mapping. Accurately projects the footprint polygon under perspective transform [S1].
*   **Limitations:** High cost for the outer loop (polygon projection). Accuracy degrades for voxels near the image plane viewed at large angles due to the orientation difference error [S1].
*   **When to Use:** When perspective projection is required and performance is critical, and voxels can be effectively culled [S1].
*   **When Not to Use:** When orthographic projection is sufficient, or when high accuracy is required for voxels near the image plane at extreme viewing angles [S1].

## Background
Perspective Voxel-Driven Splatting was introduced in the context of fast perspective volume rendering [S1]. It addresses the limitations of orthographic splatting in perspective views by explicitly handling the non-linear projection of the footprint polygon [S1]. The method builds on the principles of voxel-driven rendering, where contributions are accumulated per-voxel, but adapts the footprint calculation to perspective geometry [S1].

## Sources
[S1] Fast perspective volume rendering with splatting by utilizing a ray-driven approach, https://doi.org/10.5555/244979.245004, fetched 2026-11-01
