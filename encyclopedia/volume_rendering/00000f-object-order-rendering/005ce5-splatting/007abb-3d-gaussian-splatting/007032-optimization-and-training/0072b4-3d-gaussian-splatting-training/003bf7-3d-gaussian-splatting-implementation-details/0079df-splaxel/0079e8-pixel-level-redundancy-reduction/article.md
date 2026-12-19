# Pixel-level Redundancy Reduction

Also called: Spatial and Saturation Redundancy Reduction, Pixel Visibility Masking

## Overview
Pixel-level Redundancy Reduction is a technique used in distributed 3D Gaussian Splatting training to eliminate bandwidth waste caused by geometric invisibility and transmittance saturation [S1, unofficial]. It sets itself apart from naive all-gather approaches by dynamically identifying and excluding pixels that do not influence the final image, thereby restricting communication to only the relevant overlapping visible regions [S1, unofficial].

## How it works
**Inputs and Outputs**
*   **Inputs:** Camera view $v$, GPU partition index $m$, cumulative transmittance threshold $\varepsilon$, 3D axis-aligned bounding box (AABB) of the GPU's Gaussian partition, and camera frustum parameters [S1, unofficial].
*   **Outputs:** A set of valid pixel coordinates for rendering and communication, and a reduced bandwidth requirement for the training step [S1, unofficial].

**Data Structures**
*   **Visible Region Map ($\Omega_v^m$):** A 2D boolean map or coordinate list associated with GPU $m$ and view $v$ [S1, unofficial]. It indicates which pixel coordinates are valid for rendering and communication [S1, unofficial]. It is updated dynamically to exclude saturated pixels [S1, unofficial].
*   **Pixel Stream:** A compact 1D array of rendered pixel values (color, depth, etc.) transmitted between GPUs [S1, unofficial].

**Parameters**
*   **$\varepsilon$:** Threshold for transmittance saturation. If the cumulative transmittance along a ray is less than $\varepsilon$, the pixel is considered saturated [S1, unofficial]. The typical value is not explicitly stated in the sources but is implied to be close to 0 [S1, unofficial].

**Steps**
1.  **Identify Spatial Redundancy:** Determine the convex intersection between the camera frustum and the GPU's AABB partition [S1, unofficial]. Project the vertices of this 3D intersection onto the 2D image plane to obtain the initial visible pixel region map $\Omega_v^m$ for GPU $m$ and view $v$ [S1, unofficial].
2.  **Local Rendering:** Each GPU renders only the pixels within its identified visible region $\Omega_v^m$ [S1, unofficial].
3.  **Transmit Pixels:** Send the rendered pixels as compact 1D streams via selective all-to-all communication only to GPUs that share visible regions [S1, unofficial].
4.  **Reconstruct and Compose:** Each GPU reconstructs the received 1D streams into its local 2D overlapping region map using the identified pixel regions to ensure spatial alignment, then performs global composition [S1, unofficial].
5.  **Detect Saturation Redundancy:** During global compositing, evaluate the cumulative transmittance $\prod_{k \leq m} T^k$ along each ray [S1, unofficial]. If the cumulative transmittance is less than a threshold $\varepsilon$, mark the pixel as saturated [S1, unofficial].
6.  **Update Visibility Map:** Remove saturated pixels from the local visible region $\Omega_v^m$ [S1, unofficial]. Skip communication and rendering for these pixels in subsequent iterations of the same view [S1, unofficial].

**Pseudocode**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def compute_convex_intersection(frustum_vertices, aabb_min, aabb_max):
    """Compute convex intersection of a camera frustum and an AABB."""
    intersection = []
    for v in frustum_vertices:
        if aabb_min[0] <= v[0] <= aabb_max[0] and \
           aabb_min[1] <= v[1] <= aabb_max[1] and \
           aabb_min[2] <= v[2] <= aabb_max[2]:
            intersection.append(v)
    # Standard convex polyhedron clipping adds edge-face intersection points
    return intersection

def project_to_image_plane(vertices, intrinsics, width, height):
    """Project 3D vertices to 2D image coordinates using perspective projection."""
    projected = []
    for v in vertices:
        if v[2] <= 0: continue  # Behind camera
        u = intrinsics.fx * (v[0] / v[2]) + intrinsics.cx
        v_coord = intrinsics.fy * (v[1] / v[2]) + intrinsics.cy
        projected.append((u, v_coord))
    return projected

def pixel_level_redundancy_reduction(frustum_vertices, aabb_min, aabb_max, intrinsics, width, height, epsilon):
    """
    Identifies valid pixels for rendering and communication in distributed 3DGS.
    Returns the updated visible region map after saturation filtering.
    """
    # Step 1: Identify Spatial Redundancy
    intersection_vertices = compute_convex_intersection(frustum_vertices, aabb_min, aabb_max)
    projected_2d = project_to_image_plane(intersection_vertices, intrinsics, width, height)
    
    if not projected_2d:
        return set()  # No overlap between frustum and partition
        
    min_u, max_u = int(min(p[0] for p in projected_2d)), int(max(p[0] for p in projected_2d))
    min_v, max_v = int(min(p[1] for p in projected_2d)), int(max(p[1] for p in projected_2d))
    
    # Clamp to image bounds
    min_u, max_u = max(0, min_u), min(width - 1, max_u)
    min_v, max_v = max(0, min_v), min(height - 1, max_v)
    
    visible_region_map = set((x, y) for x in range(min_u, max_u + 1) for y in range(min_v, max_v + 1))
    
    # Steps 2-4: Local rendering, selective all-to-all transmission, reconstruction, and global composition occur here.
    # cumulative_transmittance is an array of shape (height, width) computed during global composition.
    # Formula: cumulative_transmittance[p] = prod_{k <= m} T^k for pixel p.
    
    # Step 5: Detect Saturation Redundancy
    # Step 6: Update Visibility Map
    updated_map = set()
    for pixel in visible_region_map:
        if cumulative_transmittance[pixel] >= epsilon:
            updated_map.add(pixel)
        # Pixels with transmittance < epsilon are removed and skipped in subsequent iterations
            
    return updated_map
```

**Edge Cases and Pitfalls**
*   **Precision:** The threshold $\varepsilon$ must be chosen carefully to balance saturation detection accuracy [S1, unofficial].
*   **Boundaries:** The projection of the 3D intersection onto the 2D plane must handle cases where the intersection is empty (no overlap) or fully contained [G].
*   **Degenerate Input:** If the camera frustum does not intersect the GPU's partition at all, the visible region map should be empty, and no rendering or communication should occur [S1, unofficial].

## Operating characteristics
*   **Time and Memory Complexity:** Not given in the sources.
*   **Measured Performance:** Up to 64% of transmitted pixels are zeros in naive all-gather due to spatial redundancy [S1, unofficial]. Up to 53% of transmitted pixels exhibit transmittance close to zero (saturation redundancy) even after spatial redundancy removal [S1, unofficial].
*   **Strengths:** Significantly reduces bandwidth usage in distributed training [S1, unofficial]. Eliminates unnecessary rendering and communication for invisible or saturated pixels [S1, unofficial].
*   **Limitations:** Requires accurate knowledge of the camera frustum and GPU partition boundaries [S1, unofficial]. Dynamic updates to the visibility map require careful synchronization across GPUs [G].
*   **When to use:** Use in large-scale distributed 3D Gaussian Splatting training where bandwidth is a bottleneck and scene geometry leads to significant spatial and saturation redundancy [S1, unofficial].
*   **When not to use:** Not beneficial for small-scale or single-GPU training where communication overhead is minimal [G].

## Background
Pixel-level Redundancy Reduction was introduced in the Splaxel framework for efficient distributed training of 3D Gaussian Splatting [S1, unofficial]. It addresses the challenge of pixel-level communication redundancy arising from geometric invisibility and transmittance saturation, which are common in large-scale scene reconstruction [S1, unofficial].

## Sources
[S1] Splaxel: Efficient Distributed Training of 3D Gaussian Splatting for Large-scale Scene Reconstruction via Pixel-level Communication, https://doi.org/10.48550/arxiv.2606.18588, fetched 2026-10-26 (unofficial)
