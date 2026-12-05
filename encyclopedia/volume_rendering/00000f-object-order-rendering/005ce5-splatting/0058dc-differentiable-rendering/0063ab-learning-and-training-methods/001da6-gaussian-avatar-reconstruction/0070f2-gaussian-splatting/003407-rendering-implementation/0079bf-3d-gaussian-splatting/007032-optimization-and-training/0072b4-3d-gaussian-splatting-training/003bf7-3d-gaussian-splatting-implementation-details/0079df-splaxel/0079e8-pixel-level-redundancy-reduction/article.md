# Pixel-level Redundancy Reduction

Also called: Spatial and Saturation Redundancy Reduction, Pixel Visibility Masking

## Overview
Pixel-level Redundancy Reduction is a technique used in distributed 3D Gaussian Splatting training to eliminate bandwidth waste caused by geometric invisibility and transmittance saturation [S1, unofficial]. It sets itself apart from naive all-gather approaches by dynamically identifying and excluding pixels that do not influence the final image, thereby restricting communication to only the relevant overlapping visible regions [S1, unofficial].

## How it works
**Inputs and Outputs**
*   **Inputs:** Camera view $v$, GPU partition index $m$, cumulative transmittance threshold $\varepsilon$, 3D axis-aligned bounding box (AABB) of the GPU's Gaussian partition, and camera frustum parameters.
*   **Outputs:** A set of valid pixel coordinates for rendering and communication, and a reduced bandwidth requirement for the training step.

**Data Structures**
*   **Visible Region Map ($\Omega_v^m$):** A 2D boolean map or coordinate list associated with GPU $m$ and view $v$. It indicates which pixel coordinates are valid for rendering and communication. It is updated dynamically to exclude saturated pixels [S1, unofficial].
*   **Pixel Stream:** A compact 1D array of rendered pixel values (color, depth, etc.) transmitted between GPUs.

**Parameters**
*   **$\varepsilon$:** Threshold for transmittance saturation. If the cumulative transmittance along a ray is less than $\varepsilon$, the pixel is considered saturated [S1, unofficial]. The typical value is not explicitly stated in the sources but is implied to be close to 0 [S1, unofficial].

**Steps**
1.  **Identify Spatial Redundancy:** Determine the convex intersection between the camera frustum and the GPU's AABB partition. Project the vertices of this 3D intersection onto the 2D image plane to obtain the initial visible pixel region map $\Omega_v^m$ for GPU $m$ and view $v$ [S1, unofficial].
2.  **Local Rendering:** Each GPU renders only the pixels within its identified visible region $\Omega_v^m$ [S1, unofficial].
3.  **Transmit Pixels:** Send the rendered pixels as compact 1D streams via selective all-to-all communication only to GPUs that share visible regions [S1, unofficial].
4.  **Reconstruct and Compose:** Each GPU reconstructs the received 1D streams into its local 2D overlapping region map using the identified pixel regions to ensure spatial alignment, then performs global composition [S1, unofficial].
5.  **Detect Saturation Redundancy:** During global compositing, evaluate the cumulative transmittance $\prod_{k \leq m} T^k$ along each ray. If the cumulative transmittance is less than a threshold $\varepsilon$, mark the pixel as saturated [S1, unofficial].
6.  **Update Visibility Map:** Remove saturated pixels from the local visible region $\Omega_v^m$. Skip communication and rendering for these pixels in subsequent iterations of the same view [S1, unofficial].

**Pseudocode**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def pixel_level_redundancy_reduction(camera_frustum, gpu_partition_aabb, epsilon):
    """
    Identifies valid pixels for rendering and communication in distributed 3DGS.
    
    Args:
        camera_frustum: Polyhedron defining the camera's view volume.
        gpu_partition_aabb: Axis-aligned bounding box of the current GPU's Gaussian partition.
        epsilon: Threshold for transmittance saturation.
        
    Returns:
        valid_pixels: Set of (x, y) coordinates valid for this GPU and view.
    """
    # Step 1: Identify Spatial Redundancy
    # Compute the convex intersection of the camera frustum and the GPU's AABB.
    # This intersection is a convex polyhedron.
    intersection_polyhedron = compute_convex_intersection(camera_frustum, gpu_partition_aabb)
    
    # Project the vertices of the 3D intersection onto the 2D image plane.
    # This defines the bounding region of visible pixels.
    projected_vertices = project_to_image_plane(intersection_polyhedron.vertices, camera_intrinsics)
    
    # Determine the initial visible pixel region map Omega_v^m.
    # This is a 2D mask or list of coordinates covering the projected area.
    visible_region_map = compute_pixel_region_from_vertices(projected_vertices, image_width, image_height)
    
    return visible_region_map

def update_visibility_after_compositing(rendered_pixels, cumulative_transmittance, visible_region_map, epsilon):
    """
    Updates the visible region map by removing saturated pixels.
    
    Args:
        rendered_pixels: Rendered pixel data including transmittance values.
        cumulative_transmittance: Array of cumulative transmittance values per pixel.
        visible_region_map: Current set of valid pixels.
        epsilon: Threshold for saturation.
        
    Returns:
        updated_visible_region_map: New set of valid pixels excluding saturated ones.
    """
    updated_visible_region_map = set()
    
    for pixel_coord in visible_region_map:
        # Step 5: Detect Saturation Redundancy
        # Evaluate cumulative transmittance along the ray for this pixel.
        # The formula is product of transmittances of preceding partitions: prod_{k <= m} T^k
        current_transmittance = cumulative_transmittance[pixel_coord]
        
        if current_transmittance >= epsilon:
            # Pixel is not saturated, keep it in the valid region
            updated_visible_region_map.add(pixel_coord)
        else:
            # Pixel is saturated (transmittance < epsilon), remove it
            # These pixels will be skipped in subsequent iterations
            pass
            
    return updated_visible_region_map
```

**Edge Cases and Pitfalls**
*   **Precision:** The threshold $\varepsilon$ must be chosen carefully. If too high, valid pixels may be incorrectly marked as saturated, leading to visual artifacts. If too low, saturation redundancy reduction benefits are minimal [S1, unofficial].
*   **Boundaries:** The projection of the 3D intersection onto the 2D plane must handle cases where the intersection is empty (no overlap) or fully contained.
*   **Degenerate Input:** If the camera frustum does not intersect the GPU's partition at all, the visible region map should be empty, and no rendering or communication should occur [S1, unofficial].

## Operating characteristics
*   **Time and Memory Complexity:** The method adds overhead for computing the convex intersection and projecting vertices, but this is negligible compared to the savings in communication and rendering time. The complexity of identifying the visible region is $O(1)$ per view per GPU (constant number of vertices in a frustum/AABB). The complexity of updating the visibility map is $O(N)$ where $N$ is the number of pixels, but this is done during compositing which is already required.
*   **Measured Performance:** Up to 64% of transmitted pixels are zeros in naive all-gather due to spatial redundancy. Up to 53% of transmitted pixels exhibit transmittance close to zero (saturation redundancy) even after spatial redundancy removal [S1, unofficial].
*   **Strengths:** Significantly reduces bandwidth usage in distributed training. Eliminates unnecessary rendering and communication for invisible or saturated pixels.
*   **Limitations:** Requires accurate knowledge of the camera frustum and GPU partition boundaries. Dynamic updates to the visibility map require careful synchronization across GPUs.
*   **When to use:** Use in large-scale distributed 3D Gaussian Splatting training where bandwidth is a bottleneck and scene geometry leads to significant spatial and saturation redundancy.
*   **When not to use:** Not beneficial for small-scale or single-GPU training where communication overhead is minimal.

## Background
Pixel-level Redundancy Reduction was introduced in the Splaxel framework for efficient distributed training of 3D Gaussian Splatting [S1, unofficial]. It addresses the challenge of pixel-level communication redundancy arising from geometric invisibility and transmittance saturation, which are common in large-scale scene reconstruction [S1, unofficial].

## Sources
[S1] Splaxel: Efficient Distributed Training of 3D Gaussian Splatting for Large-scale Scene Reconstruction via Pixel-level Communication, https://doi.org/10.48550/arxiv.2606.18588, fetched 2026-10-26 (unofficial)
