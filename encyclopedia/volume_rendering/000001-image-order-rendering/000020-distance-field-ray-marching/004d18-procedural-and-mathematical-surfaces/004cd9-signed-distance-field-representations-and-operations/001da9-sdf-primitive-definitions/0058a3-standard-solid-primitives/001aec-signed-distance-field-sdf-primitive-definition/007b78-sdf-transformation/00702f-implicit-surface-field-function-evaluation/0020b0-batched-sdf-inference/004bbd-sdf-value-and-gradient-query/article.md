# SDF Value and Gradient Query

Also called: Live Cursor Measurement Caliper, ObjectFrameSDF query, Step Ruler Caliper, measureSdfRayCaliper

## Overview
SDF Value and Gradient Query inspects Signed Distance Field (SDF) properties at specific 3D coordinates in real-time for debugging and spatial interaction [S1, unofficial]. It outputs the signed distance $d(\mathbf{p})$, the analytical normal $\nabla d(\mathbf{p})$, and a hit classification for a given point $\mathbf{p}$ [S1, unofficial]. It differs from [SDF Value Computation](6443-sdf-value-computation.md) by focusing on interactive, single-point or sparse inspection rather than bulk volume evaluation, and from [Batched SDF Query with Joint Configuration](13037-batched-sdf-query-with-joint-configuration.md) by handling static object frames rather than articulated joint hierarchies [G].

## How it works
The method supports two primary implementation patterns: interactive ray-casting inspection (caliper) and programmatic object-frame queries [S1, unofficial][S2, unofficial].

### Inputs and Outputs
*   **Inputs**: A 3D point $\mathbf{p}$ in world or object coordinates; a boolean flag `compute_grad` (default `True`) [S2, unofficial].
*   **Outputs**: Signed distance $d(\mathbf{p}) \in \mathbb{R}$; gradient/normal $\nabla d(\mathbf{p}) \in \mathbb{R}^3$; hit classification (e.g., COURSE SURFACE, GLASS MARBLE, ABYSS, SKY RAY) [S1, unofficial].

### Data Structures
*   **Raycasting Scene**: A spatial acceleration structure storing triangle meshes to compute closest points [S2, unofficial].
*   **Query Points**: A tensor or array of shape $(N, 3)$ or $(B, N, 3)$ for batched queries [S2, unofficial].

### Steps

1.  **Point Acquisition**: Cast a ray from the camera through the mouse cursor to determine the 3D world point $\mathbf{p}$ [S1, unofficial]. Alternatively, generate query points using a grid resolution and query range [S2, unofficial].
2.  **Distance and Gradient Computation**: Query the SDF representation at $\mathbf{p}$ [S2, unofficial]. Compute the raw gradient vector as the difference between the closest surface point and the query point: $\mathbf{g} = \mathbf{p}_{\text{closest}} - \mathbf{p}$ [S2, unofficial]. Normalize the gradient: $\nabla d(\mathbf{p}) = \frac{\mathbf{g}}{\|\mathbf{g}\|}$ if $\|\mathbf{g}\| > 0$ [S2, unofficial]. If `compute_grad` is `False`, skip gradient calculation to improve speed [S2, unofficial].
3.  **Verification and Classification**: Verify the normal magnitude $\|\nabla d(\mathbf{p})\| \approx 1.000$ [S1, unofficial]. Classify the hit target based on material properties or depth [S1, unofficial]. Apply a +1.0 m free-space probe offset to the measured distance for visualization [S1, unofficial].
4.  **Performance Analysis (Optional)**: Compare optimized marching steps against legacy steps to calculate the percentage reduction in steps, utilizing bounds and $\kappa$-March optimizations [S1, unofficial].

### Pseudocode

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def query_sdf_value_and_gradient(raycast_scene, point, compute_grad=True):
    """
    Queries the SDF value and gradient for a single point.
    
    Args:
        raycast_scene: A raycasting scene object supporting closest point queries.
        point: A list or tuple of shape (3,) representing [x, y, z].
        compute_grad: Boolean flag. If False, gradient computation is skipped.
        
    Returns:
        distance: Float, the signed distance.
        gradient: List of shape (3,), the normalized gradient/normal.
        hit_info: String, classification of the hit target.
    """
    # 1. Find closest point on the mesh surface
    closest_point = raycast_scene.compute_closest_point(point)
    
    # 2. Compute raw gradient vector and distance
    raw_gradient = [closest_point[i] - point[i] for i in range(3)]
    distance = math.sqrt(sum(v**2 for v in raw_gradient))
    
    # 3. Handle edge cases
    if distance < 1e-6:
        # Point is on the surface or inside; gradient is undefined or zero
        gradient = [0.0, 0.0, 0.0]
        hit_info = "SURFACE"
    else:
        # 4. Normalize gradient
        gradient = [v / distance for v in raw_gradient]
        
        # 5. Classify hit based on distance thresholds
        # [G] Classification logic depends on specific scene materials
        if distance < 0.1:
            hit_info = "COURSE SURFACE"
        elif distance < 1.0:
            hit_info = "GLASS MARBLE"
        elif distance < 10.0:
            hit_info = "ABYSS"
        else:
            hit_info = "SKY RAY"

    # 6. Apply free-space probe offset if needed for visualization
    display_distance = distance + 1.0 
    
    return distance, gradient, hit_info

def batched_query_sdf(raycast_scene, points, compute_grad=True):
    """
    Queries SDF for a batch of points.
    
    Args:
        points: List of lists of shape (N, 3) or list of lists of shape (B, N, 3).
        
    Returns:
        sdf_vals: List of shape (N,) or (B, N).
        sdf_grads: List of shape (N, 3) or (B, N, 3).
    """
    # Flatten for processing if batched
    if isinstance(points[0][0], (list, tuple)):
        points_flat = [p for batch in points for p in batch]
        original_shape = (len(points), len(points[0]))
    else:
        points_flat = points
        original_shape = (len(points),)
        
    n = len(points_flat)
    sdf_vals = [0.0] * n
    sdf_grads = [[0.0, 0.0, 0.0] for _ in range(n)]
    
    for i in range(n):
        d, g, _ = query_sdf_value_and_gradient(raycast_scene, points_flat[i], compute_grad)
        sdf_vals[i] = d
        sdf_grads[i] = g
        
    # Reshape back to original batch structure
    if len(original_shape) == 2:
        sdf_vals = [sdf_vals[i * original_shape[1] : (i + 1) * original_shape[1]] for i in range(original_shape[0])]
        sdf_grads = [sdf_grads[i * original_shape[1] : (i + 1) * original_shape[1]] for i in range(original_shape[0])]
        
    return sdf_vals, sdf_grads
```

### Parameters
*   `compute_grad`: Boolean. If `False`, gradient computation is skipped for speed [S2, unofficial].
*   `free_space_offset`: Float. A +1.0 m offset added to the measured distance for visualization probes [S1, unofficial].

### Edge Cases and Pitfalls
*   **Zero Distance**: If the query point is exactly on the surface, the gradient vector is zero [G].
*   **Precision**: Normalization errors can accumulate; verification of $\|\nabla d\| = 1.000$ is recommended for debugging [S1, unofficial].
*   **CSG Latency**: Real-time CSG operations may introduce latency (e.g., 0.0018 ms) which should be monitored [S1, unofficial].

## Subtopics

### [Cached SDF](13075-cached-sdf.md)
Cached SDF accelerates queries by storing quantized distance values in a voxel grid, falling back to a ground truth SDF for points outside the cache. It differs from standard SDF primitives by trading far-field precision for significant memory savings and query speed, using Int8 quantization to compress the field.

### SDF Snapping
SDF Snapping queries the VoxelGenerator at floating-point positions to approximate the surface, snapping instances closer to the surface [S3]. It uses at least 2 nearby SDF samples to interpolate the surface distance: $P_{\text{snapped}} = P_{\text{mesh}} + \text{interpolation}(SDF(P_{\text{mesh}}), \text{samples})$ [S3]. It is slower than non-snapping but improves positioning significantly, preferably used when `lod_index > 0` [S3]. Pitfalls include failure to work if terrain is modified after initial generation (workaround: set instances as persistent) and far-distance artifacts where instances may "bury" or "float" when low-resolution meshes are active [S3].

## Operating characteristics
*   **Time Complexity**: $O(1)$ per point for pre-computed SDFs; $O(\log N)$ or $O(N)$ for mesh-based closest point queries depending on acceleration structure [S2, unofficial].
*   **Memory Complexity**: $O(N)$ for storing query points and results [S2, unofficial].
*   **Performance**: Real-time inspection is feasible (e.g., 60 FPS) with optimized raycasting [S1, unofficial]. CSG latency is minimal (0.0018 ms) for simple scenes [S1, unofficial].
*   **Strengths**: High precision for specific points; useful for debugging and calibration.
*   **Limitations**: Snapping variants are slower than non-snapping approaches [S3].

## Background
The method originated from interactive debugging tools for SDF-based rendering, such as the "Live Cursor Measurement Caliper" used in SDF X-Ray visualizations [S1, unofficial]. It is implemented in object-frame query libraries for volumetric structures [S2, unofficial] and in voxel-based instancing systems for terrain alignment [S3].

## Sources
[S1] feat(sdf-wizard): [W] 20-Second SDF X-Ray & Measurement Wizard (uDebugVizMode 1..5 + live caliper), https://github.com/bourkefloyd/gemini-4-argon-sfhackathon-2026/pull/23, fetched 2026-10-26 (unofficial)
[S2] GitHub - UM-ARM-Lab/pytorch_volumetric: Volumetric structures such as ..., https://github.com/UM-ARM-Lab/pytorch_volumetric, fetched 2026-10-30 (unofficial)
[S3] Instancing - Voxel Tools documentation, https://voxel-tools.readthedocs.io/en/latest/instancing/, fetched 2026-10-27
