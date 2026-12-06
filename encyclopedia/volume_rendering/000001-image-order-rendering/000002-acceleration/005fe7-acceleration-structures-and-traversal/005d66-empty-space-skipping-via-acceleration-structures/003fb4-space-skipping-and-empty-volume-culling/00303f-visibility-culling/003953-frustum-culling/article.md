# Frustum Culling

Also called: View Frustum Culling, Frustum Culling and Visibility Filtering, markVisible

## Overview
Frustum culling removes volume bricks, primitives, or points that lie outside the camera's view frustum to prevent unnecessary computation and data transfer [S1][S5, S9, unofficial]. It serves as the most basic form of visibility filtering, ensuring that only geometry within the field of view is processed or downloaded to GPU memory [S1][S9, unofficial]. Unlike hierarchical or occlusion-based methods, it operates directly on the geometric relationship between the view volume and object bounding volumes [S21091-frustum-creation-and-view-culling.md].

## How it works
**Inputs:**
- Camera parameters: View matrix ($V$), Projection matrix ($P$), Near plane distance ($n$), Far plane distance ($f$) [S6, S12, unofficial].
- Object representation: A set of bounding volumes (e.g., axis-aligned bounding boxes (AABBs), spheres, or blocks) defined by their center positions and extents/radii [S1, S4][S9, unofficial].
- Optional: Screen resolution ($W, H$) for screen-space variants [S4][S12, unofficial].

**Outputs:**
- A boolean mask or filtered list indicating which objects are visible [S2, S3, S6, S14, unofficial].

**Data Structures:**
- **Bounding Volume:** Typically an AABB defined by min/max coordinates or a sphere defined by center and radius [S1][S9, unofficial]. In 3D Gaussian Splatting (3DGS), points are represented by mean positions ($p$) and radii [S3, S12, unofficial].
- **Visibility Mask:** A boolean tensor or list of indices corresponding to the input objects [S2, S3, S6, S14, unofficial].

**Steps:**

1. **Define Frustum Planes:**
   Construct the six planes of the view frustum (Left, Right, Bottom, Top, Near, Far) from the combined projection-view matrix ($M = P \times V$) [S21091-frustum-creation-and-view-culling.md].
   For a perspective camera, the planes are extracted from the rows of $M$ [S21091-frustum-creation-and-view-culling.md].
   Let the plane equation be $ax + by + cz + d = 0$, where the normal $(a,b,c)$ points inward [S9, unofficial].

2. **Test Bounding Volumes:**
   For each object $i$ with bounding volume $B_i$:
   - **AABB/Sphere Test:** Check if $B_i$ intersects any of the six frustum planes. If the entire volume lies on the negative side of any plane (outside the frustum), mark $i$ as invisible [S1][S9, unofficial].
   - **3DGS Point Test:** For each Gaussian $j$ with mean $p_j$ and radius $r_j$, transform $p_j$ into camera space: $p'_j = V \cdot p_j$. Check if the sphere defined by $p'_j$ and $r_j$ intersects the frustum [S3, S12, unofficial].
   - **Screen-Space IoU Test (Block Variant):** For spatial blocks, project the block's corners into screen space. Compute the bounding box of these projected points. Calculate the Intersection-over-Union (IoU) between this bounding box and the screen area $[0, W] \times [0, H]$. If IoU > 0, mark as visible [S4].

3. **Depth and Visibility Refinement (Optional):**
   - **Near/Far Clipping:** Ensure objects are within $[n, f]$ depth range [S6, unofficial].
   - **Depth Test:** For points passing the frustum test, compare the point's depth $d_{jn}$ against the rendered expected depth $D_n$ at the projected pixel location $u_{jn}$ [S12, unofficial]. Keep the view if $d_{jn} \le (1 + \epsilon) D_n(u_{jn})$, where $\epsilon$ is a tolerance (e.g., 0.15) [S12, unofficial].
   - **Radius Filter:** In 3DGS, explicitly exclude Gaussians with radius $\le 0$ or those culled by the frustum from gradient updates [S3, unofficial].

4. **Output Mask:**
   Return a boolean tensor or list of visible indices [S2, S3, S6, S14, unofficial].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def frustum_cull_aabb(aabbs, view_matrix, proj_matrix, near, far):
    """
    Cull a list of AABBs against the view frustum.
    aabbs: List of dicts with 'min' and 'max' (3D vectors).
    Returns: List of booleans, True if visible.
    """
    # Extract 6 frustum planes from VP matrix
    # Plane equation: ax + by + cz + d = 0, normal points inward
    vp_matrix = multiply_matrices(proj_matrix, view_matrix)
    planes = extract_planes(vp_matrix)
    
    visible = []
    for aabb in aabbs:
        min_pt = aabb['min']
        max_pt = aabb['max']
        
        is_visible = True
        for plane in planes:
            # Check if all corners are outside the plane
            # A corner is outside if plane_normal . corner + d < 0
            # We check the corner most likely to be outside for each plane
            # For a plane with normal (a,b,c), the corner to check is:
            # if a>0: max.x, else: min.x (similarly for y, z)
            
            x = max_pt.x if plane.a > 0 else min_pt.x
            y = max_pt.y if plane.b > 0 else min_pt.y
            z = max_pt.z if plane.c > 0 else min_pt.z
            
            distance = plane.a * x + plane.b * y + plane.c * z + plane.d
            if distance < 0:
                is_visible = False
                break
        
        # Additional check for near/far planes if not included in planes extraction
        # Or ensure the volume is not completely behind the near plane
        if is_visible:
            # Check if the entire volume is behind the near plane
            # Distance from center to near plane? 
            # Simpler: Check if the closest point to camera is behind near plane
            # This depends on specific plane definitions. 
            # Standard plane extraction usually handles near/far correctly.
            pass
            
        visible.append(is_visible)
        
    return visible

def frustum_cull_gaussians(positions, view_matrix, proj_matrix, near, far, width, height):
    """
    Cull 3D Gaussians against the view frustum.
    positions: Tensor of shape (N, 3)
    Returns: Boolean tensor of shape (N,)
    """
    # Transform positions to camera space
    # Assuming homogeneous coordinates handling
    cam_positions = transform_points(positions, view_matrix)
    
    # Project to screen space
    # Clip space coordinates
    clip_positions = transform_points(cam_positions, proj_matrix)
    
    # Perspective divide
    w = clip_positions[:, 3]
    ndc_positions = clip_positions[:, :3] / w.unsqueeze(1)
    
    # Screen space coordinates
    screen_positions = (ndc_positions[:, :2] + 1) * 0.5 * torch.tensor([width, height])
    
    # Check if in front of camera and within screen bounds
    in_front = cam_positions[:, 2] > 0 # Assuming Z is depth
    in_screen = (screen_positions[:, 0] >= 0) & (screen_positions[:, 0] < width) & \
                (screen_positions[:, 1] >= 0) & (screen_positions[:, 1] < height)
    
    # Note: This is a simplified point-in-frustum test. 
    # For Gaussians with radius, a sphere-frustum intersection test is more accurate [S3, S12, unofficial].
    # The 'mark_visible' function in libraries typically handles the radius [S2, S3, S6, unofficial].
    
    return in_front & in_screen
```

**Parameters:**
- **Tolerance ($\epsilon$):** Used in depth-based refinement to account for mean position offsets and depth smoothing. Typical value: 0.15 [S12, unofficial].
- **Field of View (FOV):** Defines the frustum extent. Example: 20° for foveated regions [S11, unofficial][S13].

**Edge Cases and Pitfalls:**
- **Boundary Accuracy:** Incorrect calculation of chunk centers or bounding volumes can cause visible chunks to disappear [S7, unofficial].
- **Spherical vs. Euclidean:** Using spherical boundaries for frustum and Euclidean distance for proximity can lead to conflicts or inaccuracies if not handled carefully [S7, unofficial].
- **Misspelled Methods:** In some implementations, the camera method for frustum checking is misspelled (e.g., `CheckFrustomView` instead of `CheckFrustumView`), requiring careful mapping [S14, unofficial].
- **Radius Zero:** Gaussians with radius $\le 0$ should be excluded from updates even if they pass geometric tests [S3, unofficial].

## Subtopics

### [Two-Level Visibility Culling](10213-two-level-visibility-culling.md)
A hierarchical strategy for large-scale 3D Gaussian Splatting that separates culling into a conservative CPU-side block filter and an exact GPU-side primitive filter [10213-two-level-visibility-culling.md]. It reduces I/O bandwidth by testing aggregated block bounding volumes first, building on [Frustum Culling](8463-frustum-culling.md) for the geometric tests.

### [Frustum Creation and View Culling](21091-frustum-creation-and-view-culling.md)
Constructs the six planes of a perspective view frustum from camera parameters and performs a strict containment test on individual object bounding volumes without acceleration structures [21091-frustum-creation-and-view-culling.md].

### View Frustum Culling for Segments
Rejects segments outside the view frustum early in the rendering pipeline to counteract over-refinement caused by DAG dependencies in tetrahedral meshes [S10].

### Frustum Culling Helper
A helper class that uses a camera's frustum to cull an octree, visualizing intersecting octants with an InstancedMesh. It constructs a PerspectiveCamera (FOV 20°, aspect 1.77, near 0.5, far 5) and computes intersections by checking box bounds against the frustum [S11, unofficial].

### Depth-based Visibility Culling
Selects views for error feature aggregation by combining frustum tests with depth tests. It keeps views where the token's depth is within 15% of the rendered expected depth, handling mean position offsets and depth smoothing [S12, unofficial].

### Hybrid Foveated Rendering with Frustum Cutout
Applies a frustum-shaped cutout (20° FOV) to a peripheral 3DGS model to prevent incorrect blending with transparent regions in the streamed image. Reprojection and peripheral rendering take under a millisecond on desktop Linux [S13].

### Frustum Culling for Instanced Rendering
A CPU-side technique that filters a list of object positions against the camera's frustum before rendering. It iterates through translation vectors, checks visibility via a camera method (note: often misspelled as `CheckFrustomView` in source code), and returns a filtered list of translation matrices for instanced drawing [S14, unofficial].

### Out-of-Core View-Dependent Refinement with Sphere Hierarchy
Computes a nested sphere hierarchy to determine visibility and detail for view-dependent refinement. This hierarchy is identical to the one used for view frustum culling, though it was not fully implemented in the described system [S15].

## Operating characteristics
- **Time Complexity:** $O(N)$ for naive testing of $N$ objects against 6 planes [S1][S9, unofficial]. Can be reduced to $O(\log N)$ or better using hierarchical structures like BVH or Octrees, where nodes outside the frustum are skipped [S1][S9, unofficial].
- **Memory Complexity:** $O(1)$ auxiliary space for the frustum planes. The visibility mask requires $O(N)$ bits/bytes [S2, S6, unofficial].
- **Performance:** Essential for preventing rendering of faces behind the camera, which simple occlusion culling does not handle [S5, unofficial]. In 3DGS, it significantly reduces the number of Gaussians processed for gradient updates [S3, unofficial].
- **Limitations:** Naive culling does not account for occlusion by other objects within the frustum [S9, unofficial]. Accuracy issues may arise from incorrect bounding volume calculations [S7, unofficial].

## Background
Frustum culling is a fundamental technique in computer graphics, originally described in the context of volume visualization and out-of-core rendering [S1][S9, unofficial]. It is widely used in GPU-based large-scale volume visualization to prevent downloading unnecessary bricks [S1], in 3D Gaussian Splatting implementations to filter visible points [S2, S3, S6, unofficial], and in voxel terrain rendering to reduce rendering load [S5, S7, unofficial]. The method is standard in OpenGL and other graphics APIs, often implemented via plane extraction from the projection-view matrix [S9, S21091-frustum-creation-and-view-culling.md, unofficial].

## Sources
[S1] State-of-the-Art in GPU-Based Large-Scale Volume Visualization, https://vcg.seas.harvard.edu/publications/20150513-stateof-the-art-in-gpu-based-large-scale-volume-visualization/paper, fetched 2026-10-24
[S2] Ingyu-Jeong/EGGS, https://github.com/Ingyu-Jeong/EGGS, fetched 2026-10-26 (unofficial)
[S3] Ruyi-Zha/r2_gaussian, https://github.com/Ruyi-Zha/r2_gaussian, fetched 2026-10-26 (unofficial)
[S4] CityGaussian: Real-Time High-Quality Large-Scale Scene Rendering with Gaussians, https://doi.org/10.1007/978-3-031-72640-8_15, fetched 2026-10-26
[S5] Optimising Voxel World Rendering, https://gamedev.stackexchange.com/questions/117398/optimising-voxel-world-rendering, fetched 2026-10-27 (unofficial)
[S6] brownvc/gftorf, https://github.com/brownvc/gftorf, fetched 2026-10-27 (unofficial)
[S7] Shilghter/VoxelTerrain, https://github.com/Shilghter/VoxelTerrain, fetched 2026-10-27 (unofficial)
[S8] T05 — Visible voxel baseline (spall_mesh, spall_render), https://github.com/deranjer/spall/pull/10, fetched 2026-10-27 (unofficial)
[S9] New Techniques for Out-Of-Core Visualization of Large Datasets, https://ctsilva.github.io/thesis/wagner-correa-thesis.pdf, fetched 2026-10-30 (unofficial)
[S10] Segment-based tetrahedral meshing and rendering, https://doi.org/10.1145/1174429.1174507, fetched 2026-11-06
[S11] sparse-octree module, https://github.com/vanruesc/sparse-octree, fetched 2026-10-27 (unofficial)
[S12] FineSplat: Fine Patches, Local Groups, Detailed Splats, https://arxiv.org/abs/2610.25011, fetched 2026-10-29 (unofficial)
[S13] Hybrid Foveated Path Tracing with Peripheral Gaussians for Immersive Anatomy, https://doi.org/10.1109/vr67842.2026.00078, fetched 2026-10-26
[S14] MProgramingUnityCsharp/VoxelCoreEngine, https://github.com/MProgramingUnityCsharp/VoxelCoreEngine, fetched 2026-10-27 (unofficial)
[S15] Out-of-Core Construction and Visualization of Multiresolution Surfaces, https://digital.library.unt.edu/ark:/67531/metadc1406579/?q=multiresolution volume rendering, fetched 2026-10-28
