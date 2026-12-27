# Frustum Culling

Also called: View Frustum Culling, Frustum Culling and Visibility Filtering, markVisible

## Overview
Frustum culling removes primitives, volume bricks, or points that lie outside the current camera's view frustum to prevent unnecessary computation and memory transfer [S1][S5, unofficial][S9, unofficial]. It ensures that geometry outside the field of view is not processed [S5, unofficial][S9, unofficial]. Unlike hierarchical methods that operate on aggregated blocks or acceleration structures, standard frustum culling typically tests individual bounding volumes (boxes, spheres) or points directly against the frustum planes [G, S9, unofficial].

## How it works
**Inputs:**
- Camera parameters: View matrix ($V$), Projection matrix ($P$), Near plane distance ($n$), Far plane distance ($f$) [S6, unofficial][S9, unofficial].
- Object data: Positions ($p$), bounding volumes (e.g., bounding boxes, spheres), or spatial blocks [S1][S2, unofficial][S3, unofficial][S9, unofficial].

**Outputs:**
- A boolean mask indicating which objects or points are visible within the frustum [S2, unofficial][S6, unofficial].

**Data Structures:**
- **Frustum Planes:** Six planes (Left, Right, Bottom, Top, Near, Far) derived from the combined projection and view matrices ($VP = P \times V$) [G].
- **Bounding Volumes:** Axis-Aligned Bounding Boxes (AABB) defined by min/max corners, or spheres defined by center and radius [S9, unofficial].

**Steps:**
1. **Extract Frustum Planes:** Compute the six plane equations from the $VP$ matrix [G]. For a plane with normal $\mathbf{n}$ and distance $d$, the equation is $\mathbf{n} \cdot \mathbf{x} + d = 0$ [G]. The planes are extracted from the rows/columns of the $VP$ matrix and normalized to unit length [G].
2. **Test Bounding Volumes:** For each object with a bounding volume (e.g., AABB defined by $\mathbf{c}$ and extents $\mathbf{e}$):
   - Check if the volume intersects any of the six frustum planes [S9, unofficial].
   - If the volume lies entirely on the negative side (outside) of any plane, it is culled [S9, unofficial].
   - For point-based culling (e.g., 3D Gaussian Splatting), transform the point position $p$ into camera space: $p_{cam} = V \times p$. Then project to clip space: $p_{clip} = P \times p_{cam}$ [G]. A point is inside if it satisfies the clip-space bounds [G].
   - For spatial blocks, project the block's corners into screen space, compute the bounding box of these projections, and calculate the Intersection-over-Union (IoU) with the screen area to determine visibility [S4].
3. **Filter Results:** Return a boolean tensor indicating which points or primitives are visible [S2, unofficial][S6, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def mat_mul(A, B):
    """Multiply two 4x4 matrices (row-major)."""
    C = [[0.0]*4 for _ in range(4)]
    for i in range(4):
        for j in range(4):
            for k in range(4):
                C[i][j] += A[i][k] * B[k][j]
    return C

def extract_frustum_planes(vp_matrix):
    """
    Extracts 6 planes from a 4x4 VP matrix.
    Returns list of [A, B, C, D] for plane equation Ax + By + Cz + D = 0.
    Assumes row-major VP matrix M. Planes are normalized.
    """
    planes = []
    # Left:   M[3] + M[0]
    # Right:  M[3] - M[0]
    # Bottom: M[3] + M[1]
    # Top:    M[3] - M[1]
    # Near:   M[3] + M[2]
    # Far:    M[3] - M[2]
    indices = [(3, 0), (3, 0), (3, 1), (3, 1), (3, 2), (3, 2)]
    signs = [1, -1, 1, -1, 1, -1]
    for idx, sign in zip(indices, signs):
        plane = [vp_matrix[idx[0]][k] + sign * vp_matrix[idx[1]][k] for k in range(4)]
        length = (plane[0]**2 + plane[1]**2 + plane[2]**2)**0.5
        planes.append([p / length for p in plane])
    return planes

def point_in_frustum(point, planes):
    """
    Checks if a 3D point is inside the frustum defined by 6 planes.
    Assumes outward-pointing plane normals; dist <= 0 means inside.
    Returns True if inside, False otherwise.
    """
    for plane in planes:
        dist = plane[0]*point[0] + plane[1]*point[1] + plane[2]*point[2] + plane[3]
        if dist > 0:
            return False
    return True

def frustum_cull(positions, view_matrix, proj_matrix):
    """
    Marks visible points based on camera frustum culling.
    Args:
        positions: List of (x, y, z) tuples.
        view_matrix: 4x4 view matrix.
        proj_matrix: 4x4 projection matrix.
    Returns:
        List of booleans indicating visibility.
    """
    vp_matrix = mat_mul(proj_matrix, view_matrix)
    planes = extract_frustum_planes(vp_matrix)
    visible = []
    for p in positions:
        if point_in_frustum(p, planes):
            visible.append(True)
        else:
            visible.append(False)
    return visible
```

**Parameters:**
- **Near/Far Planes:** Defined by camera settings [G]. In some implementations (e.g., wgpu NDC), $z \in [0, 1]$ [S8, unofficial]. In others, standard NDC $[-1, 1]$ is used [G].
- **Tolerance:** Some methods use a relative tolerance $\epsilon$ for depth-based tests to handle mean positions of Gaussian clusters [S12, unofficial].

**Edge Cases and Pitfalls:**
- **Precision:** Incorrect calculation of chunk centers or bounding volumes can cause chunks to disappear when they should be visible [S7, unofficial].
- **Boundary Definitions:** Using spherical boundaries for frustum culling may have visible issues compared to AABBs [S7, unofficial].
- **Mutual Exclusivity:** In some systems, frustum culling cannot be used simultaneously with proximity culling due to implementation conflicts [S7, unofficial].
- **Gaussian Radius:** Gaussians with radius $\le 0$ are often excluded from gradient updates and may be treated as invisible or culled separately [S3, unofficial].

## Subtopics

### [Two-Level Visibility Culling](10213-two-level-visibility-culling.md)
Two-Level Visibility Culling is a hierarchical strategy for large-scale 3D Gaussian Splatting that separates culling into a conservative CPU-side block filter and an exact GPU-side primitive filter. It differs from standard Frustum Culling by operating on aggregated block bounding volumes first to reduce I/O bandwidth, rather than testing every primitive immediately, and builds on [Frustum Culling](8463-frustum-culling.md) for the geometric tests.

### [Frustum Creation and View Culling](21091-frustum-creation-and-view-culling.md)
This method constructs the six planes of a perspective view frustum from camera parameters and performs a strict containment test to determine if an object is visible. It differs from hierarchical culling methods by operating on individual object bounding volumes without acceleration structures [G].

### View Frustum Culling for Segments
An optimization technique to reject segments outside the view frustum early in the rendering pipeline to counteract over-refinement caused by DAG dependencies in tetrahedral meshes [S10]. It detects segments lying outside the frustum and rejects them to prevent unnecessary refinement and reduce mesh size [S10].

### Frustum Culling Helper
A helper class that uses a camera's frustum to cull an octree, visualizing intersecting octants with an InstancedMesh [S11, unofficial]. It constructs a PerspectiveCamera (FOV 20°, aspect 1.77, near 0.5, far 5) and computes the frustum from the projection matrix and world inverse [S11, unofficial]. It iterates through octree nodes, checking intersection with the frustum, and updates instance matrices for visible octants [S11, unofficial].

### Depth-based Visibility Culling
A selection method for error feature aggregation that combines frustum and depth tests to ensure only views observing a token's surface are used [S12, unofficial]. It transforms a token's mean position to camera space, projects it to pixel coordinates, and passes the view if the point is in front of the camera and inside the image bounds [S12, unofficial]. It further samples expected depth and keeps the view if the token's depth is within 15% of the rendered surface depth ($\epsilon=0.15$) [S12, unofficial].

### Hybrid Foveated Rendering with Frustum Cutout
Applies a frustum-shaped cutout to a 3D Gaussian Splatting peripheral model where a foveated path-traced image is displayed [S13]. The cutout prevents incorrect blending with transparent regions in the streamed image [S13]. The foveated region typically covers a 20° field of view [S13].

### Frustum Culling for Instanced Rendering
A CPU-side technique that filters a list of object positions against the camera's frustum to determine visibility before rendering [S14, unofficial]. It iterates through translation vectors, checks if each is inside the frustum using a camera method (e.g., `CheckFrustomView`), and builds a list of visible translation matrices [S14, unofficial]. Note: The method name in some implementations is misspelled as 'FrustomView' [S14, unofficial].

### Out-of-Core View-Dependent Refinement with Sphere Hierarchy
A technique for handling view-dependent refinement by computing a nested sphere hierarchy and using it in place of individual vertex positions to determine visibility [S15]. The sphere hierarchy used for refinement is identical to the one computed for view frustum culling purposes [S15].

## Operating characteristics
- **Time Complexity:** $O(N)$ for testing $N$ primitives against 6 planes [G]. Accelerated by spatial partitioning (octrees, BVH) to reduce the number of primitives tested [S1][S9, unofficial].
- **Memory Complexity:** Minimal overhead for frustum plane storage [G]. Requires storing bounding volumes for each object [S1].
- **Performance:** Essential for preventing rendering of faces behind the camera, which simple occlusion culling does not handle [S5, unofficial]. In hybrid foveated rendering, reprojection and peripheral model rendering take under a millisecond on desktop Linux [S13].
- **Strengths:** Simple to implement, effective for basic visibility, reduces GPU memory bandwidth by preventing download of out-of-view bricks [S1].
- **Limitations:** Accuracy issues can arise from incorrect bounding volume calculations (e.g., chunk centers) [S7, unofficial]. Cannot be easily combined with proximity culling in some implementations [S7, unofficial].

## Background
Frustum culling is a fundamental technique in computer graphics, described in early surveys of visibility algorithms [S9, unofficial]. It is widely used in volume rendering to prevent downloading volume bricks outside the view frustum to GPU memory [S1]. In the context of 3D Gaussian Splatting, it is implemented via CUDA/C++ functions (e.g., `_C.mark_visible`) to filter visible Gaussians [S2, unofficial][S3, unofficial][S6, unofficial]. It is also applied in voxel terrain rendering and segment-based meshing to reject out-of-view geometry early [S5, unofficial][S10].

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
