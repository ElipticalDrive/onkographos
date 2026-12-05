# Occupancy Grid Voxelization

Also called: GPU Surface Voxelization, Grid Occupancy Voxelization, Mesh Voxelization into Occupancy Grids, Occupancy grid computation, Scene Discretization to Occupancy Grid, Voxelization from Triangle Mesh, surfaceVoxelize

## Overview
Occupancy Grid Voxelization converts a triangle mesh into a 3D boolean occupancy grid by determining which voxels intersect the mesh surface [S1, unofficial][S3, unofficial][S4, unofficial][S5]. It solves the problem of discretizing continuous geometry into a regular grid for volume rendering or collision detection, ensuring that voxels intersecting the surface are definitely marked as occupied, unlike SDF-derived occupancy which might miss thin surfaces [S4, unofficial].

## How it works
**Inputs and Outputs:**
*   **Input:** A triangle mesh defined by vertices $V$ and faces $F$, and a target voxel grid resolution $(H, W, D)$ or voxel size $s$ [S5].
*   **Output:** A 3D boolean occupancy grid where occupied voxels are marked (e.g., 1 or true) and empty voxels are unmarked (0 or false) [S1, unofficial][S3, unofficial][S5].

**Data Structures:**
*   **Voxel Grid:** A 3D array `voxelData` of dimensions $(H+1) \times (W+1) \times (D+1)$ allocated sequentially [S1, unofficial]. In GPU implementations, this is a flattened array of `uint32_t` Morton codes where the highest bit (bit 31) is set for occupied voxels [S6, unofficial].
*   **Triangle Data:** Flattened array of vertex coordinates $(x, y, z)$ for all triangles [S6, unofficial].

**Steps:**

1.  **Initialize Bounds and Grid:**
    *   Compute the bounding box of the mesh vertices [S1, unofficial]. Initialize bounds $(minX, maxX, minY, maxY, minZ, maxZ)$ to $\pm \infty$ and update by iterating over all vertices [S1, unofficial].
    *   Alternatively, scale the mesh to lie in the range $[0, H] \times [0, W] \times [0, D]$ corresponding to the resolution [S4, unofficial].
    *   Compute voxel size or index spans: $X_{span} = |maxX - minX| / SAMPLE\_RATE$, etc. [S1, unofficial].

2.  **Iterate and Test:**
    *   **CPU Approach (Brute Force):** Iterate over all voxels in the grid [S3, unofficial]. For each voxel, define its bounds $(min, max)$ [S3, unofficial]. Check for intersection with every mesh triangle using a triangle-box intersection algorithm [S3, unofficial][S4, unofficial]. If an intersection occurs, mark the voxel as occupied and break the face loop [S3, unofficial].
    *   **GPU Approach (Triangle-Driven):** Each thread processes triangles in a strided loop [S6, unofficial].
        1.  Extract vertices $v_0, v_1, v_2$ for triangle $t$ [S6, unofficial].
        2.  Compute the world-space bounding box of the triangle [S6, unofficial].
        3.  Convert the bounding box to grid coordinates by dividing by `unitVoxelSize` and clamping to $[0, grid\_max]$ [S6, unofficial].
        4.  Iterate through all voxels in this grid bounding box [S6, unofficial].
        5.  **Plane Test:** Compute the normalized triangle normal $n = (v_1 - v_0) \times (v_2 - v_1)$ [S6, unofficial]. Compute plane test distances $d_1 = n \cdot (c - v_0)$ and $d_2 = n \cdot ((\delta_p - c) - v_0)$ where $c$ is a plane offset vector and $\delta_p$ is `unitVoxelSize` [S6, unofficial]. If $(n \cdot p + d_1) \cdot (n \cdot p + d_2) > 0$ for a voxel corner $p$, the voxel is outside the triangle slab; continue [S6, unofficial].
        6.  **Projection Tests:** Perform separation axis tests for XY, YZ, and ZX planes [S6, unofficial]. If any test fails (dot product + distance < 0), continue [S6, unofficial].
        7.  **Mark Occupancy:** If the voxel passes all tests, encode its coordinates to a Morton code [S6, unofficial]. Atomically write the Morton code with the surface flag (bit 31 set) to the output array to prevent race conditions [S6, unofficial].

3.  **Post-Processing (Optional):**
    *   The resulting grid contains only surface voxels [S4, unofficial]. To obtain a solid volume, a connected components algorithm or flood fill is required [S4, unofficial].

**Pseudocode (CPU Brute Force):**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
class Vec3:
    def __init__(self, x, y, z): self.x, self.y, self.z = x, y, z
    def __sub__(self, o): return Vec3(self.x-o.x, self.y-o.y, self.z-o.z)
    def __add__(self, o): return Vec3(self.x+o.x, self.y+o.y, self.z+o.z)
    def __mul__(self, s): return Vec3(self.x*s, self.y*s, self.z*s)
    def dot(self, o): return self.x*o.x + self.y*o.y + self.z*o.z
    def cross(self, o): return Vec3(self.y*o.z-self.z*o.y, self.z*o.x-self.x*o.z, self.x*o.y-self.y*o.x)
    def length_sq(self): return self.dot(self)
    def normalized(self):
        l = self.length_sq()**0.5
        return Vec3(self.x/l, self.y/l, self.z/l) if l > 0 else Vec3(0,0,0)

def triangle_box_intersection(box_min, box_max, v1, v2, v3):
    """Separating Axis Theorem for triangle vs AABB."""
    e0, e1, e2 = v2-v1, v3-v2, v1-v3
    n = e0.cross(e1).normalized()
    # Test triangle normal
    d1 = n.dot(box_min - v1)
    d2 = n.dot(box_max - v1)
    if min(d1, d2) > 0 or max(d1, d2) < 0: return False
    # Test 3 axes from triangle edges cross box axes
    axes = [e0.cross(Vec3(1,0,0)), e0.cross(Vec3(0,1,0)), e0.cross(Vec3(0,0,1)),
            e1.cross(Vec3(1,0,0)), e1.cross(Vec3(0,1,0)), e1.cross(Vec3(0,0,1)),
            e2.cross(Vec3(1,0,0)), e2.cross(Vec3(0,1,0)), e2.cross(Vec3(0,0,1))]
    for axis in axes:
        axis = axis.normalized()
        p0 = axis.dot(v1)
        p1 = axis.dot(v2)
        p2 = axis.dot(v3)
        min_p, max_p = min(p0, p1, p2), max(p0, p1, p2)
        r = (box_max.x-box_min.x)*abs(axis.x) + (box_max.y-box_min.y)*abs(axis.y) + (box_max.z-box_min.z)*abs(axis.z)
        if min_p > max_p + r or max_p < min_p - r: return False
    return True

def voxelize_mesh(vertices, faces, resolution):
    min_x = min_y = min_z = float('inf')
    max_x = max_y = max_z = float('-inf')
    for v in vertices:
        min_x = min(min_x, v.x); max_x = max(max_x, v.x)
        min_y = min(min_y, v.y); max_y = max(max_y, v.y)
        min_z = min(min_z, v.z); max_z = max(max_z, v.z)
        
    size_x = (max_x - min_x) / resolution.x
    size_y = (max_y - min_y) / resolution.y
    size_z = (max_z - min_z) / resolution.z
    
    grid = [[[False for _ in range(resolution.z + 1)] 
             for _ in range(resolution.y + 1)] 
             for _ in range(resolution.x + 1)]
             
    for x in range(resolution.x):
        for y in range(resolution.y):
            for z in range(resolution.z):
                v_min = Vec3(min_x + x * size_x, min_y + y * size_y, min_z + z * size_z)
                v_max = Vec3(min_x + (x + 1) * size_x, min_y + (y + 1) * size_y, min_z + (z + 1) * size_z)
                
                occupied = False
                for face in faces:
                    v1, v2, v3 = vertices[face[0]], vertices[face[1]], vertices[face[2]]
                    if triangle_box_intersection(v_min, v_max, v1, v2, v3):
                        occupied = True
                        break
                if occupied:
                    grid[x][y][z] = True
    return grid
```

**Parameters:**
*   `SAMPLE_RATE` / `resolution`: Fixed resolution of the voxel grid along each axis (e.g., 32) [S1, unofficial][S4, unofficial].
*   `voxel_size`: Defines the resolution of the voxel grid [S5].
*   `--color`: Boolean flag. When set, preserves original mesh face colors in the occupancy grid (voxels filled with face IDs instead of 0/1) [S4, unofficial].

**Edge Cases and Pitfalls:**
*   **Z-index Misalignment:** Incorrectly using `abs(minY)` instead of `abs(minZ)` in index calculation causes vertical misalignment [S1, unofficial].
*   **Unrendered Layer:** Grid allocation uses `SAMPLE_RATE + 1` dimensions, but rendering loops may iterate strictly less, leaving the outermost layer unrendered [S1, unofficial].
*   **Surface Only:** The method marks only surface voxels [S4, unofficial]. It does not "fill" the interior; a connected components algorithm is required for solid volumes [S4, unofficial].
*   **Atomic Races:** On GPU, `atomicExch` is used to ensure that if multiple threads hit the same voxel, only one writes the flag, preventing race conditions [S6, unofficial].

## Subtopics

### [Color-Preserving Occupancy Voxelization](7557-color-preserving-occupancy-voxelization.md)
This method computes an occupancy grid where voxel values store the index of the first mesh face intersecting the voxel, preserving color information by mapping face indices to voxel values[G]. It differs from [Occupancy Grid Voxelization](6958-occupancy-grid-voxelization.md) by storing face indices instead of binary flags, and from [Adaptive Triangle-to-Voxel Overlap Test](14342-adaptive-triangle-to-voxel-overlap-test.md) by using a fixed parallel iteration over all voxels[G].

### [Adaptive Triangle-to-Voxel Overlap Test](14342-adaptive-triangle-to-voxel-overlap-test.md)
The Adaptive Triangle-to-Voxel Overlap Test is a voxelization algorithm that determines which grid voxels overlap with a mesh triangle by classifying the triangle's axis-aligned bounding box (AABB) thickness into three cases (1D, 2D, or 3D) to optimize the overlap test[G]. It builds on [Occupancy Grid Voxelization](6958-occupancy-grid-voxelization.md) by replacing a naive intersection check with a hierarchical classification that skips geometric tests when the bounding box is thin in multiple dimensions, marking those voxels as fully occupied without further computation[G].

### Tetravoxelization Grid Population
Populates a regular voxel grid by tetravoxelizing input 3D models and mapping binary occupancy results to grid values [S7, unofficial]. It initializes a tetravoxelizer with grid subdivisions, computes voxelization into a temporary OpenGL buffer, and then maps the results to the final grid [S7, unofficial]. If no active voxels are found (empty model or misaligned AABB), it falls back to a naive fill method to prevent empty grids [S7, unofficial].

### Auto-Size Bounding Box Walk
The auto-size path walks the vertex list twice: once to get the bounding box (`getBoundingBox()`) and once for the voxelization loop [S8, unofficial]. This is O(1) memory [S8, unofficial].

### Midpoint Occupancy
A voxel rasterization method where a cell (cube) is considered solid if its center point lies inside the parametric object [S9, unofficial]. It suffers from high aliasing, making it suitable only for small voxels, which Minecraft does not have [S9, unofficial].

### Gaussian-based Occupancy Voxelization
Converts a 3DGS scene into a binary occupancy voxel grid by thresholding voxel opacity, which is calculated by summing contributions from the K-nearest 3D Gaussians to the voxel center [S10, unofficial]. The opacity $d(v)$ for a voxel $v$ is:
$$ d(v) = \sum_{g} \frac{1}{2} \alpha_g \exp\left(-\frac{1}{2} (v - \mu_g)^T \Sigma_g^{-1} (v - \mu_g)\right) $$
where $\alpha_g$ is the opacity of the $g$-th Gaussian, $\mu_g$ is its mean, and $\Sigma_g$ is its covariance matrix [S10, unofficial]. The number of nearest Gaussians $K$ is set to 16, and the opacity threshold for binarization is $1e-6$ [S10, unofficial]. To extend to 2DGS, each flat 2D ellipse is converted into a 3D ellipsoid by computing the third axis as the cross product of the first two axes and setting its length to $1e-5$ [S10, unofficial].

### Per-triangle Column Crossing Voxelization with Prefix XOR
Rasterizes triangles into a voxel grid by tracking column crossings and resolving odd/even occupancy along the z-axis [S11, unofficial]. For each triangle, it computes covered columns, flips one bit per covered column, and applies a prefix XOR operation along the z-dimension to recover the final occupancy bits [S11, unofficial]. It produces byte-identical voxel grids to the original managed (CPU) voxelizer [S11, unofficial].

## Operating characteristics
*   **Time Complexity:** CPU Brute Force runs in $O(V \cdot H \cdot W \cdot D)$, where $V$ is the number of triangles and $H,W,D$ are grid dimensions [S3, unofficial]. GPU Triangle-Driven runs in $O(T \cdot N_{voxels\_in\_bbox})$, where $T$ is the number of triangles and $N_{voxels\_in\_bbox}$ is the average number of voxels in a triangle's bounding box [S6, unofficial].
*   **Memory Complexity:** $O(S^3)$ for fixed resolution grids (e.g., $32^3$) [S1, unofficial], or $O(H \cdot W \cdot D)$ for variable resolution grids [S5][S6, unofficial].
*   **Performance:** GPU implementations using Morton codes and atomic operations are efficient for large meshes and high resolutions [S6, unofficial]. CPU implementations are simpler but slower for high resolutions [S3, unofficial].
*   **Strengths:** Simple to implement; guarantees surface voxels are marked; compatible with standard volume rendering pipelines [S4, unofficial].
*   **Limitations:** Does not fill interior volumes by default; high resolution leads to large memory usage; brute force CPU approach is slow for complex meshes [S4, unofficial][S1, unofficial].
*   **When to Use:** When surface representation is sufficient; when integrating with SDF-based methods that require ground truth occupancy [S4, unofficial]; when using GPU acceleration for real-time voxelization [S6, unofficial].
*   **When Not to Use:** When solid volume is required without post-processing [S4, unofficial]; when memory is extremely constrained and sparse representations (like SVO) are needed [S6, unofficial].

## Background
Occupancy Grid Voxelization is a fundamental technique in computer graphics for converting mesh data into voxel data [S1, unofficial][S4, unofficial][S5]. It has been implemented in various projects, including senior projects on volumetric rendering [S1, unofficial], GPU-based Sparse Voxel Octree construction [S6, unofficial], and mesh processing libraries like Open3D [S5] and David Stutz's mesh-voxelization tool [S4, unofficial]. The method is often used as a preprocessing step for volume rendering, collision detection, and 3D reconstruction [S1, unofficial][S4, unofficial].

## Sources
[S1] Dean904/Senior-Project-Volumetric-Rendering, https://github.com/Dean904/Senior-Project-Volumetric-Rendering, fetched 2026-10-26 (unofficial)
[S2] Dr. TVAM – Inverse Rendering for Tomographic Volumetric Additive Manufacturing, https://github.com/rgl-epfl/drtvam, fetched 2026-10-26 (unofficial)
[S3] Mesh Voxelization - GitHub, https://github.com/davidstutz/mesh-voxelization, fetched 2026-10-26 (unofficial)
[S4] mesh-voxelization/README.md at master, https://github.com/davidstutz/mesh-voxelization/blob/master/README.md, fetched 2026-10-26 (unofficial)
[S5] Voxelization - Open3D 0.19.0 documentation, https://www.open3d.org/docs/release/tutorial/geometry/voxelization.html, fetched 2026-10-28
[S6] GitHub - Alan-Leo-Wong/GPU-SVO, https://github.com/Alan-Leo-Wong/GPU-SVO, fetched 2026-10-29 (unofficial)
[S7] AlfonsoLRz/VoxelFragmentML, https://github.com/AlfonsoLRz/VoxelFragmentML, fetched 2026-10-26 (unofficial)
[S8] FILT: Voxelize Point Cloud, https://github.com/BlueQuartzSoftware/simplnx/pull/1724, fetched 2026-10-27 (unofficial)
[S9] Rasterizing parametric solids in Minecraft voxel space, https://gamedev.stackexchange.com/questions/72122/rasterizing-parametric-solids-in-minecraft-voxel-space, fetched 2026-10-27 (unofficial)
[S10] GSDeformer: Direct Cage-based Deformation for 3D Gaussian Splatting, https://doi.org/10.48550/arXiv.2405.15491, fetched 2026-10-30 (unofficial)
[S11] Add optional CUDA backend to TSMC ARAP volume tracking, https://github.com/open4dfoundation/Open4D/pull/66, fetched 2026-10-26 (unofficial)
