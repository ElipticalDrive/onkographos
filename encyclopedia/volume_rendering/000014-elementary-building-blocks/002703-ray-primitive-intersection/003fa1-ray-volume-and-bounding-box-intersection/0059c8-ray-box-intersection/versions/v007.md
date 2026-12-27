# Ray-box intersection

Also called: Slab Test, Slab Method, Smits' method, Smits' Ray-Box, Slab intersection, Slab intersection test

## Overview

The Ray-box intersection method (commonly known as the Slab Test) computes the parametric entry ($t_{near}$) and exit ($t_{far}$) distances of a ray intersecting an Axis-Aligned Bounding Box (AABB) [S2, S3, S64, unofficial]. It solves the problem of efficiently determining the valid traversal interval for volume rendering or ray marching, allowing the renderer to clip rays that miss the volume entirely or to limit sampling to the interior of the bounding box [S1, S5, S64, unofficial]. Unlike [Ray-Volume Intersection (Face Distance Method)](2381-ray-volume-intersection-face-distance-method.md), which computes distances to individual voxel faces during traversal, or [Ray-Image Frame Intersection](7630-ray-image-frame-intersection.md), which handles 2D screen bounds, this method operates on a 3D volumetric primitive [G].

## How it works

**Inputs and Outputs**
*   **Input**: Ray origin $\mathbf{o} = (o_x, o_y, o_z)$, ray direction $\mathbf{d} = (d_x, d_y, d_z)$, AABB minimum corner $\mathbf{b}_{min} = (b_{min,x}, b_{min,y}, b_{min,z})$, AABB maximum corner $\mathbf{b}_{max} = (b_{max,x}, b_{max,y}, b_{max,z})$ [S64, S66, unofficial].
*   **Output**: Boolean intersection status, and if true, the interval $[t_{near}, t_{far}]$ where $t_{near}$ is the entry distance and $t_{far}$ is the exit distance along the ray [S2, S3, unofficial].

**Data Structures**
*   **Ray**: Defined by origin $\mathbf{o}$ and direction $\mathbf{d}$ [G]. The direction is typically normalized but does not strictly need to be for the intersection test itself, provided $t$ is interpreted as a parameter [S8, unofficial].
*   **AABB**: Defined by two 3D vectors, $\mathbf{b}_{min}$ and $\mathbf{b}_{max}$, representing the minimum and maximum coordinates along each axis [S64, unofficial][S72]. The box is the intersection of three slabs, one for each axis [S68].

**Precomputation**
To optimize performance, the inverse of the ray direction is precomputed to replace division with multiplication [S8, S12, S76, unofficial]:
$$ \mathbf{r}_d = \left( \frac{1}{d_x}, \frac{1}{d_y}, \frac{1}{d_z} \right) $$
If a direction component $d_i$ is zero, the inverse direction component $\mathbf{r}_{d,i}$ is set to infinity to handle parallel rays without branching [S47, S61, S77, unofficial]. Some implementations add a small epsilon to the direction before inversion to avoid division by zero [S20, S34, S50, unofficial].

**Algorithm Steps**
1.  Initialize $t_{near} = -\infty$ and $t_{far} = +\infty$ [S2, S3, unofficial][S65][S67, unofficial].
2.  For each axis $i \in \{x, y, z\}$:
    a.  Compute the intersection parameters with the two planes defining the slab for axis $i$:
        $$ t_{i1} = (b_{min,i} - o_i) \cdot r_{d,i} $$
        $$ t_{i2} = (b_{max,i} - o_i) \cdot r_{d,i} $$
        [S12, S47, S64, S70, unofficial]
    b.  Ensure $t_{i1} \le t_{i2}$. If $t_{i1} > t_{i2}$, swap them. This effectively swaps the min and max bounds if the ray direction component is negative [S2, S6, S10, unofficial][S74].
    c.  Update the global intersection interval:
        $$ t_{near} = \max(t_{near}, t_{i1}) $$
        $$ t_{far} = \min(t_{far}, t_{i2}) $$
        [S2, S12, S47, S69, S70, unofficial]
    d.  **Early Exit**: If $t_{near} > t_{far}$, the ray misses the box along this axis (or a previous axis), and the function returns false [S2, S6, S10, unofficial].
3.  **Parallel Ray Check**: If any direction component $d_i$ is zero, the ray is parallel to the slab planes for that axis [S64, unofficial]. The algorithm must verify that the ray origin lies within the slab bounds $[b_{min,i}, b_{max,i}]$ for that axis [S3, unofficial]. If the origin is outside the bounds for that axis, the ray misses the box [S2, S6, S26, unofficial].
4.  **Final Validation**:
    a.  If $t_{far} < 0$, the entire intersection interval is behind the ray origin; return false [S2, S6, S10, unofficial].
    b.  If $t_{near} < 0$ and $t_{far} \ge 0$, the ray origin is inside the box [S73, unofficial].
    c.  Return true with interval $[t_{near}, t_{far}]$ [S2, S3, unofficial].

**Pseudocode**
```python
def ray_box_intersection(ray_origin, ray_direction, box_min, box_max):
    """
    Computes the intersection interval [t_near, t_far] of a ray with an AABB.
    
    Args:
        ray_origin: tuple (ox, oy, oz)
        ray_direction: tuple (dx, dy, dz)
        box_min: tuple (xmin, ymin, zmin)
        box_max: tuple (xmax, ymax, zmax)
        
    Returns:
        (True, t_near, t_far) if intersecting, (False, None, None) otherwise.
    """
    EPS = 1e-6
    inv_dir = []
    for d in ray_direction:
        if abs(d) < EPS:
            inv_dir.append(float('inf'))
        else:
            inv_dir.append(1.0 / d)
            
    rx, ry, rz = inv_dir
    ox, oy, oz = ray_origin
    xmin, ymin, zmin = box_min
    xmax, ymax, zmax = box_max
    
    t_near = -float('inf')
    t_far = float('inf')
    
    # Process X axis
    if abs(rx) < EPS:
        if ox < xmin or ox > xmax: return (False, None, None)
        t1, t2 = -float('inf'), float('inf')
    else:
        t1 = (xmin - ox) * rx
        t2 = (xmax - ox) * rx
        if t1 > t2: t1, t2 = t2, t1
    t_near = max(t_near, t1)
    t_far = min(t_far, t2)
    if t_near > t_far: return (False, None, None)
        
    # Process Y axis
    if abs(ry) < EPS:
        if oy < ymin or oy > ymax: return (False, None, None)
        t1, t2 = -float('inf'), float('inf')
    else:
        t1 = (ymin - oy) * ry
        t2 = (ymax - oy) * ry
        if t1 > t2: t1, t2 = t2, t1
    t_near = max(t_near, t1)
    t_far = min(t_far, t2)
    if t_near > t_far: return (False, None, None)
        
    # Process Z axis
    if abs(rz) < EPS:
        if oz < zmin or oz > zmax: return (False, None, None)
        t1, t2 = -float('inf'), float('inf')
    else:
        t1 = (zmin - oz) * rz
        t2 = (zmax - oz) * rz
        if t1 > t2: t1, t2 = t2, t1
    t_near = max(t_near, t1)
    t_far = min(t_far, t2)
    if t_near > t_far: return (False, None, None)
        
    # Check if intersection is behind the ray origin
    if t_far < 0:
        return (False, None, None)
        
    # If t_near is negative, the ray starts inside the box
    # Clamp to 0 if only forward intersections are desired
    if t_near < 0:
        t_near = 0
        
    return (True, t_near, t_far)
```

**Parameters**
*   **Epsilon**: A small value (e.g., $1.0 \times 10^{-6}$) used to detect near-zero direction components and avoid division by zero [S2, S26, S32, unofficial].
*   **Infinity**: Represented by `float('inf')` or `-log(0)` for compiler compatibility [S47, S67, S80, unofficial].

**Edge Cases and Pitfalls**
*   **Parallel Rays**: If $d_i = 0$, the ray is parallel to the slab planes [S64, unofficial]. The logic $t_{near} = \max(t_{near}, t_{i1})$ and $t_{far} = \min(t_{far}, t_{i2})$ must correctly handle the case where the ray origin is outside the slab bounds [S2, S6, S26, unofficial]. Explicit bounds checking is required when the inverse direction is infinite.
*   **Ray Origin Inside Box**: If the ray starts inside the box, $t_{near}$ will be negative [S73, unofficial]. The algorithm itself handles the 'inside' case explicitly by returning the negative $t_{near}$ value to indicate entry from inside, rather than requiring the caller to decide [S4, S10, S43, unofficial].
*   **Precision**: Floating-point errors can cause rays that should graze the box to miss or vice versa. Adding a small epsilon to the final distance or expanding the box bounds slightly can mitigate this [S4, S32, S40, unofficial].
*   **Degenerate Boxes**: If $b_{min,i} = b_{max,i}$, the box is degenerate in that dimension [S60, unofficial]. The algorithm should still work, treating it as a plane or line, but care must be taken with the intersection logic [G].

## Subtopics

### [Ray-Box Intersection via OpenGL Geometry Shaders](1768-ray-box-intersection-via-opengl-geometry-shaders.md)
This method computes the 3D entry and exit points of view rays intersecting a volume's bounding box by rasterizing the box geometry to textures, thereby avoiding procedural intersection calculations in the fragment shader. It leverages the GPU's parallel rasterization pipeline to generate ray setup data as a byproduct of rendering a simple color cube. Unlike analytical ray-box intersection tests, it relies on face culling and depth testing to separate front and back intersections across two rendering passes.

### [Plane-AABB Overlap Test](1783-plane-aabb-overlap-test.md)
The Plane-AABB Overlap Test determines whether an Axis-Aligned Bounding Box (AABB) intersects with a plane defined by a normal vector and a distance (or a point). It solves the problem of culling voxels or geometry that lie entirely on one side of a cutting plane, which is essential for efficient voxelization and volume rendering clipping [G]. It differs from [Ray-box intersection](8356-ray-box-intersection.md) by testing a static infinite plane against a box rather than a finite ray, and from [Triangle-AABB Intersection (Separating Axis Theorem)](2050-triangle-aabb-intersection-separating-axis-theorem.md) by operating in 3D space with axis-aligned constraints rather than arbitrary triangle orientations [G].

### [AABB Culling](1789-aabb-culling.md)
AABB Culling determines if a box defined by 8 vertices is completely outside a viewing box along any axis, returning false if culled and true otherwise. It serves as a view-dependent pre-processing step to filter out primitives that do not intersect the camera viewport. Unlike Ray-box intersection, which computes precise entry and exit distances for intersection testing, this method performs a binary containment check to reject objects early. It differs from [Bounding Box Culling](1806-bounding-box-culling.md) by operating on static 3D axis-aligned boxes rather than projected 2D Gaussian footprints.

### [Triangle-AABB Intersection (Separating Axis Theorem)](2050-triangle-aabb-intersection-separating-axis-theorem.md)
The Triangle-AABB Intersection (Separating Axis Theorem) is a geometric primitive test that determines whether a triangle overlaps with an Axis-Aligned Bounding Box (AABB) by checking for separation along 13 candidate axes. It is primarily used for frustum culling, spatial partitioning, and conservative surface voxelization to ensure gap-free coverage by marking any voxel partially or merely touched by a triangle. Unlike the sibling [Triangle / Box Overlap Test (Conservative 26/6-separating)](3528-triangle-box-overlap-test-conservative-26-6-separating.md), which reduces the problem to plane overlap and 2D projection checks requiring fewer instructions, this SAT method tests 13 axes (3 box face normals, 1 triangle normal, and 9 cross products of triangle edges and box axes) to guarantee exact overlap detection without false positives.

### [AABB Collision Detection](2052-aabb-collision-detection.md)
AABB Collision Detection is a movement resolution method that checks a player or camera's next position on each axis independently to allow sliding along walls, preventing the entity from getting stuck. It serves as the fundamental collision detection primitive for voxel engines, distinct from ray-based traversal methods by checking discrete cell occupancy rather than continuous ray intersection.

### [Raycasting Model Matrix & AABB Planes](2607-raycasting-model-matrix-aabb-planes.md)
This method computes a model matrix and axis-aligned bounding box (AABB) intercepts for ray-box intersection in volume raycasting. It prepares the geometric state by normalizing the volume's physical dimensions to a unit extent and calculating the specific plane offsets required for the slab test.

### [2D Axis-Aligned Bounding Box (AABB) Intersection](4027-2d-axis-aligned-bounding-box-aabb-intersection.md)
This method determines whether two 2D axis-aligned rectangles overlap in space. It solves the problem of spatial culling and collision detection in 2D graphics by checking for separation along the X and Y axes [G]. It is distinguished from its parent [Ray-box intersection](8356-ray-box-intersection.md) by operating on two static bounding volumes rather than a ray and a volume, and from [Two-stage Accurate Intersection Test (TAIT)](15038-two-stage-accurate-intersection-test-tait.md) by using a simple overlap test rather than a two-stage approximation for projected Gaussians.

### [AABB Representation (Min/Max)](6310-aabb-representation-min-max.md)
The AABB Representation (Min/Max) is a data structure that defines an axis-aligned bounding box using the minimum and maximum coordinate values along each of the three spatial axes. It serves as the fundamental geometric primitive for spatial acceleration in ray tracing and voxel-based procedural generation, representing the box as the intersection of three orthogonal slabs. It is preferred over point-plus-dimensions (centroid + size) representations because computing the bounding box enclosing two other boxes is trivial, requiring only component-wise min/max operations rather than extra arithmetic.

### [Ray-AABB Intersection (Slab/Min-Max)](6548-ray-aabb-intersection-slab-min-max.md)
The Slab/Min-Max method computes the intersection interval $[t_{min}, t_{max}]$ of a ray with an Axis-Aligned Bounding Box (AABB) by evaluating the ray against the box's six defining planes (slabs). It solves the problem of efficiently culling rays that miss a volume primitive or defining the valid traversal range for ray marching.

### Annulus Box Bounds Conversion
Converts an inner bounding box to a list of bounds relative to an enclosing box [S39, unofficial]. It initializes a counter, loops through dimensions to count bounds, allocates an array of `ANNorthHalfSpace` structs (containing dimension index, cutting value, and sign), and populates it by comparing inner box limits to the enclosing box limits [S39, unofficial].

### Ray-box intersection with Divide & Conquer
A method to calculate volume/ray intersection for every pixel using a divide and conquer approach, reducing the problem to intersecting the ray with every slab in the volume [S83]. It applies the divide and conquer strategy to intersect the ray with the bounding box, deducing the intersection with the box to the intersection with every slab in the volume [S83].

## Operating characteristics

*   **Time Complexity**: $O(1)$ per ray-box test, involving a constant number of arithmetic operations (6 subtractions, 6 multiplications, 6 comparisons, 2 max/min operations per axis) [S8, S12, S64, unofficial].
*   **Memory Complexity**: $O(1)$, requiring only a few temporary variables for $t_{near}$, $t_{far}$, and inverse direction [S8, S12, unofficial].
*   **Measured Performance**: The slab method is highly efficient and is the standard for ray-AABB intersection in real-time rendering and volume raycasting [S8, S64, unofficial]. Precomputing the inverse direction reduces computational cost by replacing division with multiplication, which is significantly faster on most hardware [S8, S76, unofficial].
*   **Scaling**: The method scales linearly with the number of rays, making it suitable for parallel execution on GPUs where each thread processes one or more rays [G].
*   **Strengths**: Simple to implement, branchless variants exist for SIMD/GPU optimization, handles parallel rays robustly, and provides exact intersection intervals [S8, S67, unofficial][S74].
*   **Limitations**: Requires precomputation of inverse direction. Precision issues can arise for rays grazing the box boundaries or starting exactly on the box surface [S4, S32, S40, unofficial].
*   **When to Use**: When precise entry and exit distances are needed for volume traversal, ray marching, or culling [S1, S5, S64, unofficial].
*   **When Not to Use**: When only binary containment is needed (use [AABB Culling](1789-aabb-culling.md)) or when dealing with oriented bounding boxes (use [Point-in-OBB Inclusion Test](18956-point-in-obb-inclusion-test.md)) [G].

## Background

The Ray-box intersection method is based on the geometric principle that an AABB is the intersection of three slabs (pairs of parallel planes) [S68][S70, unofficial]. It is widely used in modern volume rendering engines, voxel raycasters, and real-time graphics applications [S1, S8, S11, unofficial].

## Sources

[S1] Volume Rendering Based On 3D Voxel Grids, https://scratchapixel.com/lessons/3d-basic-rendering/volume-rendering-for-developers/volume-rendering-voxel-grids.html, fetched 2026-10-24 (unofficial)
[S2] hectorpiteau/sparse-voxels, https://github.com/hectorpiteau/sparse-voxels, fetched 2026-10-24 (unofficial)
[S3] Noah-Everett/Fast-Voxel-Traversal-Python, https://github.com/Noah-Everett/Fast-Voxel-Traversal-Python, fetched 2026-10-24 (unofficial)
[S4] newDINO/voxel_ray_demo, https://github.com/newDINO/voxel_ray_demo, fetched 2026-10-24 (unofficial)
[S5] Forceflow/cpu_voxel_raycaster, https://github.com/Forceflow/cpu_voxel_raycaster, fetched 2026-10-24 (unofficial)
[S6] RMonica/basic_next_best_view, https://github.com/RMonica/basic_next_best_view, fetched 2026-10-24 (unofficial)
[S7] Nelarius/vxray, https://github.com/Nelarius/vxray, fetched 2026-10-24 (unofficial)
[S8] This Tiny Algorithm Can Render BILLIONS of Voxels in Real Time, https://www.youtube.com/watch?v=ztkh1r1ioZo, fetched 2026-10-25 (unofficial)
[S9] Raycasting-basiertes Voxelrendering, https://serwiss.bib.hs-hannover.de/frontdoor/index/index/docId/2250, fetched 2026-10-25 (unofficial)
[S10] Estudio de la compresión y la eficiencia del Sparse Voxel Octree en el cálculo de la Iluminación Global, https://hdl.handle.net/2117/445971, fetched 2026-10-26 (unofficial)
[S11] GPU-Based Volume Ray-Casting with Advanced Illumination, https://doi.org/10.2312/egt.20091069, fetched 2026-10-26 (unofficial)
[S12] nphyx/voctopus, https://github.com/nphyx/voctopus, fetched 2026-10-26 (unofficial)
[S13] Dean904/Senior-Project-Volumetric-Rendering, https://github.com/Dean904/Senior-Project-Volumetric-Rendering, fetched 2026-10-26 (unofficial)
[S14] Volume Raycasting mit OpenCL, https://arxiv.org/abs/1609.01317v1, fetched 2026-10-26 (unofficial)
[S15] taylor2nerf/taylor-nerf, https://github.com/taylor2nerf/taylor-nerf, fetched 2026-10-26 (unofficial)
[S16] AlfonsoLRz/VoxelFragmentML, https://github.com/AlfonsoLRz/VoxelFragmentML, fetched 2026-10-26 (unofficial)
[S17] Show HN: Volume rendering 3D data in Three.js and GLSL, https://github.com/SuboptimalEng/volume-rendering, fetched 2026-10-26 (unofficial)
[S18] kkhese/Volume-Rendering, https://github.com/kkhese/Volume-Rendering, fetched 2026-10-26 (unofficial)
[S19] xwghua/clearvolume-plus, https://github.com/xwghua/clearvolume-plus, fetched 2026-10-26 (unofficial)
[S20] jaanonim/volume-rendering, https://github.com/jaanonim/volume-rendering, fetched 2026-10-26 (unofficial)
[S21] pengliu916/DynamicVolumeRayCasting, https://github.com/pengliu916/DynamicVolumeRayCasting, fetched 2026-10-26 (unofficial)
[S22] thoniorf/volumeraycasting, https://github.com/thoniorf/volumeraycasting, fetched 2026-10-26 (unofficial)
[S23] Rintarooo/volume_rendering_plot, https://github.com/Rintarooo/volume_rendering_plot, fetched 2026-10-26 (unofficial)
[S24] ShashwatC/Ray, https://github.com/ShashwatC/Ray, fetched 2026-10-26 (unofficial)
[S25] examachine/promptspace, https://github.com/examachine/promptspace, fetched 2026-10-26 (unofficial)
[S26] TakTikFR/Volumetric-Path-Tracing, https://github.com/TakTikFR/Volumetric-Path-Tracing, fetched 2026-10-26 (unofficial)
[S27] hexhowells/GoTracer, https://github.com/hexhowells/GoTracer, fetched 2026-10-26 (unofficial)
[S28] autonomousvision/sdfstudio, https://github.com/autonomousvision/sdfstudio, fetched 2026-10-26 (unofficial)
[S29] nerfstudio-project/nerfacc, https://github.com/nerfstudio-project/nerfacc, fetched 2026-10-26 (unofficial)
[S30] kwea123/ngp_pl, https://github.com/kwea123/ngp_pl, fetched 2026-10-26 (unofficial)
[S31] Fictionarry/ER-NeRF, https://github.com/Fictionarry/ER-NeRF, fetched 2026-10-26 (unofficial)
[S32] indira654/implementing-basic-X-Ray-and-MIP-volume-rendering-using-ray-casting, https://github.com/indira654/implementing-basic-X-Ray-and-MIP-volume-rendering-using-ray-casting, fetched 2026-10-26 (unofficial)
[S33] Southparketeer/SLAM-Large-Dense-Scene-Real-Time-3D-Reconstruction, https://github.com/Southparketeer/SLAM-Large-Dense-Scene-Real-Time-3D-Reconstruction, fetched 2026-10-26 (unofficial)
[S34] vulekhanh/VolumeRendering, https://github.com/vulekhanh/VolumeRendering, fetched 2026-10-26 (unofficial)
[S35] tzhazuma/Fluid_simulation, https://github.com/tzhazuma/Fluid_simulation, fetched 2026-10-26 (unofficial)
[S36] KaanAres10/Volume-Rendering, https://github.com/KaanAres10/Volume-Rendering, fetched 2026-10-26 (unofficial)
[S37] Masdaofdisasda/Vis1_Direct_Volume_Rendering_2022W, https://github.com/Masdaofdisasda/Vis1_Direct_Volume_Rendering_2022W, fetched 2026-10-26 (unofficial)
[S38] CS247-KAUST/Bonus_Assignment, https://github.com/CS247-KAUST/Bonus_Assignment, fetched 2026-10-26 (unofficial)
[S39] bouguerra-khalil/DualContouring-3DRendring, https://github.com/bouguerra-khalil/DualContouring-3DRendring, fetched 2026-10-26 (unofficial)
[S40] GitHub - narnia-ai-mason/iso-surface-rendering: Robust iso-surface ..., https://github.com/narnia-ai-mason/iso-surface-rendering, fetched 2026-10-26 (unofficial)
[S42] szat/Jax-Volumetric-Renderer, https://github.com/szat/Jax-Volumetric-Renderer, fetched 2026-10-27 (unofficial)
[S43] Lux-Vacuos/Voxel, https://github.com/Lux-Vacuos/Voxel, fetched 2026-10-27 (unofficial)
[S44] M4trixStrike/WebGL-Volumetric-clouds, https://github.com/M4trixStrike/WebGL-Volumetric-clouds, fetched 2026-10-27 (unofficial)
[S45] tkris007/webGL-volume-rendering, https://github.com/tkris007/webGL-volume-rendering, fetched 2026-10-27 (unofficial)
[S46] itsyouyi/Voxelizer, https://github.com/itsyouyi/Voxelizer, fetched 2026-10-27 (unofficial)
[S47] an1pse/voxel-traversal, https://github.com/an1pse/voxel-traversal, fetched 2026-10-27 (unofficial)
[S48] hopexn/VolumeRenderingParallel, https://github.com/hopexn/VolumeRenderingParallel, fetched 2026-10-27 (unofficial)
[S49] GitHub - clayjohn/voxel-renderer: A short experiment in high ..., https://github.com/clayjohn/voxel-renderer, fetched 2026-10-27 (unofficial)
[S50] Gaussian-Splatting-Toolkit/Gaussian-Splatting-Toolkit, https://github.com/Gaussian-Splatting-Toolkit/Gaussian-Splatting-Toolkit, fetched 2026-10-27 (unofficial)
[S51] ldarnbr/volumetric-cloud-renderer, https://github.com/ldarnbr/volumetric-cloud-renderer, fetched 2026-10-27 (unofficial)
[S52] Linyou/taichi-ngp-renderer, https://github.com/Linyou/taichi-ngp-renderer, fetched 2026-10-27 (unofficial)
[S53] megvii-research/cv-master-ex, https://github.com/megvii-research/cv-master-ex, fetched 2026-10-27 (unofficial)
[S54] YihangChen-ee/CNC, https://github.com/YihangChen-ee/CNC, fetched 2026-10-27 (unofficial)
[S55] blurgyy/jaxngp, https://github.com/blurgyy/jaxngp, fetched 2026-10-27 (unofficial)
[S56] NeRF-Factory/IDDR-NGP, https://github.com/NeRF-Factory/IDDR-NGP, fetched 2026-10-27 (unofficial)
[S57] InanXR/FLASH, https://github.com/InanXR/FLASH, fetched 2026-10-27 (unofficial)
[S58] HaouchatY/differentiable_xrt, https://github.com/HaouchatY/differentiable_xrt, fetched 2026-10-27 (unofficial)
[S59] AlanHsu314/CoroNeRF_public, https://github.com/AlanHsu314/CoroNeRF_public, fetched 2026-10-27 (unofficial)
[S60] cgibson/Mr-Voxel, https://github.com/cgibson/Mr-Voxel, fetched 2026-10-27 (unofficial)
[S61] Loveof1ife7/cuVRender-A-CUDA-Accelerated-Volume-Rendering-Engine, https://github.com/Loveof1ife7/cuVRender-A-CUDA-Accelerated-Volume-Rendering-Engine, fetched 2026-10-27 (unofficial)
[S62] SRaimondi/VolumeRender, https://github.com/SRaimondi/VolumeRender, fetched 2026-10-27 (unofficial)
[S63] GitHub - m-pilia/volume-raycasting: Simple visualiser based on GPU ..., https://github.com/m-pilia/volume-raycasting, fetched 2026-10-27 (unofficial)
[S64] Ray‐Box Intersection Using the Slab Method | Every Algorithm, https://every-algorithm.github.io/2024/11/09/slab_method.html, fetched 2026-10-29 (unofficial)
[S65] Ray - Box Intersection - ACM SIGGRAPH, https://education.siggraph.org/static/HyperGraph/raytrace/rtinter3.htm, fetched 2026-10-29
[S66] (PDF) Ray Axis-Aligned Bounding Box Intersection - ResearchGate, https://www.researchgate.net/publication/354064987_Ray_Axis-Aligned_Bounding_Box_Intersection, fetched 2026-10-30 (unofficial)
[S67] Fast, Branchless Ray/Bounding Box Intersections - tavianator.com, https://tavianator.com/2011/ray_box.html, fetched 2026-10-29 (unofficial)
[S68] RAY AXIS-ALIGNED BOUNDING BOX INTERSECTION, https://link.springer.com/content/pdf/10.1007/978-1-4842-7185-8_2.pdf, fetched 2026-10-29
[S69] Optimize STL ray-box intersection, https://github.com/AMReX-Codes/amrex/pull/5609, fetched 2026-10-29 (unofficial)
[S70] A Couple 3D AABB Tricks, https://gpfault.net/posts/aabb-tricks.html, fetched 2026-10-29 (unofficial)
[S71] GitHub - stackgl/ray-aabb-intersection: Determine the point of ..., https://github.com/stackgl/ray-aabb-intersection, fetched 2026-10-29 (unofficial)
[S72] intersect: AABB Ray Intersection Algorithm - glre.dev, https://glre.dev/addons/geometry/aabb/intersect/, fetched 2026-10-29
[S73] Ray-AABB (Axis Aligned Bounding Box) intersection. · GitHub, https://gist.github.com/DomNomNom/46bb1ce47f68d255fd5d, fetched 2026-10-29 (unofficial)
[S74] PDF An Efficient and Robust Ray-Box Intersection Algorithm, https://people.csail.mit.edu/amy/papers/box-jgt.pdf, fetched 2026-10-29
[S75] (PDF) Axis‐Normalized Ray‐Box Intersection - ResearchGate, https://www.researchgate.net/publication/390921688_Axis-Normalized_Ray-Box_Intersection, fetched 2026-10-30 (unofficial)
[S76] (PDF) An Efficient and Robust Ray-Box Intersection Algorithm, https://www.researchgate.net/publication/220494140_An_Efficient_and_Robust_Ray-Box_Intersection_Algorithm, fetched 2026-11-01 (unofficial)
[S77] GitHub - yuehaowang/volume_renderer: CUDA-based interactive volume ..., https://github.com/yuehaowang/volume_renderer, fetched 2026-10-29 (unofficial)
[S78] GitHub - apchenstu/TensoRF: [ECCV 2022] Tensorial Radiance Fields, a ..., https://github.com/apchenstu/TensoRF, fetched 2026-10-29 (unofficial)
[S79] GPU-Based Volume Ray-Casting with Advanced Illumination, https://www.uni-ulm.de/fileadmin/website_uni_ulm/iui.inst.100/institut/Papers/viscom/2008/advanced_illumination.pdf, fetched 2026-10-29 (unofficial)
[S80] http://www.flipcode.com/archives/SSE_RayBox_Intersection_Test.shtml, fetched 2026-10-29 (unofficial)
[S81] https://github.com/ZhenyangLiu/Collaborative-Neural-Radiance-Fields-for-Novel-View-Synthesis, fetched 2026-10-29 (unofficial)
[S82] GitHub - saurlax/model_voxelizer: A 3D model voxelization tool that ..., https://github.com/saurlax/model_voxelizer, fetched 2026-10-30 (unofficial)
[S83] Different Ray-Casting Algorithm Implementations for Volume Rendering, https://doi.org/10.35940/ijitee.g1011.0597s20, fetched 2026-10-24
