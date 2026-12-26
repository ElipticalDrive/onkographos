# Ray-box intersection

Also called: Slab Test, Slab Method, Smits' method, Smits' Ray-Box, Slab intersection, Slab intersection test

## Overview

The Ray-box intersection method (commonly known as the Slab Method) computes the parametric entry ($t_{near}$) and exit ($t_{far}$) distances of a ray $\mathbf{r}(t) = \mathbf{o} + t\mathbf{d}$ intersecting an Axis-Aligned Bounding Box (AABB) [S2, unofficial][S3, unofficial][S4, unofficial][S64, unofficial]. It solves the problem of efficiently determining the valid traversal interval for volume rendering or ray marching, allowing the renderer to clip rays that miss the volume entirely or to limit sampling to the interior of the bounding box [S1, unofficial][S5, unofficial][S14, unofficial][S35, unofficial]. Unlike [Ray-Volume Intersection (Face Distance Method)](2381-ray-volume-intersection-face-distance-method.md) which may compute face distances individually, or [Ray Filtering](2681-ray-filtering.md) which uses broader culling, the slab method analytically reduces the 3D intersection test to a series of 1D interval intersections along each axis [S64, unofficial][S67, unofficial]. It is distinct from [Ray-Image Frame Intersection](7630-ray-image-frame-intersection.md) which handles 2D screen bounds, and [Point-in-OBB Inclusion Test](18956-point-in-obb-inclusion-test.md) which tests containment rather than intersection [G].

## How it works

### Inputs and Outputs

**Inputs:**
*   Ray origin $\mathbf{o} = (o_x, o_y, o_z)$ [S6, unofficial][S64, unofficial].
*   Ray direction $\mathbf{d} = (d_x, d_y, d_z)$ [S6, unofficial][S64, unofficial]. The direction does not need to be normalized [S8, unofficial].
*   AABB minimum corner $\mathbf{b}_{min} = (b_{min,x}, b_{min,y}, b_{min,z})$ [S64, unofficial].
*   AABB maximum corner $\mathbf{b}_{max} = (b_{max,x}, b_{max,y}, b_{max,z})$ [S64, unofficial].

**Outputs:**
*   Boolean indicating intersection.
*   If intersecting: $t_{near}$ (entry distance) and $t_{far}$ (exit distance) [S2, unofficial][S3, unofficial][S12, unofficial].
*   If not intersecting: typically returns a flag false or distances $(\infty, -\infty)$ depending on implementation [S3, unofficial][S48, unofficial].

### Data Structures

The method operates on standard 3D vectors [G]. No complex data structures are required beyond the scalar components of the ray and box [S12, unofficial]. For GPU batch processing, inputs are often stored as contiguous tensors of shape $[N, 3]$ for origins and directions, and $[N, 6]$ or two $[N, 3]$ tensors for min/max bounds [S29, unofficial][S31, unofficial][S42, unofficial].

### Algorithm Steps

1.  **Precompute Inverse Direction:** Compute the reciprocal of the ray direction components to replace division with multiplication, which is computationally cheaper [S8, unofficial][S12, unofficial][S76, unofficial].
    $$ \mathbf{r}_d = \left(\frac{1}{d_x}, \frac{1}{d_y}, \frac{1}{d_z}\right) $$
    If any component $d_i$ is zero, the ray is parallel to the slab planes for that axis [S64, unofficial]. In this case, the inverse is often set to a large value (e.g., $\infty$) or handled via a branch to check origin containment [S47, unofficial][S77, unofficial].

2.  **Compute Slab Intersections:** For each axis $i \in \{x, y, z\}$, calculate the intersection parameters with the two planes defining the slab (min and max bounds):
    $$ t_{i1} = (b_{min,i} - o_i) \cdot r_{d,i} $$
    $$ t_{i2} = (b_{max,i} - o_i) \cdot r_{d,i} $$ [S12, unofficial][S47, unofficial][S64, unofficial].

3.  **Order Slab Intervals:** For each axis, ensure $t_{i1} \le t_{i2}$ [S2, unofficial][S6, unofficial][S12, unofficial][S74].
    *   If $d_i > 0$: $t_{min,i} = t_{i1}$, $t_{max,i} = t_{i2}$ [S10, unofficial].
    *   If $d_i < 0$: $t_{min,i} = t_{i2}$, $t_{max,i} = t_{i1}$ [S10, unofficial].
    *   If $d_i = 0$: The ray is parallel. The interval is effectively $(-\infty, \infty)$ for the intersection logic, but validity depends on origin containment [S23, unofficial][S69, unofficial].

4.  **Compute Global Intersection Interval:**
    Initialize $t_{near} = -\infty$ and $t_{far} = \infty$ [S2, unofficial][S65][S67, unofficial].
    Update $t_{near}$ to the maximum of the minimums (entry points) of all slabs:
    $$ t_{near} = \max_i (t_{min,i}) $$
    Update $t_{far}$ to the minimum of the maximums (exit points) of all slabs:
    $$ t_{far} = \min_i (t_{max,i}) $$ [S12, unofficial][S47, unofficial][S69, unofficial].

5.  **Check for Intersection:**
    The ray intersects the box if:
    $$ t_{near} \le t_{far} $$
    AND
    $$ t_{far} \ge 0 $$ [S2, unofficial][S64, unofficial][S73, unofficial].
    *   If $t_{far} < 0$, the box is entirely behind the ray origin [S65].
    *   If $t_{near} > t_{far}$, the ray misses the box [S60, unofficial].
    *   If $t_{near} < 0 < t_{far}$, the ray origin is inside the box [S4, unofficial][S6, unofficial].

### Pseudocode

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def ray_box_intersection(ray_origin, ray_direction, box_min, box_max):
    """
    Computes the intersection interval [t_near, t_far] of a ray with an AABB.
    
    Args:
        ray_origin: tuple or list of 3 floats (ox, oy, oz)
        ray_direction: tuple or list of 3 floats (dx, dy, dz)
        box_min: tuple or list of 3 floats (bmin_x, bmin_y, bmin_z)
        box_max: tuple or list of 3 floats (bmax_x, bmax_y, bmax_z)
        
    Returns:
        (bool, float, float): (is_hit, t_near, t_far)
        If is_hit is False, t_near and t_far are undefined or set to (inf, -inf).
    """
    EPSILON = 1e-8
    t_near = -float('inf')
    t_far = float('inf')
    
    for i in range(3):
        ox = ray_origin[i]
        b_min = box_min[i]
        b_max = box_max[i]
        d = ray_direction[i]
        
        # Handle parallel rays
        if abs(d) < EPSILON:
            if ox < b_min or ox > b_max:
                return (False, float('inf'), -float('inf'))
            continue
            
        inv_d = 1.0 / d
        t1 = (b_min - ox) * inv_d
        t2 = (b_max - ox) * inv_d
        
        # Order interval for this axis
        if t1 > t2:
            t1, t2 = t2, t1
            
        # Update global interval
        if t1 > t_near:
            t_near = t1
        if t2 < t_far:
            t_far = t2
            
        # Early exit if interval is invalid
        if t_near > t_far:
            return (False, float('inf'), -float('inf'))
            
    # Final intersection check
    if t_far < 0:
        return (False, float('inf'), -float('inf'))
        
    return (True, t_near, t_far)
```

### Parameters and Edge Cases

*   **Zero Direction Components:** If $d_i = 0$, the ray is parallel to the $i$-th pair of planes [S26, unofficial]. The algorithm must verify that the ray origin lies within $[b_{min,i}, b_{max,i}]$ for that axis [S26, unofficial]. If the origin is outside, the ray misses the box [S2, unofficial][S6, unofficial][S23, unofficial][S69, unofficial]. In the pseudocode above, this is explicitly handled by checking the origin component against bounds when the direction component is near zero [S2, unofficial][S6, unofficial].
*   **Ray Origin Inside Box:** If $t_{near} < 0$ and $t_{far} > 0$, the ray starts inside the box [S10, unofficial]. The intersection is valid, but the computed entry distance is negative [S4, unofficial][S6, unofficial]. For volume rendering traversal, sampling typically begins at $t=0$ or the computed $t_{near}$ depending on whether the ray is clipped to the box interior [S4, unofficial][S6, unofficial].
*   **Precision:** Using IEEE floating-point properties, some implementations avoid explicit branch checks for zero direction by using the properties of infinity and NaN, though this requires careful handling of degenerate cases (e.g., origin exactly at boundary) [S74][S80, unofficial].
*   **Clipping:** Some implementations clamp $t_{near}$ to a minimum value (e.g., $10^{-4}$) to avoid self-intersection or numerical artifacts when the ray originates from a surface [S40, unofficial][S52, unofficial].

## Subtopics

### Annulus Box Bounds Conversion
Converts an inner bounding box to a list of bounds relative to an enclosing box, adding entries for sides where the inner box is strictly contained [S39, unofficial]. It initializes a counter, loops through dimensions to count active bounds, allocates an array of `ANNorthHalfSpace` structs (containing dimension index, cutting value, and sign), and populates it by comparing inner box limits to the enclosing box limits [S39, unofficial].

### Ray-box intersection with Divide & Conquer
A method to calculate volume/ray intersection for every pixel using a divide and conquer approach, reducing the problem to intersecting the ray with every slab in the volume [S83]. It applies the divide and conquer strategy to intersect the ray with the bounding box, deducing the intersection with the box to the intersection with every slab in the volume [S83].

### [Ray-Box Intersection via OpenGL Geometry Shaders](1768-ray-box-intersection-via-opengl-geometry-shaders.md)
Computes the 3D entry and exit points of view rays intersecting a volume's bounding box by rasterizing the box geometry to textures, thereby avoiding procedural intersection calculations in the fragment shader. It leverages the GPU's parallel rasterization pipeline to generate ray setup data as a byproduct of rendering a simple color cube. Unlike analytical ray-box intersection tests, it relies on face culling and depth testing to separate front and back intersections across two rendering passes.

### [Plane-AABB Overlap Test](1783-plane-aabb-overlap-test.md)
Determines whether an Axis-Aligned Bounding Box (AABB) intersects with a plane defined by a normal vector and a distance (or a point). It solves the problem of culling voxels or geometry that lie entirely on one side of a cutting plane, which is essential for efficient voxelization and volume rendering clipping [G]. It differs from [Ray-box intersection](8356-ray-box-intersection.md) by testing a static infinite plane against a box rather than a finite ray, and from [Triangle-AABB Intersection (Separating Axis Theorem)](2050-triangle-aabb-intersection-separating-axis-theorem.md) by operating in 3D space with axis-aligned constraints rather than arbitrary triangle orientations [G].

### [AABB Culling](1789-aabb-culling.md)
Determines if a box defined by 8 vertices is completely outside a viewing box along any axis, returning false if culled and true otherwise. It performs a binary containment check to reject objects early.

### [Triangle-AABB Intersection (Separating Axis Theorem)](2050-triangle-aabb-intersection-separating-axis-theorem.md)
The Triangle-AABB Intersection (Separating Axis Theorem) is a geometric primitive test that determines whether a triangle overlaps with an Axis-Aligned Bounding Box (AABB) by checking for separation along 13 candidate axes. It is primarily used for frustum culling, spatial partitioning, and conservative surface voxelization to ensure gap-free coverage by marking any voxel partially or merely touched by a triangle. Unlike the sibling [Triangle / Box Overlap Test (Conservative 26/6-separating)](3528-triangle-box-overlap-test-conservative-26-6-separating.md), which reduces the problem to plane overlap and 2D projection checks requiring fewer instructions, this SAT method tests 13 axes (3 box face normals, 1 triangle normal, and 9 cross products of triangle edges and box axes) to guarantee exact overlap detection without false positives.

### [AABB Collision Detection](2052-aabb-collision-detection.md)
AABB Collision Detection is a movement resolution method that checks a player or camera's next position on each axis independently to allow sliding along walls, preventing the entity from getting stuck. It serves as the fundamental collision detection primitive for voxel engines, distinct from ray-based traversal methods by checking discrete cell occupancy rather than continuous ray intersection.

### [Raycasting Model Matrix & AABB Planes](2607-raycasting-model-matrix-aabb-planes.md)
This method computes a model matrix and axis-aligned bounding box (AABB) intercepts for ray-box intersection in volume raycasting. It prepares the geometric state by normalizing the volume's physical dimensions to a unit extent and calculating the specific plane offsets required for the slab test.

### [2D Axis-Aligned Bounding Box (AABB) Intersection](4027-2d-axis-aligned-bounding-box-aabb-intersection.md)
This method determines whether two 2D axis-aligned rectangles overlap by checking for separation along the X and Y axes. It solves the problem of spatial culling and collision detection in 2D graphics [G].

### [AABB Representation (Min/Max)](6310-aabb-representation-min-max.md)
The AABB Representation (Min/Max) is a data structure that defines an axis-aligned bounding box using the minimum and maximum coordinate values along each of the three spatial axes. It serves as the fundamental geometric primitive for spatial acceleration in ray tracing and voxel-based procedural generation, representing the box as the intersection of three orthogonal slabs. It is preferred over point-plus-dimensions (centroid + size) representations because computing the bounding box enclosing two other boxes is trivial, requiring only component-wise min/max operations rather than extra arithmetic.

### [Ray-AABB Intersection (Slab/Min-Max)](6548-ray-aabb-intersection-slab-min-max.md)
The Slab/Min-Max method computes the intersection interval $[t_{min}, t_{max}]$ of a ray with an Axis-Aligned Bounding Box (AABB) by evaluating the ray against the box's six defining planes (slabs). It solves the problem of efficiently culling rays that miss a volume primitive or defining the valid traversal range for ray marching.

## Operating characteristics

*   **Time Complexity:** Performs a fixed number of arithmetic operations and comparisons per ray-box test [S74].
*   **Memory Complexity:** $O(1)$ auxiliary space [G].
*   **Performance:** The method is highly efficient and is the standard for ray-AABB intersection in real-time rendering and volume raycasting [S8, unofficial][S67, unofficial].
*   **Strengths:** Simple to implement, numerically stable (with proper handling of zero directions), branchless variants exist for SIMD/GPU execution [S67, unofficial][S80, unofficial].
*   **Limitations:** Requires the box to be axis-aligned. For oriented boxes, the ray must be transformed into the box's local space, which adds computational cost [S49, unofficial][S75, unofficial].
*   **When to use:** When intersecting rays with axis-aligned volumes, grids, or bounding boxes [S41]. It is the primary method for determining the start and end points of volume traversal [S1, unofficial][S5, unofficial].
*   **When not to use:** For oriented bounding boxes (OBBs) without transformation, or for non-convex/non-box primitives [G].

## Background

The slab method is a classic algorithm in computer graphics for ray-box intersection [S75, unofficial]. The method treats the AABB as the intersection of three slabs (pairs of parallel planes) and computes the intersection interval for each slab, then intersects these intervals to find the global entry and exit points [S64, unofficial][S67, unofficial][S68]. It is widely used in volume rendering, ray tracing, and voxel traversal algorithms [S1, unofficial][S5, unofficial][S8, unofficial].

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
[S41] (PDF) A Comparison between GPU-based Volume Ray Casting ..., https://www.researchgate.net/publication/321454253_A_Comparison_between_GPU-based_Volume_Ray_Casting_Implementations_Fragment_Shader_Compute_Shader_OpenCL_and_CUDA, fetched 2026-10-26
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
