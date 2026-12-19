# 3D Bresenham Voxel Traversal

Also called: 3D Bresenham Algorithm, Bresenham Line Walking, Discrete 3D Line, Line Walker

## Overview
3D Bresenham Voxel Traversal is an integer-only algorithm that iterates through all voxel coordinates intersected by a line segment between two integer points in a 3D grid [S1, unofficial]. It solves the problem of efficiently determining the sequence of voxels a ray passes through without using expensive floating-point arithmetic [S15, unofficial]. Unlike methods that compute exact geometric intersection lengths, this traversal only determines the discrete voxel sequence [S7, unofficial]. It differs from standard [DDA](2323-dda.md) implementations by relying on discrete error accumulation rather than parametric distance calculations, making it suitable for environments where floating-point precision is limited or performance is critical, though it may skip voxels that the ray barely grazes [S2, unofficial].

## How it works
The algorithm determines the next voxel by identifying the dominant axis (the axis with the largest absolute difference between start and end points) and stepping along it, while using error terms to decide when to step along the secondary axes [S13, unofficial].

### Inputs and Outputs
- **Inputs**: Start point $A = (x_0, y_0, z_0)$ and end point $B = (x_1, y_1, z_1)$, both integer coordinates [S5].
- **Outputs**: A sequence of integer voxel coordinates $(x, y, z)$ representing the path from $A$ to $B$ [S1, unofficial].

### Data Structures
The algorithm maintains the following integer variables:
- `dx`, `dy`, `dz`: Absolute differences $|x_1 - x_0|$, $|y_1 - y_0|$, $|z_1 - z_0|$ [S5].
- `sx`, `sy`, `sz`: Step directions ($1$ if $x_1 > x_0$ else $-1$, etc.) [S13, unofficial].
- `x`, `y`, `z`: Current voxel coordinates [S13, unofficial].
- `ey`, `ez`: Error accumulators for the secondary axes [S10, unofficial].

### Steps
1. **Calculate Differences**: Compute $\Delta x = x_1 - x_0$, $\Delta y = y_1 - y_0$, $\Delta z = z_1 - z_0$ [S5].
2. **Determine Signs**: Set $sx = \text{sign}(\Delta x)$, $sy = \text{sign}(\Delta y)$, $sz = \text{sign}(\Delta z)$ [S13, unofficial].
3. **Absolute Deltas**: Set $dx = |\Delta x|$, $dy = |\Delta y|$, $dz = |\Delta z|$ [S5].
4. **Identify Dominant Axis**: Find the maximum of $dx, dy, dz$ [S5]. The axis corresponding to the maximum value is the primary axis [S13, unofficial].
5. **Initialize Error Terms**: For the Liu-Cheng variant [S10, unofficial], if X is dominant, initialize $e_y = 2\Delta Y - \Delta X$ and $e_z = 2\Delta Z - \Delta X$ [S10, unofficial]. Other variants initialize accumulators to half the dominant delta [S13, unofficial].
6. **Iterate**: Loop along the dominant axis from start to end [S13, unofficial]. Increment the primary coordinate by its sign [S5]. Update error terms [S10, unofficial]. If an error term exceeds a threshold (e.g., $e_y \ge 0$ in Liu-Cheng), increment the corresponding secondary coordinate and update the error term [S10, unofficial]. Record the current voxel $(x, y, z)$ [S13, unofficial].

### Pseudocode (Liu-Cheng Variant)
This variant is explicitly defined in [S10, unofficial] and handles all octants by permuting the error logic based on the dominant axis.

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def bresenham_3d(x0, y0, z0, x1, y1, z1):
    dx = abs(x1 - x0)
    dy = abs(y1 - y0)
    dz = abs(z1 - z0)
    sx = 1 if x1 > x0 else -1
    sy = 1 if y1 > y0 else -1
    sz = 1 if z1 > z0 else -1

    path = []
    x, y, z = x0, y0, z0

    if dx >= dy and dx >= dz:
        # X dominant
        ey = 2 * dy - dx
        ez = 2 * dz - dx
        for _ in range(dx + 1):
            path.append((x, y, z))
            x += sx
            if ey >= 0:
                y += sy
                ey += 2 * (dy - dx)
            else:
                ey += 2 * dy
            if ez >= 0:
                z += sz
                ez += 2 * (dz - dx)
            else:
                ez += 2 * dz
    elif dy >= dx and dy >= dz:
        # Y dominant
        ex = 2 * dx - dy
        ez = 2 * dz - dy
        for _ in range(dy + 1):
            path.append((x, y, z))
            y += sy
            if ex >= 0:
                x += sx
                ex += 2 * (dx - dy)
            else:
                ex += 2 * dx
            if ez >= 0:
                z += sz
                ez += 2 * (dz - dy)
            else:
                ez += 2 * dz
    else:
        # Z dominant
        ex = 2 * dx - dz
        ey = 2 * dy - dz
        for _ in range(dz + 1):
            path.append((x, y, z))
            z += sz
            if ex >= 0:
                x += sx
                ex += 2 * (dx - dz)
            else:
                ex += 2 * dx
            if ey >= 0:
                y += sy
                ey += 2 * (dy - dz)
            else:
                ey += 2 * dy
    return path
```

### Parameters
- **Dominant Axis**: The axis with the largest absolute difference between endpoints [S5].
- **Error Threshold**: In Liu-Cheng, the threshold is implicitly $0$ ($e_y \ge 0$) [S10, unofficial]. In accumulator variants, it is often half the dominant delta [S13, unofficial].

### Edge Cases and Pitfalls
- **Missed Voxels**: Standard Bresenham may skip voxels that the ray barely passes through, as it prioritizes proximity to the line center rather than strict geometric intersection [S2, unofficial]. This makes it unsuitable for strict line-of-sight calculations where every intersected voxel must be reported [S6, unofficial].
- **Grid Constraints**: Requires regular, axis-aligned grids with constant cell sizes [S15, unofficial].
- **Precision/Infinite Loops**: In floating-point implementations of DDA-like logic, precision errors can cause `mNext[axis] <= mT0`, leading to infinite loops [S11, unofficial]. This is handled by an `ENFORCE_FORWARD_STEPPING` flag that adds a small epsilon [S11, unofficial].

## Subtopics

### [Integer Bresenham Voxelization with 6-Connectivity](10219-integer-bresenham-voxelization-with-6-connectivity.md)
This method generates a 6-connected sequence of integer voxel coordinates, ensuring every consecutive pair shares a face. It solves the connectivity gap in standard Bresenham, which may skip voxels or produce 18/26-connected lines. It is essential for applications requiring strict topological continuity, such as interior filling of triangles in scanline voxelization. It differs from 26-connected traversal by being slower but more accurate for small features.

### [3D Voxel Line Traversal (Accumulating Error)](21014-3d-voxel-line-traversal-accumulating-error.md)
This algorithm visits every voxel cell intersected by a line segment, solving the problem where standard Bresenham-like methods skip cells due to discrete step logic. It differs from [3D Bresenham Voxel Traversal](3951-3d-bresenham-voxel-traversal.md) by using an accumulating error term scaled by the product of axis deltas to ensure no intersected voxel is missed, particularly for lines with shallow angles relative to the grid axes.

### Symmetric Bresenham Algorithm
Line drawing algorithms where lines are symmetric around the center, allowing drawing two symmetric pixels at a time [S18, unofficial]. The traversal algorithm starts from the midpoint (pixel) and goes through the two outermost points, or vice versa, starts from outermost pixels and goes through the midpoint [S18, unofficial].

### Uniform Voxel Traversal Algorithm
A fast algorithm for traversing three-dimensional straight line uniform voxels using pure integer operations to improve ray tracing speed [S19, unofficial]. Traverse straight line pixels in the first 1/8 quadrant where slope $k$ satisfies $0 \le k \le 1$; rays in other quadrants are computed by symmetry [S19, unofficial]. Iterative calculation parameters $\tau$ (tau) and $\delta_{xy}, \delta_{xz}$ determine traversal speed and control the logical traversal process [S19, unofficial].

## Operating characteristics
- **Time Complexity**: $O(N)$, where $N$ is the length of the dominant axis (number of voxels traversed) [S3]. Each step involves a constant number of integer additions and comparisons [S3].
- **Memory Complexity**: $O(1)$ auxiliary space, excluding the output path storage [G].
- **Performance**: In runtime evaluations, the 3D Bresenham algorithm was found to be 20-500% slower than Real Line Voxelization (RLV) [S4, unofficial]. The approximation error (Jaccard distance) starts at 20% and grows to 25% for higher resolutions [S4, unofficial].
- **Strengths**: Integer-only arithmetic makes it fast on hardware without FPUs or where FP precision is costly [S15, unofficial].
- **Limitations**: Does not calculate geometric intersection lengths within voxels (unlike Siddon's method) [S7, unofficial]. May miss voxels that are geometrically intersected but not close to the line center [S2, unofficial]. Not suitable for arbitrary or irregular grids [S15, unofficial].

## Background
The 3D Bresenham algorithm is an extension of Bresenham's 2D line drawing algorithm [S10, unofficial]. The 3D version presented by Liu and Cheng follows the original logic, adding a second error term to track the third dimension [S10, unofficial]. It is widely used in voxel-based applications, such as determining which voxel a player is looking at in 3D voxel games (e.g., Minecraft-like engines) [S12, S14, unofficial]. It serves as a basic setup step to reduce the potential collider set before actual collision routines [S12, unofficial].

## Sources
[S1] MasonFeurer/VoxelRayTracing, https://github.com/MasonFeurer/VoxelRayTracing, fetched 2026-10-24 (unofficial)
[S2] Cast ray to select block in voxel game, https://gamedev.stackexchange.com/questions/47362, fetched 2026-10-25 (unofficial)
[S3] A Survey on Exploiting Grids for Ray Tracing, https://doi.org/10.2312/localchapterevents/italchap/italianchapconf2008/089-096, fetched 2026-10-24
[S4] A Comparison of Optimal Scanline Voxelization Algorithms, http://urn.kb.se/resolve?urn=urn:nbn:se:liu:diva-168331, fetched 2026-10-24 (unofficial)
[S5] Discrete Ray-Casting, https://doi.org/10.1007/3-540-49126-0_34, fetched 2026-10-24
[S6] 3D Voxel Grid Line of Sight Bresenham Algorithm, https://stackoverflow.com/questions/50515388/3d-voxel-grid-line-of-sight-bresenham-algorithm, fetched 2026-10-24 (unofficial)
[S7] Ray tracing: Bresenham's vs Siddon's algorithm, https://stackoverflow.com/questions/26713207/ray-tracing-bresenhams-vs-siddons-algorithm, fetched 2026-10-24 (unofficial)
[S8] Musta-Kissa/quadtree-raycast, https://github.com/Musta-Kissa/quadtree-raycast, fetched 2026-10-24 (unofficial)
[S9] A Rundown on Brickmaps :: a cozy blog - uygarb.dev, https://uygarb.dev/posts/0003_brickmap_rundown/, fetched 2026-10-25 (unofficial)
[S10] PDF A Comparison of Optimal Scanline Voxelization Algorithms, https://liu.diva-portal.org/smash/get/diva2:1459330/FULLTEXT01.pdf, fetched 2026-10-25 (unofficial)
[S11] openvdb/nanovdb/nanovdb/math/HDDA.h at master, https://github.com/AcademySoftwareFoundation/openvdb/blob/master/nanovdb/nanovdb/math/HDDA.h, fetched 2026-10-25 (unofficial)
[S12] C++ Ray Traversing in 3D Voxel game, https://gamedev.stackexchange.com/questions/87075/c-ray-traversing-in-3d-voxel-game, fetched 2026-10-25 (unofficial)
[S13] Tracé des voxels sur le passage d'un rayon, http://nicolas.janey.free.fr/RayTracing/Exemples/LigneVoxels.htm, fetched 2026-10-25 (unofficial)
[S14] C++ Ray Traversing in 3D Voxel game, https://gamedev.stackexchange.com/questions/87075, fetched 2026-10-26 (unofficial)
[S15] DTIC ADA215533: Sampling Scattered Data Onto Rectangular Grids for Volume Visualization, https://archive.org/details/DTIC_ADA215533, fetched 2026-10-26 (unofficial)
[S16] CDevJoud/Damascene, https://github.com/CDevJoud/Damascene, fetched 2026-10-27 (unofficial)
[S17] nath54/NaxelEditor, https://github.com/nath54/NaxelEditor, fetched 2026-10-27 (unofficial)
[S18] Grids in Ray Tracing: A Comprehensive Survey, https://www.scribd.com/document/349616186/GG-400, fetched 2026-10-25 (unofficial)
[S19] Research on Large-Scale Solar Ray Tracing Based on Ray Adaptation, https://doi.org/10.25236/ajets.2020.030810, fetched 2026-10-24 (unofficial)
