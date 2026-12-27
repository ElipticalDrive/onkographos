# Discrete Ray Tracing

Also called: 3D DDA Voxel Traversal, Naive Voxel-Raycasting

## Overview
Discrete Ray Tracing (DRT) approximates continuous viewing rays with discrete, voxel-connected paths (voxelization) to traverse a 3D scalar field [S7, unofficial]. Unlike methods that rely on geometric primitives or acceleration structures, DRT directly samples the voxel grid using a 3D Digital Differential Analyzer (DDA) or Bresenham-like algorithm, guaranteeing that voxels are visited in the exact order of intersection [S1, unofficial]. This approach limits intersection tests to Pythagorean complexity rather than cubic, ensuring the first opaque voxel found is the closest [S1, unofficial]. It is distinguished from [Fixed Step Ray Marching](3136-fixed-step-ray-marching.md) by stepping exactly to the next voxel boundary via 3D DDA rather than using a fixed integration step $\Delta s$ [S1, S7, unofficial], and from [Exponential Approximation Method](2079-exponential-approximation-method.md) by explicitly traversing every voxel along the ray path without skipping [S1, S7, unofficial].

## How it works
**Inputs and Outputs:**
*   **Input:** A 3D voxel grid (scalar field) $V$ of dimensions $W \times H \times D$; camera parameters (position, view vectors, near/far planes); transfer function $T(v) \rightarrow (r, g, b, \alpha)$; projection type (surface, maximum, sum, or composite) [S1, S4, S7, unofficial].
*   **Output:** A 2D image where each pixel $(x, y)$ holds the accumulated color and opacity [S4, unofficial].

**Data Structures:**
*   **Voxel Grid:** A 3D array $V[i, j, k]$ where indices are integers [S1, unofficial]. A voxel is defined as an index in an axis-aligned grid, not a geometric cube with independent position [S1, unofficial].
*   **Ray:** Defined by origin $\mathbf{o}$ and direction $\mathbf{d}$. In DRT, the ray is represented as a sequence of integer voxel coordinates $(i, j, k)$ [S7, unofficial].
*   **Pixel Accumulator:** A 4-tuple $(R, G, B, A)$ initialized to $(0, 0, 0, 0)$ [S4, unofficial].

**Algorithm Steps:**

1.  **Ray Setup:**
    For each pixel $(x, y)$ in the image plane:
    *   Calculate the ray direction $\mathbf{d}$ using bilinear interpolation of the four viewport corner normals [S1, unofficial].
    *   Set ray origin $\mathbf{o}$ to the camera position (for perspective) or a point on the near plane (for orthographic) [S1, S4, unofficial].
    *   *Note:* For orthographic projection along the Z-axis, $\mathbf{d} = (0, 0, 1)$ and $\mathbf{o} = (x/W, y/H, \text{near\_plane})$ [S4, unofficial].

2.  **Voxelization (Ray Traversal):**
    Generate a discrete path of voxels intersected by the ray using a 3D DDA algorithm [S7, unofficial].
    *   Initialize current voxel coordinates $(i, j, k)$ to the voxel containing $\mathbf{o}$:
        $$ i = \lfloor (\mathbf{o}_x \cdot W) - 0.5 \rfloor, \quad j = \lfloor (\mathbf{o}_y \cdot H) - 0.5 \rfloor, \quad k = \lfloor (\mathbf{o}_z \cdot D) - 0.5 \rfloor $$
        The $-0.5$ offset centers the sampling within the voxel [S4, unofficial].
    *   Determine the step direction $(\Delta i, \Delta j, \Delta k) \in \{-1, 0, 1\}$ based on the sign of $\mathbf{d}$ [G].
    *   Calculate the distance to the next voxel boundary in each axis:
        $$ t_{i} = \frac{\text{boundary}_i - \mathbf{o}_x}{\mathbf{d}_x} \quad \text{(if } \mathbf{d}_x \neq 0 \text{)} $$
        (Similar formulas for $t_j, t_k$) [G].
    *   While the ray is within the volume bounds:
        1.  Sample the scalar value $v = V[i, j, k]$ [S4, unofficial].
        2.  Apply the transfer function to get color $\mathbf{c} = (r, g, b)$ and opacity $\alpha$ [S4, unofficial].
        3.  Composite the sample into the pixel accumulator using the front-to-back over operator [S4, unofficial]:
            $$ \mathbf{C}_{out} = \mathbf{C}_{in} + (1 - A_{in}) \cdot \mathbf{c} \cdot \alpha $$
            $$ A_{out} = A_{in} + (1 - A_{in}) \cdot \alpha $$
        4.  If using surface projection, stop at the first non-transparent voxel [S7, unofficial].
        5.  Advance to the next voxel:
            *   Find the axis with the smallest positive $t$ (distance to next boundary) [G].
            *   Increment/decrement the coordinate on that axis by 1 [G].
            *   Update the boundary distance for that axis [G].

3.  **Projection Variants:**
    *   **Composite:** Accumulate all samples along the ray using the over operator [S4, unofficial].
    *   **Maximum:** Store the maximum scalar value encountered [S7, unofficial].
    *   **Sum/Average:** Accumulate scalar values (X-ray simulation) [S7, unofficial].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def discrete_ray_tracing(volume, width, height, depth, camera_pos, view_vectors):
    """
    volume: 3D list of lists of lists (W, H, D)
    camera_pos: (ox, oy, oz)
    view_vectors: dict with 'upperLeft', 'upperRight', 'lowerLeft', 'lowerRight' (tuples)
    """
    # Helper vector operations to avoid invalid tuple arithmetic
    def sub_vec(a, b): return tuple(a[i] - b[i] for i in range(3))
    def add_vec(a, b): return tuple(a[i] + b[i] for i in range(3))
    def scale_vec(v, s): return tuple(v[i] * s for i in range(3))
    def normalize(v):
        mag = math.sqrt(sum(c*c for c in v))
        return tuple(c/mag for c in v)

    image = [[0.0, 0.0, 0.0, 0.0] for _ in range(height * width)]
    inv_h = 1.0 / height
    inv_w = 1.0 / width

    ul_n = normalize(view_vectors['upperLeft'])
    ur_n = normalize(view_vectors['upperRight'])
    ll_n = normalize(view_vectors['lowerLeft'])
    lr_n = normalize(view_vectors['lowerRight'])

    left_y_delta = scale_vec(sub_vec(ll_n, ul_n), inv_h)
    right_y_delta = scale_vec(sub_vec(lr_n, ur_n), inv_h)

    left_normal = ul_n
    right_normal = ur_n
    ray_origin = camera_pos

    for y in range(height):
        x_delta = scale_vec(sub_vec(right_normal, left_normal), inv_w)
        ray_dir = left_normal

        for x in range(width):
            acc_r, acc_g, acc_b, acc_a = 0.0, 0.0, 0.0, 0.0

            # 3D DDA traversal initialization
            ix = math.floor(ray_origin[0])
            iy = math.floor(ray_origin[1])
            iz = math.floor(ray_origin[2])

            step_x = 1 if ray_dir[0] > 0 else -1
            step_y = 1 if ray_dir[1] > 0 else -1
            step_z = 1 if ray_dir[2] > 0 else -1

            t_max_x = ( (ix + (1 if step_x > 0 else 0)) - ray_origin[0] ) / ray_dir[0] if ray_dir[0] != 0 else float('inf')
            t_max_y = ( (iy + (1 if step_y > 0 else 0)) - ray_origin[1] ) / ray_dir[1] if ray_dir[1] != 0 else float('inf')
            t_max_z = ( (iz + (1 if step_z > 0 else 0)) - ray_origin[2] ) / ray_dir[2] if ray_dir[2] != 0 else float('inf')

            t_delta_x = abs(1.0 / ray_dir[0]) if ray_dir[0] != 0 else float('inf')
            t_delta_y = abs(1.0 / ray_dir[1]) if ray_dir[1] != 0 else float('inf')
            t_delta_z = abs(1.0 / ray_dir[2]) if ray_dir[2] != 0 else float('inf')

            while 0 <= ix < width and 0 <= iy < height and 0 <= iz < depth:
                val = volume[ix][iy][iz]

                # Transfer function (Gaussian Mixtures from S4)
                r = math.exp(-((val - 9.0)**2) / 1.0) + 0.1 * math.exp(-((val - 3.0)**2) / 0.1) + 0.1 * math.exp(-((val + 3.0)**2) / 0.5)
                g = math.exp(-((val - 9.0)**2) / 1.0) + math.exp(-((val - 3.0)**2) / 0.1) + 0.1 * math.exp(-((val + 3.0)**2) / 0.5)
                b = 0.1 * math.exp(-((val - 9.0)**2) / 1.0) + 0.1 * math.exp(-((val - 3.0)**2) / 0.1) + math.exp(-((val + 3.0)**2) / 0.5)
                a = 0.6 * math.exp(-((val - 9.0)**2) / 1.0) + 0.1 * math.exp(-((val - 3.0)**2) / 0.1) + 0.01 * math.exp(-((val + 3.0)**2) / 0.5)

                acc_r += (1.0 - acc_a) * r * a
                acc_g += (1.0 - acc_a) * g * a
                acc_b += (1.0 - acc_a) * b * a
                acc_a += (1.0 - acc_a) * a

                if acc_a >= 1.0:
                    break

                # Advance to next voxel boundary
                if t_max_x < t_max_y:
                    if t_max_x < t_max_z:
                        ix += step_x
                        t_max_x += t_delta_x
                    else:
                        iz += step_z
                        t_max_z += t_delta_z
                else:
                    if t_max_y < t_max_z:
                        iy += step_y
                        t_max_y += t_delta_y
                    else:
                        iz += step_z
                        t_max_z += t_delta_z

            image[y * width + x] = [acc_r, acc_g, acc_b, acc_a]
            ray_dir = add_vec(ray_dir, x_delta)

        left_normal = add_vec(left_normal, left_y_delta)
        right_normal = add_vec(right_normal, right_y_delta)

    return image
```

**Edge Cases and Pitfalls:**
*   **Aliasing:** Using nearest-neighbor sampling (flooring coordinates) can result in blocky artifacts at low resolutions [S4, unofficial].
*   **Connectivity:** The choice of 6-, 18-, or 26-connected paths affects accuracy and performance. 6-connected paths contain almost twice as many voxels as 26-connected paths. 26-connected paths are faster but may miss intersections detected by 6-connected paths [S7, unofficial].
*   **Performance:** High number of texture accesses and multiplications per ray leads to low frame rates for large or sparse volumes [S2, unofficial].
*   **Voxel Definition:** Voxels are indices, not geometric cubes. They do not move [S1, unofficial].

## Subtopics

### [Cube-3 Hybrid Ray-Casting](3143-cube-3-hybrid-ray-casting.md)
A hardware-oriented hybrid algorithm for real-time visualization of high-resolution volumes ($512^3$). It ensures each voxel is read at most once per projection using a Cubic Frame Buffer and global communication network, exploiting spatial coherency. Choose when memory bandwidth is the bottleneck and hardware support for skewed memory organization exists.

### Per-Voxel Normal and Color Ray Marching
A rendering approach using ray marching to determine pixel color based on direct voxel data, supporting unique per-voxel colors and normals, unlike rasterization which requires triangle generation and material palettes [S9, unofficial]. For each pixel, a ray is shot from the camera into the scene and marches through the voxel data; the color of the object hit determines the pixel color [S9, unofficial]. Rendering resolution can be lowered to improve performance on integrated GPUs, trading quality for speed [S9, unofficial]. Unlike rasterization, which requires converting voxels to triangles (potentially multiple triangles per voxel, causing performance issues), ray marching uses voxel data directly without triangle generation [S9, unofficial].

### Voxel Raycasting with Nearest-Neighbor Interpolation
A method for 3D geological reconstruction of carbonate rocks using ray casting nearest-neighbor interpolation, imaging logging data, and GDI double buffering [S10]. It calculates the gray gradient of the voxel with an Image logging technique to find the 3D image display position in world coordinates, performs traversal in the three-dimensional data field based on voxel during data preprocessing, and acquires the nearest neighbor interpolation algorithm according to research object requirements [S10]. It uses light intensity to calculate all samples of opacity value and grey value, encapsulates GDI bitmap by GDI graphics object classes, saves rules using 3 colors obtainable information in the encapsulated GDI palette, and represents skeleton phase, connected phase, and pore facies using the 3 colors [S10]. It uses a double buffer technique to give outcomes of visual 3D images, achieving a 38.9% increase rate in display efficiency after optimization [S10].

## Operating characteristics
*   **Time Complexity:** $O(n)$, where $n$ is the number of voxels traversed along the ray [S2, unofficial]. In the worst case, $n$ is proportional to the volume dimension in the view direction [G].
*   **Memory Complexity:** $O(1)$ auxiliary space per ray (excluding the volume storage) [G].
*   **Performance:** Suitable for small, dense voxel entities (e.g., $50^3$ or $100^3$) where modifications are frequent and acceleration structures cannot be updated efficiently [S2, unofficial]. Performance degrades significantly for large, sparse volumes due to the lack of acceleration structures [S2, unofficial].
*   **Strengths:** Simple implementation; no need for acceleration structures; guarantees closest intersection; insensitive to scene complexity (only one primitive type: voxel) [S7, unofficial].
*   **Limitations:** Low frame rates for large or sparse volumes due to high texture accesses and multiplications [S2, unofficial].

## Background
Discrete Ray Tracing was proposed by Yagel, Cohen, and Kaufman as a method for fast parallel implementation of volume rendering [S3, S7, unofficial]. It allows rendering 3D sampled datasets like MRI or fluid dynamics simulations directly, avoiding the approximation of sampled data with geometric primitives [S5, unofficial]. The method leverages the 3D DDA algorithm, originally used in computer graphics for line rasterization, to traverse voxel grids efficiently [S1, unofficial].

## Sources
[S1] Casting Rays: Voxel Rendering Using Discrete Ray Tracing, https://castingrays.blogspot.com/2014/01/voxel-rendering-using-discrete-ray.html, fetched 2026-10-24 (unofficial)
[S2] Raycasting-basiertes Voxelrendering, https://serwiss.bib.hs-hannover.de/frontdoor/index/index/docId/2250, fetched 2026-10-25 (unofficial)
[S3] Massive Data Management for Distributed Volume Visualization, http://hdl.handle.net/1951/47671, fetched 2026-10-26 (unofficial)
[S4] SREESUBBARAYUDU/Parallel_Volume_Rendering, https://github.com/SREESUBBARAYUDU/Parallel_Volume_Rendering, fetched 2026-10-27 (unofficial)
[S5] Medical Volume Rendering Techniques, https://arxiv.org/pdf/1802.07710v1, fetched 2026-10-27 (unofficial)
[S6] Volume Rendering Volume Rendering, https://docslib.org/doc/1400821/volume-rendering, fetched 2026-10-28 (unofficial)
[S7] PDF Volume Visualization: Principles and Advances, https://courses.cs.duke.edu/spring03/cps296.8/papers/KaufmanVolumeVisualization.pdf, fetched 2026-10-28 (unofficial)
[S8] RAY TRACING IMPLICIT SURFACES FOR INTERACTIVE ..., https://www.sci.utah.edu/~knolla/thesis.pdf, fetched 2026-10-29 (unofficial)
[S9] Adding ray tracing (back) to my game engine [Voxel Devlog #17], https://www.youtube.com/watch?v=aY4Zet_C9Zs, fetched 2026-10-26 (unofficial)
[S10] Different Ray-Casting Algorithm Implementations for Volume Rendering, https://doi.org/10.35940/ijitee.g1011.0597s20, fetched 2026-10-24
