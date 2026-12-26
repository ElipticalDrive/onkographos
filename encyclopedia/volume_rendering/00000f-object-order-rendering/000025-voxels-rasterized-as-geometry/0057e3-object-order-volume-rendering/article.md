# Object-Order Volume Rendering

Also called: Kernel-based volume rendering, Object space rendering, Point-based volume rendering, voxel space projection

## Overview
Object-order volume rendering is a direct volume rendering technique that traverses volumetric data samples (voxels) and projects their contributions directly onto the image plane via forward mapping [S1, unofficial][S2, unofficial][S3, unofficial][S5, book]. Unlike image-order methods that integrate along rays from the viewpoint, this approach treats each voxel as a basis function influencing a footprint of pixels, facilitating parallel processing across voxels [S2, unofficial]. It is particularly advantageous for objects with intricate shapes and pockets of empty space, as it avoids traversing or storing empty space [S4, book].

## How it works
**Inputs and Outputs:**
- **Input:** A volumetric dataset defined on a uniform grid with spacing $h$ in all three spatial directions [S3, unofficial]. Each voxel $v$ has a position $P_v$ and scalar properties (e.g., density, opacity, color) [G].
- **Output:** A 2D image (frame buffer) with color and depth values [G].

**Data Structures:**
- **Voxel Grid:** A 3D array or sparse structure storing scalar values, assuming uniform grid spacing [S3, unofficial][S4, book].
- **Frame Buffer:** Stores color (RGBA) and depth (Z-buffer) for each pixel [G].

**Method Steps:**
1. **Traversal Order:** Determine the traversal order of voxels. For alpha compositing, voxels must be traversed in either front-to-back or back-to-front order to ensure correct blending [S5, book]. If operations like Maximum Intensity Projection (MIP) or averaging are used, ordering is not strictly necessary [S5, book].
2. **Projection:** For each voxel $v$ in the traversal order:
   a. Transform the voxel's 3D position $P_v$ into clip space using the Model-View-Projection (MVP) matrix [G].
   b. Project the voxel onto the image plane. In kernel-based approaches, the voxel is treated as a basis function (e.g., a Gaussian kernel) [S2, unofficial].
   c. Determine the footprint of pixels on the image plane influenced by this voxel [S2, unofficial].
   d. For each pixel $p$ within the footprint, calculate the contribution of the voxel to the pixel's color and opacity [G].
3. **Compositing:** Accumulate the voxel's contribution into the frame buffer.
   - For **back-to-front** rendering, use standard alpha blending:
     $$ C_{out} = C_{in} + C_{voxel} \cdot \alpha_{voxel} \cdot (1 - \alpha_{in}) $$
     $$ \alpha_{out} = \alpha_{in} + \alpha_{voxel} \cdot (1 - \alpha_{in}) $$
     where $C$ is color and $\alpha$ is opacity [G].
   - For **front-to-back** rendering, the same blending equation applies, but the order of processing ensures that fully opaque pixels can be terminated early in software implementations [S5, book].
4. **Depth Update:** Update the depth buffer if the voxel's depth is closer than the existing depth at the pixel location (for opaque or depth-aware compositing) [G].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

# Constants
BACKGROUND_COLOR = (0.0, 0.0, 0.0, 0.0)
DEPTH_MAX = float('inf')
KERNEL_SIGMA = 1.5  # Typical kernel width [S4, book]
EPSILON = 1e-4      # Threshold for kernel contribution

def compute_footprint_radius(sigma, w):
    """Compute footprint radius in screen pixels based on kernel width and clip-space W (proportional to depth)."""
    return max(1, int(sigma * w))

def apply_mvp(point, matrix):
    """Transform a 3D point by a 4x4 MVP matrix, returning clip space (x, y, z, w)."""
    x, y, z = point
    w = matrix[3][0]*x + matrix[3][1]*y + matrix[3][2]*z + matrix[3][3]
    return (
        matrix[0][0]*x + matrix[0][1]*y + matrix[0][2]*z + matrix[0][3],
        matrix[1][0]*x + matrix[1][1]*y + matrix[1][2]*z + matrix[1][3],
        matrix[2][0]*x + matrix[2][1]*y + matrix[2][2]*z + matrix[2][3],
        w
    )

def object_order_render(vol, traversal_order, mvp_matrix, W, H):
    # Initialize frame buffer with background color and depth
    frame_buffer = [BACKGROUND_COLOR] * (W * H)
    depth_buffer = [DEPTH_MAX] * (W * H)

    for voxel in traversal_order:
        # 1. Get voxel properties
        pos_world = voxel.position  # 3D tuple (x, y, z)
        color = voxel.color         # 4D tuple (r, g, b, a)
        opacity = voxel.opacity     # Scalar

        # 2. Transform to clip space
        pos_clip = apply_mvp(pos_world, mvp_matrix)
        w = pos_clip[3]

        # 3. Project to screen space (apply perspective division)
        if w <= 0:
            continue  # Behind camera or invalid

        nx = pos_clip[0] / w
        ny = pos_clip[1] / w
        nz = pos_clip[2] / w  # NDC depth

        screen_x = (nx + 1) * 0.5 * W
        screen_y = (ny + 1) * 0.5 * H

        # 4. Determine footprint
        R = compute_footprint_radius(KERNEL_SIGMA, w)

        # 5. Iterate over pixels in the footprint
        min_x = max(0, int(screen_x - R))
        max_x = min(W, int(screen_x + R))
        min_y = max(0, int(screen_y - R))
        max_y = min(H, int(screen_y + R))

        for y in range(min_y, max_y):
            for x in range(min_x, max_x):
                dx = x - screen_x
                dy = y - screen_y
                dist_sq = dx*dx + dy*dy

                # Evaluate Gaussian kernel
                kernel_val = math.exp(-dist_sq / (2 * KERNEL_SIGMA * KERNEL_SIGMA))

                if kernel_val < EPSILON:
                    continue

                # Calculate contribution
                contrib_alpha = min(1.0, opacity * kernel_val)

                # Composite into frame buffer
                idx = y * W + x
                existing_color = frame_buffer[idx][0:3]
                existing_alpha = frame_buffer[idx][3]

                # Alpha blending (front-to-back)
                new_alpha = existing_alpha + contrib_alpha * (1 - existing_alpha)
                if new_alpha > 1.0:
                    new_alpha = 1.0

                new_color = tuple(
                    (existing_color[i] * existing_alpha + color[i] * contrib_alpha * (1 - existing_alpha)) / new_alpha
                    if new_alpha > 0 else color[i]
                    for i in range(3)
                )

                frame_buffer[idx] = (new_color[0], new_color[1], new_color[2], new_alpha)

                # Update depth if necessary (using NDC depth)
                if nz < depth_buffer[idx]:
                    depth_buffer[idx] = nz

    return frame_buffer, depth_buffer
```

**Parameters:**
- **Kernel Width ($\sigma$):** Determines the size of the footprint. Radially symmetric kernels must be larger than trilinear kernels to ensure proper blending [S4, book]. Not given in the sources.
- **Traversal Order:** Front-to-back or back-to-front for alpha compositing [S5, book].

**Edge Cases and Pitfalls:**
- **Arbitrary Order:** If voxels are projected in arbitrary order, correct images are not guaranteed because later-projected voxels prevail over earlier ones even if farther away [S1, unofficial][S3, unofficial].
- **Early Termination:** Early ray termination is not available in object-order methods. Early point elimination is more difficult to achieve [S4, book].
- **Performance:** Rasterization of a footprint takes more time than trilinear interpolation of ray samples because radially symmetric kernels must be larger [S4, book].

## Operating characteristics
- **Time Complexity:** Not given in the sources. Rasterization of a footprint takes more time than trilinear interpolation of ray samples [S4, book].
- **Memory Complexity:** Not given in the sources. Sparse structures can reduce storage for empty space [S4, book].
- **Performance:** More favorable for objects with intricate shapes and pockets of empty space [S4, book]. Less favorable for objects with compact structure compared to image-order or hybrid methods [S4, book].
- **Strengths:** Does not spend effort traversing or storing empty space [S4, book]. Facilitates parallel processing across voxels [S2, unofficial].
- **Limitations:** Rasterization of footprints is computationally expensive [S4, book]. Early termination is difficult [S4, book].

## Background
Object-order rendering is also known as forward rendering, object-space rendering, or voxel space projection [S1, unofficial]. The foundational algorithm for object-order rendering is splatting, introduced by Westover, which reconstructs a continuous scalar field from discrete voxel samples using Gaussian kernels [S2, unofficial].

## Sources
[S1] Volume Rendering, https://www.cs.unh.edu/~cs880/visualization/Celebi-Volume%20Rendering.pdf, fetched 2026-10-26 (unofficial)
[S2] volume rendering, https://grokipedia.com/page/Volume_rendering, fetched 2026-10-26 (unofficial)
[S3] PDF Volume Visualization: Principles and Advances, https://courses.cs.duke.edu/spring03/cps296.8/papers/KaufmanVolumeVisualization.pdf, fetched 2026-10-28 (unofficial)
[S4] PDF Volume Visualization and Volume Graphics, https://www3.cs.stonybrook.edu/~mueller/teaching/cse332/volvisChapter.pdf, fetched 2026-10-28 (book)
[S5] Chapter 7 - Advanced Computer Graphics - VTK, https://examples.vtk.org/site/VTKBook/07Chapter7/, fetched 2026-10-29 (book)
