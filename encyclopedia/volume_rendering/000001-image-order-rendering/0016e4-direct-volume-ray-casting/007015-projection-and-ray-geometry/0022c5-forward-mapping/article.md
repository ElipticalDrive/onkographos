# Forward Mapping

Also called: Direct Projection Methods, Object-order algorithms

## Overview
Forward mapping is a volume rendering technique that projects each voxel directly onto the image plane, contrasting with backward mapping (ray casting) which samples along rays for each pixel [S1, S2, S3, unofficial]. It relies on the intrinsic spatial presorting of volumetric data or explicit sorting to ensure proper hidden surface removal and correct compositing order [S1, S3, unofficial]. Unlike ray casting, which may suffer from aliasing due to sparse sampling, forward mapping accounts for all data nodes, generally resulting in less aliasing [S3, unofficial].

## How it works
**Inputs:** A 3D scalar volume dataset $V$, a viewing transformation (camera position and orientation), a transfer function $T$ mapping scalar values to color $\mathbf{c}$ and opacity $\alpha$, and an image buffer [G].
**Outputs:** A 2D image buffer containing accumulated color and opacity values for each pixel [G].

**Data Structures:**
1.  **Volume Data:** A 3D array of scalar values [G].
2.  **Image Buffer:** A 2D array of structures, each containing accumulated color $\mathbf{C}_{acc}$ (RGB) and accumulated opacity $\alpha_{acc}$ (A), initialized to $(0, 0, 0, 0)$ [G].
3.  **Traversal Order:** A sequence of voxel indices determined by the viewing direction [S1, unofficial].

**Steps:**

1.  **Determine Traversal Order:**
    Identify the foremost corner voxel for the given viewing direction. Establish a traversal order by stepping through rows, columns, and slices such that the foremost voxel is visited last (i.e., back-to-front processing) [S1, unofficial]. This requires determining the traversal direction along each major axis (positive or negative) [S1, unofficial].
    *   *Note:* If the data is not a rectilinear lattice or Delaunay tetrahedrization, a total ordering may be impossible if three or more polyhedra partially cover each other [S3, unofficial]. In such cases, polyhedra must be divided into smaller pieces [S3, unofficial]. For standard rectilinear lattices, sorting is not explicitly required if the traversal order respects the depth [S1, unofficial].

2.  **Iterate Over Voxels:**
    For each voxel $v$ in the determined traversal order:
    
    a. **Project Voxel:**
    Map the voxel's geometric representation (e.g., a cube or splat) onto the 2D image plane. Determine the set of pixels $P_v$ covered by the voxel's projection [S4, unofficial].
    
    b. **Compute Optical Properties:**
    Retrieve the scalar value $S$ of the voxel. Map $S$ to color $\mathbf{c}$ and opacity $\alpha$ using the transfer function [S1, S3, unofficial].
    
    c. **Accumulate to Image Buffer:**
    For each pixel $p \in P_v$, update the image buffer using the front-to-back compositing equation [S3, unofficial]:
    $$
    C_{\text{new}} = \alpha \mathbf{c} + (1 - \alpha) C_{\text{old}}
    $$
    $$
    \alpha_{\text{new}} = \alpha + (1 - \alpha) \alpha_{\text{old}}
    $$
    where $C_{\text{old}}$ and $\alpha_{\text{old}}$ are the current values in the image buffer at pixel $p$, and $C_{\text{new}}$ and $\alpha_{\text{new}}$ are the updated values [S3, unofficial].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def forward_mapping(volume, camera, transfer_function, image_width, image_height, z_buffer):
    # Initialize image buffer with (color, opacity) tuples
    image_buffer = [[(0.0, 0.0, 0.0, 0.0) for _ in range(image_width)] 
                    for _ in range(image_height)]
    
    # Determine traversal order based on camera view direction
    # Ensure foremost voxel is visited last (back-to-front)
    voxel_order = determine_traversal_order(volume, camera)
    
    for voxel in voxel_order:
        # Project voxel to screen space
        covered_pixels = project_voxel_to_screen(voxel, camera, image_width, image_height)
        
        # Get optical properties from transfer function
        scalar_value = voxel.scalar
        color, opacity = transfer_function(scalar_value)
        
        # Accumulate contributions to image buffer
        for px, py in covered_pixels:
            if 0 <= px < image_width and 0 <= py < image_height:
                old_color, old_opacity = image_buffer[py][px]
                
                # Front-to-back compositing
                # C_new = alpha * C_voxel + (1 - alpha) * C_old
                # alpha_new = alpha + (1 - alpha) * alpha_old
                new_r = opacity * color[0] + (1.0 - opacity) * old_color[0]
                new_g = opacity * color[1] + (1.0 - opacity) * old_color[1]
                new_b = opacity * color[2] + (1.0 - opacity) * old_color[2]
                new_opacity = opacity + (1.0 - opacity) * old_opacity
                
                image_buffer[py][px] = (new_r, new_g, new_b, new_opacity)
                
                # Update Z-buffer if provided
                if z_buffer is not None:
                    z_buffer[py][px] = voxel.z_depth
                    
    return image_buffer

def determine_traversal_order(volume, camera):
    # Determine traversal direction along each major axis
    # such that the foremost voxel is visited last
    # This relies on the intrinsic spatial presorting of the volume [S1, unofficial]
    depth, height, width = volume.shape
    dx, dy, dz = camera.direction
    x_start = width - 1 if dx < 0 else 0
    x_end = -1 if dx < 0 else width
    x_step = -1 if dx < 0 else 1
    y_start = height - 1 if dy < 0 else 0
    y_end = -1 if dy < 0 else height
    y_step = -1 if dy < 0 else 1
    z_start = depth - 1 if dz < 0 else 0
    z_end = -1 if dz < 0 else depth
    z_step = -1 if dz < 0 else 1
    order = []
    for z in range(z_start, z_end, z_step):
        for y in range(y_start, y_end, y_step):
            for x in range(x_start, x_end, x_step):
                order.append(Voxel(x, y, z, volume[z][y][x]))
    return order

def project_voxel_to_screen(voxel, camera, width, height):
    # Project the voxel's geometry onto the image plane
    # Returns list of pixel coordinates covered [S4, unofficial]
    # Simple bounding box projection for a unit voxel
    cx, cy, cz = voxel.center
    fx, fy = camera.focal_length
    ox, oy = camera.origin
    # Perspective divide
    sx = int(fx * (cx - ox) / (cz - camera.z_offset) + width / 2)
    sy = int(fy * (cy - oy) / (cz - camera.z_offset) + height / 2)
    radius = max(1, int(fx / (cz - camera.z_offset)))
    pixels = []
    for dy in range(-radius, radius + 1):
        for dx in range(-radius, radius + 1):
            pixels.append((sx + dx, sy + dy))
    return pixels

class Voxel:
    def __init__(self, x, y, z, scalar):
        self.x = x
        self.y = y
        self.z = z
        self.scalar = scalar
        self.center = (x + 0.5, y + 0.5, z + 0.5)
        self.z_depth = z
```

**Parameters:**
*   **Transfer Function:** Maps scalar values to $(\mathbf{c}, \alpha)$ [S1, unofficial].
*   **Voxel Representation:** Can be a point, line, or volume element (cube/splat) [S4, unofficial].

**Edge Cases and Pitfalls:**
*   **Ordering Ambiguity:** In 3D space, three or more polyhedra may partially cover each other, making a total ordering impossible [S3, unofficial]. This can be circumvented by dividing polyhedra into smaller pieces [S3, unofficial].
*   **Aliasing:** While generally less aliased than ray casting because all data nodes are taken into account, the quality depends on the projection kernel and resolution [S3, unofficial].

## Subtopics

### Splatting
A specific forward mapping method where each voxel is convolved with a reconstruction kernel (splat) and accumulated on the image plane. It is efficient for hardware acceleration. Choose it when leveraging modern graphics pipelines for interactive rendering. See [Splatting](1492-forward-projection-atx.md).

### Z-buffer Volume Rendering
Uses a Z-buffer to handle depth sorting and compositing. Choose it when hardware-accelerated blending is available. See [Z-buffer Volume Rendering](23625-hybrid-volume-rendering-with-space-leaping.md).

## Operating characteristics
*   **Time Complexity:** Depends on the number of voxels $N$ and the average number of pixels covered per voxel $k$. Complexity is roughly $O(N \cdot k)$ [G].
*   **Performance:** Can be very fast on modern graphics hardware due to efficient accumulation of transparent polygons [S3, unofficial].
*   **Strengths:** Less aliasing than ray casting; efficient use of graphics hardware; interactive rendering possible [S2, S3, unofficial].
*   **Limitations:** Requires careful handling of depth ordering; complex for non-rectilinear lattices [S3, unofficial].

## Background
Forward mapping was introduced as an alternative to backward mapping (ray casting) by Lee Westover [S2, unofficial]. It focuses on interactive rendering by producing images in varying degrees of resolution [S2, unofficial]. The method exploits data coherence by processing volume elements subsequently rather than pixels [S3, unofficial]. Examples include the Z-buffer and the painter's algorithm [S2, unofficial].

## Sources
[S1] Volumetric rendering of medical data : applications to stereotactic neurosurgery planning, https://doi.org/10.82308/10070, fetched 2026-10-26 (unofficial)
[S2] DTIC ADA215533: Sampling Scattered Data Onto Rectangular Grids for Volume Visualization, https://archive.org/details/DTIC_ADA215533, fetched 2026-10-26 (unofficial)
[S3] Volume Rendering Mathematical Models and Algorithmic Aspects, https://core.ac.uk/works/16970577, fetched 2026-10-29 (unofficial)
[S4] Hardware-Accelerated Volume Rendering, https://vcg.seas.harvard.edu/publications/20040101-hardware-accelerated-volume-rendering/paper, fetched 2026-10-27 (unofficial)
