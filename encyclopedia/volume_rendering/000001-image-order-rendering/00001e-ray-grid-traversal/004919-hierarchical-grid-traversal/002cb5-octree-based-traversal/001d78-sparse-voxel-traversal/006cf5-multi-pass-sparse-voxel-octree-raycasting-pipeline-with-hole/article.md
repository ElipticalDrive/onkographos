# Multi-pass Sparse Voxel Octree Raycasting Pipeline with Hole Filling

Also called: OpenCL SVO Raycasting Driver, Raycast Pipeline with Hole Detection

## Overview
This method is a multi-pass rendering pipeline that projects rays to screen space, performs coarse and fine raycasting on a Sparse Voxel Octree (SVO), detects unfilled pixels ("holes"), and iteratively fills them using a hole buffer and ID tracking system [S1, unofficial]. It separates the initial raycast from a subsequent hole-detection and filling phase [S1, unofficial]. The pipeline builds on [Sparse Voxel Traversal](1525-sparse-voxel-traversal.md) and is designed for GPU execution via OpenCL [S1, unofficial].

## How it works
**Inputs and Outputs**
*   **Inputs:** SVO data structure (compact array), camera parameters (origin, basis vectors), rendering resolution ($res_x, res_y$), octree depth [S1, unofficial].
*   **Outputs:** Final color buffer (screen buffer) [S1, unofficial].

**Data Structures**
The implementation uses global OpenCL buffers [S1, unofficial]:
*   `mem_octree`: Compact SVO data. Size: `octree_array_compact.size() * 4` bytes [S1, unofficial].
*   `mem_backbuffer`: Size: `size * 16 * 4` bytes [S1, unofficial].
*   `mem_screenbuffer`: Size: `size * 4 * 4` bytes [S1, unofficial].
*   `mem_stack`: Size: `32 * 4 * 1024 * 1024` bytes [S1, unofficial].
*   `mem_idbuffer`: Size: `(WINDOW_WIDTH_MAX * WINDOW_HEIGHT_MAX + (WINDOW_WIDTH_MAX / 16) * (WINDOW_HEIGHT_MAX / 16)) * 4` bytes [S1, unofficial].
*   `mem_x`, `mem_y`, `mem_z`: Size: `4 * numpixels` bytes each [S1, unofficial].
*   `mem_bvh_nodes`, `mem_bvh_childs`: Commented out in the source [S1, unofficial].

**Parameters**
*   `octree_dim`: Dimension of the octree space, computed as $1 \ll \text{OCTREE\_DEPTH}$ [S1, unofficial].
*   `res_x`, `res_y`: Current rendering resolution [S1, unofficial].
*   `v0`, `vx`, `vy`, `vz`: Ray origin and basis vectors (right, up, forward) transformed by the view matrix. Passed as `cl_float[4]` arrays to kernels [S1, unofficial].

**Screen-Space Ray Gradients**
To compute ray directions for screen-space traversal, the following gradients are calculated [S1, unofficial]:
$$
a_{\text{leftTop}} = \text{direction} \times 2.0 - \text{right} - \text{up}
$$
$$
a_{dx} = \frac{\text{right} \times 2.0}{\text{float}(res\_x)}
$$
$$
a_{dy} = \frac{\text{up} \times 2.0}{\text{float}(res\_y)}
$$
Where `direction` is the camera forward vector, `right` and `up` are camera basis vectors, and `res_x`/`res_y` are pixel dimensions [S1, unofficial].

**Pipeline Steps**
The rendering process follows a strict sequence of kernel launches [S1, unofficial]:
1.  **Clear Screen Buffer:** `ocl_memset(mem_screenbuffer, 0, 0xffffff00, res_x*res_y*4)` [S1, unofficial].
2.  **Compute Ray Origins/Directions:** Prepare ray data for the current frame using `v0`, `vx`, `vy`, `vz` [S1, unofficial].
3.  **Coarse Raycast:** Launch `raycast_proj` kernel twice (loop $i=0..1$) with `buffer_src_ofs = (i+1)*res_x*res_y` [S1, unofficial].
4.  **Compute View Plane Gradients:** Calculate $a_{dx}$ and $a_{dy}$ as defined above [S1, unofficial].
5.  **Count Holes:** Launch `raycast_counthole` at `res_x/16 x res_y/16`, then `raycast_sumids` at `1x1` to get `idbuf_size` [S1, unofficial].
6.  **Hole Filling (Conditional):** If `idbuf_size > 0`, launch `raycast_holes` at `idbuf_size` threads [S1, unofficial].
7.  **Fine Raycast:** Launch `raycast_fine_2` at `res_x/8 x res_y/4` with offset `add_x`/`add_y` [S1, unofficial].
8.  **Copy Buffers:** Transfer intermediate results between buffers [S1, unofficial].
9.  **Final Fill:** Launch `raycast_fillhole2` at `res_x x res_y` [S1, unofficial].

**Pseudocode**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def multi_pass_svo_raycasting_pipeline(octree_data, camera_origin, camera_right, camera_up, camera_forward, res_x, res_y, octree_depth):
    octree_dim = 1 << octree_depth
    size = res_x * res_y
    # 1. Clear screen buffer
    screenbuffer = [0] * (size * 4)
    # 2. Compute ray origins/directions
    v0 = camera_origin
    vx = camera_right
    vy = camera_up
    vz = camera_forward
    # 3. Launch raycast_proj kernel twice
    for i in range(2):
        buffer_src_ofs = (i + 1) * size
        # OpenCL kernel launch: raycast_proj(buffer_src_ofs)
    # 4. Compute view plane gradients
    a_leftTop = vz * 2.0 - vx - vy
    a_dx = vx * 2.0 / float(res_x)
    a_dy = vy * 2.0 / float(res_y)
    # 5. Count holes
    # OpenCL kernel launch: raycast_counthole((res_x // 16, res_y // 16, 1))
    # OpenCL kernel launch: raycast_sumids((1, 1, 1)) -> reads idbuf_size
    idbuf_size = 0  # Placeholder for kernel output
    # 6. If idbuf_size > 0, launch raycast_holes
    if idbuf_size > 0:
        # OpenCL kernel launch: raycast_holes(idbuf_size)
    # 7. Launch raycast_fine_2 at res_x/8 x res_y/4 with offset add_x/add_y
    # OpenCL kernel launch: raycast_fine_2((res_x // 8, res_y // 4, 1), add_x, add_y)
    # 8. Copy buffers
    # Copy intermediate buffers to final storage
    # 9. Launch raycast_fillhole2 at res_x x res_y
    # OpenCL kernel launch: raycast_fillhole2((res_x, res_y, 1))
    return screenbuffer
```

**Edge Cases and Pitfalls**
*   **Camera Position Wrapping:** To prevent the camera from leaving the octree bounds, coordinates are wrapped using modulo-like arithmetic [S1, unofficial]:
    ```python
    while p.x < 0:
        p.x += octree_dim * 2
    while p.x >= octree_dim * 2:
        p.x -= octree_dim * 2
    ```
    This applies to x, y, and z coordinates [S1, unofficial].

## Operating characteristics
Time and memory complexity: Not given in the sources [S1, unofficial].
Measured performance: Not given in the sources [S1, unofficial].
Scaling: Not given in the sources [S1, unofficial].
Strengths and limitations: Not given in the sources [S1, unofficial].
When to use and when not: Not given in the sources [S1, unofficial].

## Background
The pipeline is implemented in the Sparse-Voxel-Octree-Raycasting repository [S1, unofficial].

## Sources
[S1] sp4cerat/Sparse-Voxel-Octree-Raycasting, https://github.com/sp4cerat/Sparse-Voxel-Octree-Raycasting, fetched 2026-10-24 (unofficial)
