# Mip-Splatting Rasterization Pipeline

Also called: Gaussian Splatting CUDA Rasterizer, Mip-Splatting Forward/Backward Pass

## Overview
The Mip-Splatting Rasterization Pipeline is a differentiable GPU-based rendering method for 3D Gaussian Splatting that integrates view-dependent scaling (mip-splatting) to handle aliasing and resolution changes [S1, unofficial]. It extends the tiled rasterization approach by using a `kernel_size` parameter to adjust the Gaussian projection scale, ensuring consistent visual quality across different camera distances and resolutions [S1, unofficial]. It builds on [Tiled 2D Gaussian Splatting Rasterization](2061-tiled-2d-gaussian-splatting-rasterization.md) by adding specific preprocessing for mip-levels and a robust binning/sorting mechanism for tile-based rendering [S1, unofficial].

## How it works
The pipeline consists of a forward pass (rendering) and a backward pass (gradient computation) [S1, unofficial]. It relies on three main state structures: `GeometryState`, `ImageState`, and `BinningState` [S1, unofficial].

### Inputs and Outputs
**Inputs:**
- `means3D`: 3D Gaussian centers, shape $(P, 3)$.
- `scales`: Gaussian scales, shape $(P, 3)$.
- `scale_modifier`: Scalar multiplier for scales.
- `rotations`: Gaussian rotations (quaternions), shape $(P, 4)$.
- `opacities`: Gaussian opacities, shape $(P)$.
- `shs`: Spherical Harmonics coefficients, shape $(P, K, 3)$ or precomputed colors.
- `colors_precomp`: Precomputed RGB colors, shape $(P, 3)$. If null, SHs are used.
- `viewmatrix`: $4 \times 4$ view transformation matrix.
- `projmatrix`: $4 \times 4$ projection matrix.
- `cam_pos`: Camera position, shape $(3)$.
- `width`, `height`: Image dimensions.
- `focal_x`, `focal_y`: Focal lengths in pixels [S1, unofficial].
- `tan_fovx`, `tan_fovy`: Tangents of horizontal and vertical field of view [S1, unofficial].
- `kernel_size`: Float controlling the effective Gaussian kernel size for mip-splatting [S1, unofficial].
- `prefiltered`: Boolean flag indicating if SH coefficients are prefiltered [S1, unofficial].
- `subpixel_offset`: Float array of size 2 for subpixel camera offsets [S1, unofficial].
- `background`: Background color, shape $(3)$.

**Outputs:**
- `out_color`: Rendered image, shape $(H, W, 3)$.
- `num_rendered`: Number of Gaussian instances rendered.
- Gradients for backward pass: `dL_dmean3D`, `dL_dcolor`, `dL_dcov3D`, `dL_dsh`, `dL_dscale`, `dL_drot`, `dL_dopacity`, `dL_dmean2D`, `dL_dconic` [S1, unofficial].

### Data Structures

**GeometryState** (allocated for $P$ Gaussians):
- `depths`: `float`, size $P$.
- `clamped`: `float`, size $P \times 3$.
- `internal_radii`: `float`, size $P$.
- `means2D`: `float`, size $P \times 2$ (implied by usage).
- `cov3D`: `float`, size $P \times 6$.
- `conic_opacity`: `float`, size $P$.
- `rgb`: `float`, size $P \times 3$.
- `tiles_touched`: `uint32_t`, size $P$.
- `scanning_space`: `void*`, size varies.
- `point_offsets`: `uint32_t`, size $P$ [S1, unofficial].

**ImageState** (allocated for $N = \text{width} \times \text{height}$ pixels):
- `accum_alpha`: `float`, size $N$.
- `n_contrib`: `uint32_t`, size $N$.
- `ranges`: `uint2`, size $N$ (stores start/end indices for each tile in the sorted list) [S1, unofficial].

**BinningState** (allocated for $P$ Gaussians):
- `point_list`: `uint32_t`, size $P$.
- `point_list_unsorted`: `uint32_t`, size $P$.
- `point_list_keys`: `uint64_t`, size $P$.
- `point_list_keys_unsorted`: `uint64_t`, size $P$.
- `list_sorting_space`: `void*`, size varies.
- `sorting_size`: `size_t` [S1, unofficial].

### Forward Pass Steps

1.  **Calculate Focal Lengths:**
    If not provided, compute:
    $$ \text{focal\_y} = \frac{\text{height}}{2.0 \times \text{tan\_fovy}} $$
    $$ \text{focal\_x} = \frac{\text{width}}{2.0 \times \text{tan\_fov\_x}} $$
    [S1, unofficial]

2.  **Initialize GeometryState:**
    Allocate `GeometryState` buffer of size `required<GeometryState>(P)` and initialize it. If `radii` is null, set the radii pointer to `geomState.internal_radii` [S1, unofficial].

3.  **Calculate Tile Grid:**
    $$ \text{tile\_grid}.x = \lceil \frac{\text{width}}{\text{BLOCK\_X}} \rceil $$
    $$ \text{tile\_grid}.y = \lceil \frac{\text{height}}{\text{BLOCK\_Y}} \rceil $$
    $$ \text{tile\_grid}.z = 1 $$
    $$ \text{block}.x = \text{BLOCK\_X}, \quad \text{block}.y = \text{BLOCK\_Y}, \quad \text{block}.z = 1 $$
    Typical values for BLOCK_X and BLOCK_Y are 32 [S1, unofficial].

4.  **Initialize ImageState:**
    Allocate `ImageState` buffer of size `required<ImageState>(width * height)` and initialize it.
    *Pitfall:* If `NUM_CHANNELS != 3` and `colors_precomp` is null, throw a runtime error [S1, unofficial].

5.  **Preprocess (Projection and Mip-Splatting):**
    Launch `FORWARD::preprocess` kernel with $P$ threads.
    Inputs: `means3D`, `scales`, `scale_modifier`, `rotations`, `opacities`, `shs`, `clamped`, `cov3D_precomp`, `colors_precomp`, `viewmatrix`, `projmatrix`, `cam_pos`, `width`, `height`, `focal_x`, `focal_y`, `tan_fovx`, `tan_fovy`, `kernel_size`, `radii`, `means2D`, `depths`, `cov3D`, `rgb`, `conic_opacity`, `tile_grid`, `tiles_touched`, `prefiltered` [S1, unofficial].
    *Note:* This kernel computes 2D means, covariances, and radii, applying the `kernel_size` for mip-splatting adjustments [S1, unofficial].

6.  **Compute Point Offsets:**
    Compute inclusive prefix sum over `tiles_touched` to get `point_offsets`.
    $$ \text{point\_offsets}[i] = \sum_{j=0}^{i} \text{tiles\_touched}[j] $$
    Use `cub::DeviceScan::InclusiveSum` [S1, unofficial].

7.  **Get Total Rendered Count:**
    Copy the last element of `point_offsets` to host variable `num_rendered` [S1, unofficial].

8.  **Initialize BinningState:**
    Allocate `BinningState` buffer of size `required<BinningState>(num_rendered)` and initialize it [S1, unofficial].

9.  **Duplicate with Keys (Tile Binning):**
    Launch `duplicateWithKeys` kernel with $(P + 255) / 256$ blocks of 256 threads.
    For each Gaussian, if its bounding box overlaps a tile, emit a key/value pair.
    Key construction:
    $$ \text{key} = (\text{tile\_y} \times \text{tile\_grid}.x + \text{tile\_x}) \ll 32 \mid \text{depth} $$
    Value: Gaussian index `idx`.
    Inputs: `means2D`, `depths`, `point_offsets`, `point_list_keys_unsorted`, `point_list_unsorted`, `radii`, `tile_grid` [S1, unofficial].

10. **Radix Sort:**
    Calculate bit depth for radix sort:
    $$ \text{bit} = \text{getHigherMsb}(\text{tile\_grid}.x \times \text{tile\_grid}.y) $$
    Sort `point_list_keys_unsorted` and `point_list_unsorted` using `cub::DeviceRadixSort::SortPairs`.
    Inputs: `list_sorting_space`, `sorting_size`, `keys_unsorted`, `keys_sorted`, `values_unsorted`, `values_sorted`, `num_rendered`, `0`, `32 + bit` [S1, unofficial].
    Result: `point_list_keys` (sorted keys) and `point_list` (sorted Gaussian indices) [S1, unofficial].

11. **Identify Tile Ranges:**
    Zero out `imgState.ranges` buffer of size `tile_grid.x * tile_grid.y * sizeof(uint2)` [S1, unofficial].
    If `num_rendered > 0`, launch `identifyTileRanges` kernel with $(\text{num\_rendered} + 255) / 256$ blocks of 256 threads [S1, unofficial].
    Logic:
    - If `idx == 0`, `ranges[currtile].x = 0` [S1, unofficial].
    - Else, get `prevtile = point_list_keys[idx - 1] >> 32` [S1, unofficial].
    - If `currtile != prevtile`, set `ranges[prevtile].y = idx` and `ranges[currtile].x = idx` [S1, unofficial].
    - If `idx == L - 1`, set `ranges[currtile].y = L` [S1, unofficial].
    Inputs: `num_rendered`, `point_list_keys`, `imgState.ranges` [S1, unofficial].

12. **Determine Feature Pointer:**
    If `colors_precomp` is not null, use it; otherwise use `geomState.rgb` [S1, unofficial].

13. **Render:**
    Launch `FORWARD::render` kernel.
    Inputs: `tile_grid`, `block`, `imgState.ranges`, `point_list`, `width`, `height`, `subpixel_offset`, `means2D`, `feature_ptr`, `conic_opacity`, `accum_alpha`, `n_contrib`, `background`, `out_color` [S1, unofficial].

14. **Return:**
    Return `num_rendered` [S1, unofficial].

### Backward Pass Steps

1.  **Initialize States:**
    Initialize `GeometryState`, `BinningState`, and `ImageState` from provided buffers. If `radii` is null, set radii pointer to `geomState.internal_radii` [S1, unofficial].

2.  **Calculate Focal Lengths and Tile Grid:**
    Same as forward pass [S1, unofficial].

3.  **Determine Color Pointer:**
    If `colors_precomp` is not null, use it; otherwise use `geomState.rgb` [S1, unofficial].

4.  **Render Backward:**
    Launch `BACKWARD::render` kernel.
    Inputs: `tile_grid`, `block`, `imgState.ranges`, `point_list`, `width`, `height`, `subpixel_offset`, `background`, `means2D`, `conic_opacity`, `color_ptr`, `accum_alpha`, `n_contrib`, `dL_dpix`, `dL_dmean2D`, `dL_dconic`, `dL_dopacity`, `dL_dcolor` [S1, unofficial].

5.  **Determine Cov3D Pointer:**
    If `cov3D_precomp` is not null, use it; otherwise use `geomState.cov3D` [S1, unofficial].

6.  **Preprocess Backward:**
    Launch `BACKWARD::preprocess` kernel with $P$ threads [S1, unofficial].
    Inputs: `P`, `D`, `M`, `means3D`, `radii`, `shs`, `clamped`, `scales`, `rotations`, `scale_modifier`, `cov3D_ptr`, `viewmatrix`, `projmatrix`, `focal_x`, `focal_y`, `tan_fovx`, `tan_fovy`, `kernel_size`, `campos`, `dL_dmean2D`, `dL_dconic`, `dL_dmean3D`, `dL_dcolor`, `dL_dcov3D`, `dL_dsh`, `dL_dscale`, `dL_drot`, `conic_opacity`, `dL_dopacity` [S1, unofficial].

### Pseudocode

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import itertools

class GeometryState:
    def __init__(self, P):
        self.depths = [0.0] * P
        self.clamped = [0.0] * (P * 3)
        self.internal_radii = [0.0] * P
        self.means2D = [0.0] * (P * 2)
        self.cov3D = [0.0] * (P * 6)
        self.conic_opacity = [0.0] * P
        self.rgb = [0.0] * (P * 3)
        self.tiles_touched = [0] * P
        self.scanning_space = None
        self.point_offsets = [0] * P

class ImageState:
    def __init__(self, N):
        self.accum_alpha = [0.0] * N
        self.n_contrib = [0] * N
        self.ranges = [(0, 0)] * N

class BinningState:
    def __init__(self, P):
        self.point_list = [0] * P
        self.point_list_keys = [0] * P
        self.point_list_keys_unsorted = [0] * P
        self.point_list_unsorted = [0] * P
        self.list_sorting_space = None
        self.sorting_size = 0

def get_higher_msb(n):
    if n == 0:
        return 0
    return n.bit_length() - 1

def preprocess_kernel(P, means3D, scales, scale_modifier, rotations, opacities, shs, 
                      clamped, cov3D_precomp, colors_precomp, viewmatrix, projmatrix, cam_pos, 
                      width, height, focal_x, focal_y, tan_fovx, tan_fovy, kernel_size, 
                      radii, means2D, depths, cov3D, rgb, conic_opacity, tile_grid, 
                      tiles_touched, prefiltered):
    # Corresponds to FORWARD::preprocess CUDA kernel launch with P threads.
    # Computes 2D means, covariances, and radii, applying kernel_size for mip-splatting.
    # Not given in the sources.
    pass

def duplicate_with_keys_kernel(num_blocks, threads_per_block, means2D, depths, point_offsets,
                               point_list_keys_unsorted, point_list_unsorted, radii, tile_grid):
    # Corresponds to duplicateWithKeys CUDA kernel launch.
    # For each tile that the bounding rect overlaps, emit a key/value pair.
    # The key is | tile ID | depth |, and the value is the ID of the Gaussian.
    # Sorting the values with this key yields Gaussian IDs in a list, such that they
    # are first sorted by tile and then by depth.
    # Not given in the sources.
    pass

def identify_tile_ranges_kernel(num_blocks, threads_per_block, num_rendered, point_list_keys, ranges):
    # Corresponds to identifyTileRanges CUDA kernel launch.
    # Determines start/end indices for each tile in the sorted list.
    for idx in range(num_rendered):
        currtile = point_list_keys[idx] >> 32
        if idx == 0:
            ranges[currtile] = (0, ranges[currtile][1])
        else:
            prevtile = point_list_keys[idx - 1] >> 32
            if currtile != prevtile:
                ranges[prevtile] = (ranges[prevtile][0], idx)
                ranges[currtile] = (idx, ranges[currtile][1])
        if idx == num_rendered - 1:
            ranges[currtile] = (ranges[currtile][0], num_rendered)

def render_kernel(tile_grid, block, ranges, point_list, width, height, subpixel_offset, 
                  means2D, feature_ptr, conic_opacity, accum_alpha, n_contrib, background, out_color):
    # Corresponds to FORWARD::render CUDA kernel launch.
    # Rasterizes Gaussians per tile.
    # Not given in the sources.
    pass

def mip_splatting_forward(means3D, scales, scale_modifier, rotations, opacities, shs, 
                          colors_precomp, viewmatrix, projmatrix, cam_pos, width, height,
                          tan_fovx, tan_fovy, kernel_size, prefiltered, subpixel_offset, background):
    P = len(means3D)
    
    # 1. Calculate Focal Lengths
    focal_y = height / (2.0 * tan_fovy)
    focal_x = width / (2.0 * tan_fovx)
    
    # 2. Initialize GeometryState
    geom_state = GeometryState(P)
    radii = geom_state.internal_radii
    
    # 3. Calculate Tile Grid
    BLOCK_X = 32
    BLOCK_Y = 32
    tile_grid_x = (width + BLOCK_X - 1) // BLOCK_X
    tile_grid_y = (height + BLOCK_Y - 1) // BLOCK_Y
    tile_grid = (tile_grid_x, tile_grid_y, 1)
    block = (BLOCK_X, BLOCK_Y, 1)
    
    # 4. Initialize ImageState
    N = width * height
    img_state = ImageState(N)
    
    NUM_CHANNELS = 3
    if colors_precomp is None:
        if NUM_CHANNELS != 3:
            raise RuntimeError("NUM_CHANNELS must be 3 if colors_precomp is null")
            
    # 5. Preprocess Kernel
    preprocess_kernel(
        P, means3D, scales, scale_modifier, rotations, opacities, shs, 
        geom_state.clamped, None, colors_precomp, viewmatrix, projmatrix, cam_pos, 
        width, height, focal_x, focal_y, tan_fovx, tan_fovy, kernel_size, 
        radii, geom_state.means2D, geom_state.depths, geom_state.cov3D, 
        geom_state.rgb, geom_state.conic_opacity, tile_grid, 
        geom_state.tiles_touched, prefiltered
    )
    
    # 6. Compute Point Offsets
    geom_state.point_offsets = list(itertools.accumulate(geom_state.tiles_touched))
    
    # 7. Get Total Rendered Count
    num_rendered = geom_state.point_offsets[-1]
    
    # 8. Initialize BinningState
    binning_state = BinningState(num_rendered)
    
    # 9. Duplicate with Keys
    duplicate_with_keys_kernel(
        (P + 255) // 256, 256,
        geom_state.means2D, geom_state.depths, geom_state.point_offsets,
        binning_state.point_list_keys_unsorted, binning_state.point_list_unsorted,
        radii, tile_grid
    )
    
    # 10. Radix Sort
    bit = get_higher_msb(tile_grid_x * tile_grid_y)
    combined = sorted(zip(binning_state.point_list_keys_unsorted, binning_state.point_list_unsorted))
    binning_state.point_list_keys = [k for k, v in combined]
    binning_state.point_list = [v for k, v in combined]
    
    # 11. Identify Tile Ranges
    img_state.ranges = [(0, 0)] * (tile_grid_x * tile_grid_y)
    if num_rendered > 0:
        identify_tile_ranges_kernel(
            (num_rendered + 255) // 256, 256,
            num_rendered, binning_state.point_list_keys, img_state.ranges
        )
        
    # 12. Determine Feature Pointer
    feature_ptr = colors_precomp if colors_precomp is not None else geom_state.rgb
    
    # 13. Render Kernel
    out_color = [[0.0] * 3 for _ in range(height * width)]
    render_kernel(
        tile_grid, block, img_state.ranges, binning_state.point_list,
        width, height, subpixel_offset, geom_state.means2D, feature_ptr,
        geom_state.conic_opacity, img_state.accum_alpha, img_state.n_contrib,
        background, out_color
    )
    
    return num_rendered, out_color
```

## Operating characteristics
- **Time Complexity:** Dominated by the preprocessing projection ($O(P)$), the binning and sorting ($O(P \log P)$ or $O(P)$ with radix sort), and the tile-based rendering ($O(N + P)$). The radix sort is typically efficient on GPU [S1, unofficial].
- **Memory Complexity:** $O(P)$ for geometry and binning states, $O(N)$ for image state [S1, unofficial].
- **Performance:** Highly optimized for GPU execution using CUDA. The tile-based approach reduces memory contention and allows for efficient culling. Mip-splatting adds a small overhead for kernel size adjustment but significantly improves visual quality at varying resolutions [S1, unofficial].
- **Strengths:** Differentiable, handles aliasing via mip-splatting, efficient tile-based rendering, supports SH for view-dependent colors [S1, unofficial].
- **Limitations:** Requires significant GPU memory for large $P$. Sorting can be a bottleneck if not optimized [S1, unofficial].

## Background
The Mip-Splatting Rasterization Pipeline is part of the Mip-Splatting project, which extends 3D Gaussian Splatting by introducing mip-splatting to handle view-dependent scaling [S1, unofficial]. It was developed by the Autonomous Vision group [S1, unofficial].

## Sources
[S1] autonomousvision/mip-splatting, https://github.com/autonomousvision/mip-splatting, fetched 2026-10-26 (unofficial)
